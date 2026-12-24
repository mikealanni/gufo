// Loom NPU job: C = A x W^T for LOOM_NPU_PLUGIN on gufo's BfpGemm. The kernel
// writes bf16 A [rows][width] at tail + 4 MiB and reads bf16 C [rows][cols] at
// tail + 40 MiB. LOOM_NPU_WEIGHTS holds `shape` ("cols width") and one bf16
// [cols][width] file per layer, <layer>.bf16.
#include <emmintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/npu/bfp_gemm.hpp"
#include "src/platform/npu/host_ops.hpp"

namespace {

namespace npu = gufo::npu;

constexpr int kLayers = 64, kTileWidth = 128;
constexpr std::size_t kAAt = std::size_t(4) << 20, kCAt = std::size_t(40) << 20;
constexpr std::size_t kArena = std::size_t(1900) << 20;

struct State {
  npu::Device device = npu::Device::Open();
  npu::BfpGemm gemm;
  int id[kLayers];
  std::uint8_t* tail{};
  int cap{};
  int cols{};
  int width{};
  bool direct{};
};

std::unique_ptr<State> g_state;

const char* required(const char* name) {
  const char* v = std::getenv(name);
  if (!v)
    throw std::runtime_error(std::string(name) + " is not set");
  return v;
}

void flush(const std::uint8_t* at, std::size_t bytes) {
  for (std::size_t o = 0; o < bytes; o += 64)
    __builtin_ia32_clflush(at + o);
  __builtin_ia32_mfence();
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int nxp_open(
    std::uint8_t* tail, std::uint64_t tail_bytes) {
  try {
    const std::string weights = required("LOOM_NPU_WEIGHTS");
    auto state = std::make_unique<State>();
    state->tail = tail;
    const int tiles = std::stoi(required("NXG_TILES"));
    if (tiles < 1 || tiles > 44)
      throw std::runtime_error("expected 1 to 44 NPU row tiles");
    state->cap = tiles * 128;
    if (!(std::ifstream(weights + "/shape") >> state->cols >> state->width) ||
        state->cols <= 0 || state->width <= 0)
      throw std::runtime_error("no shape file in the weights directory");
    const auto padded = std::size_t((state->cap + 511) / 512) * 512;
    const auto capacity = padded * state->cols * sizeof(std::uint16_t);
    if (kAAt + std::size_t(state->cap) * state->width * 2 > kCAt ||
        kCAt + capacity > tail_bytes)
      throw std::runtime_error("projection exceeds the Loom exchange buffer");
    const std::filesystem::path design = required("LOOM_NPU_DESIGN");
    state->direct =
        state->cols == 16384 && state->width == 3072 &&
        std::filesystem::is_regular_file(design / "bfpgemm_rows.xclbin");
    if (state->direct) {
      // Loom flushes the exchange before open. Only the NPU and the GPU
      // touch C until the exchange is torn down.
      auto* out = reinterpret_cast<std::byte*>(tail + kCAt);
      state->gemm = npu::BfpGemm::OpenRows(state->device, design, kArena,
                                           {out, capacity});
    } else {
      state->gemm = npu::BfpGemm::Open(state->device, design, kArena);
    }
    std::vector<std::uint16_t> w(std::size_t(state->cols) * state->width);
    int layers = 0;
    for (int l = 0; l < kLayers; ++l) {
      state->id[l] = -1;
      std::ifstream f(weights + "/" + std::to_string(l) + ".bf16",
                      std::ios::binary);
      if (!f)
        continue;
      const auto bytes = std::streamsize(w.size() * sizeof(std::uint16_t));
      f.read(reinterpret_cast<char*>(w.data()), bytes);
      if (f.gcount() != bytes)
        throw std::runtime_error("short weight file");
      state->id[l] = state->gemm.UploadBf16(state->cols, state->width, w);
      ++layers;
    }
    if (!layers)
      throw std::runtime_error("no layer weights");
    std::fprintf(stderr,
                 "nxp: %d layers, up to %d rows, weights %zu MB, %s output\n",
                 layers, state->cap, state->gemm.arena_used() >> 20,
                 state->direct ? "direct" : "staged");
    g_state = std::move(state);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nxp: open failed: %s\n", e.what());
    return -1;
  }
}

extern "C" __attribute__((visibility("default"))) int nxp_kick(int code) {
  const int layer = code & (kLayers - 1);
  const int rows = std::min((code >> 9) * 16, g_state->cap);
  try {
    if (rows <= 0 || g_state->id[layer] < 0)
      throw std::runtime_error("no job");
    const int cols = g_state->cols, width_in = g_state->width;
    std::uint8_t* a = g_state->tail + kAAt;
    std::uint16_t* c = reinterpret_cast<std::uint16_t*>(g_state->tail + kCAt);
    const auto t0 = std::chrono::steady_clock::now();
    npu::host::ParallelFor(rows, 32, [&](std::size_t lo, std::size_t hi) {
      flush(a + lo * width_in * 2, (hi - lo) * width_in * 2);
    });
    const auto t1 = std::chrono::steady_clock::now();
    if (g_state->direct) {
      g_state->gemm.Run({g_state->id[layer], nullptr, rows, nullptr,
                         reinterpret_cast<const std::uint16_t*>(a)});
    } else {
      const char* split = std::getenv("NXP_SPLIT");
      const int parts = split ? std::clamp(std::atoi(split), 1, rows) : 1;
      const int step = (rows + parts - 1) / parts / 512 * 512 + 512;
      const auto run = [&](int first) {
        const int count = std::min(step, rows - first);
        const npu::BfpGemm::Epilogue store =
            [c, first, cols](int r0, int n, int n0, int width,
                             const std::uint16_t* tile) {
              for (int i = 0; i < n; ++i) {
                auto* out = reinterpret_cast<__m128i*>(
                    c + std::size_t(first + r0 + i) * cols + n0);
                const auto* in = reinterpret_cast<const __m128i*>(
                    tile + std::size_t(i) * kTileWidth);
                for (int j = 0; j < width / 8; ++j)
                  _mm_stream_si128(out + j, _mm_loadu_si128(in + j));
              }
              _mm_sfence();
            };
        g_state->gemm.Run({g_state->id[layer], nullptr, count, nullptr,
                           reinterpret_cast<const std::uint16_t*>(a) +
                               std::size_t(first) * width_in,
                           &store});
      };
      std::vector<std::thread> others;
      for (int first = step; first < rows; first += step)
        others.emplace_back(run, first);
      run(0);
      for (auto& t : others)
        t.join();
    }
    if (std::getenv("NXP_TIME")) {
      const auto t2 = std::chrono::steady_clock::now();
      std::fprintf(stderr, "nxp: rows %d flush %.1f run %.1f ms\n", rows,
                   std::chrono::duration<double, std::milli>(t1 - t0).count(),
                   std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nxp: layer %d, %d rows failed: %s\n", layer, rows,
                 e.what());
    return -1;
  }
}
