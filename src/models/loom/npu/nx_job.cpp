// Loom NPU job: C = A x W^T for LOOM_NPU_PLUGIN on gufo's BfpGemm. The kernel
// writes bf16 A [rows][width] at tail + 4 MiB and reads bf16 C [rows][cols] at
// tail + 136 MiB. Bank B adds 64 MiB to A and 256 MiB to C. LOOM_NPU_WEIGHTS
// holds `shape` ("cols width") and one bf16 [cols][width] file per layer,
// <layer>.bf16.
#include <emmintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

constexpr int kLayers = 64, kModelLayers = 52, kTileWidth = 128;
constexpr std::size_t kAAt = std::size_t(4) << 20, kCAt = std::size_t(136)
                                                          << 20;
constexpr std::size_t kABank = std::size_t(64) << 20;
constexpr std::size_t kCBank = std::size_t(256) << 20;
constexpr std::size_t kExchange = std::size_t(1) << 30;
float from_bf16(std::uint16_t v) {
  const std::uint32_t bits = std::uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

void check_output(const std::uint16_t* a, const std::uint16_t* c,
                  const std::vector<std::uint16_t>& w, int layer, int rows,
                  int cols, int width) {
  double error = 0, norm = 0, input = 0;
  for (const int r : {0, rows / 2, rows - 1})
    for (int n = 0; n < cols; n += 61) {
      double sum = 0;
      for (int k = 0; k < width; ++k)
        sum += double(from_bf16(a[std::size_t(r) * width + k])) *
               from_bf16(w[std::size_t(n) * width + k]);
      const double got = from_bf16(c[std::size_t(r) * cols + n]);
      error += (got - sum) * (got - sum);
      norm += sum * sum;
    }
  for (int k = 0; k < width; ++k)
    input += std::abs(from_bf16(a[k]));
  std::fprintf(stderr,
               "nxp check layer %d rows %d relL2 %.4f |y| %.3g |x0| %.3g\n",
               layer, rows, std::sqrt(error / (norm + 1e-30)), std::sqrt(norm),
               input / width);
}

constexpr std::size_t kArena = std::size_t(1900) << 20;

struct State {
  npu::Device device = npu::Device::Open();
  std::vector<npu::BfpGemm> gemms;
  int id[kLayers];
  int gate_id[kLayers];
  int gate_cols{};
  std::uint8_t* tail{};
  int cap{};
  int cols{};
  int width{};
  bool direct{};
  bool packed{};
  std::vector<std::uint16_t> check[kLayers];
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
        kCAt + kCBank + capacity > kExchange || kExchange > tail_bytes * 4)
      throw std::runtime_error("projection exceeds the Loom exchange buffer");
    const std::filesystem::path design = required("LOOM_NPU_DESIGN");
    state->direct =
        state->cols % 1024 == 0 && !std::getenv("NXP_STAGED") &&
        !std::filesystem::exists(weights + "/gate") &&
        std::filesystem::is_regular_file(design / "bfpgemm_rows.xclbin");
    state->packed = std::getenv("NXP_PACKED") != nullptr;
    if (state->packed && (!state->direct || state->width != 6656))
      throw std::runtime_error("packed input needs direct output");
    const char* arenas = std::getenv("NXP_ARENAS");
    state->gemms.resize(arenas ? std::clamp(std::stoi(arenas), 1, 8) : 1);
    for (npu::BfpGemm& gemm : state->gemms) {
      if (state->direct) {
        // Loom flushes the exchange before open. Only the NPU and the GPU
        // touch C until the exchange is torn down.
        auto* out = reinterpret_cast<std::byte*>(tail + kCAt);
        gemm = npu::BfpGemm::OpenRows(state->device, design, kArena,
                                      {out, kCBank + capacity}, state->cols,
                                      state->width);
        if (state->packed)
          gemm.ImportRows(
              {reinterpret_cast<std::byte*>(tail + kAAt), 2 * kABank});
      } else {
        gemm = npu::BfpGemm::Open(state->device, design, kArena);
      }
    }
    std::fill_n(state->id, kLayers, -1);
    const int arenas_used = int(state->gemms.size());
    std::vector<int> loaded(arenas_used);
    std::vector<std::exception_ptr> failures(arenas_used);
    // One thread per arena; each keeps the serial order, so ids match.
    const auto load = [&](int a) {
      try {
        const npu::host::SharePool share(a, arenas_used);
        std::vector<std::uint16_t> w(std::size_t(state->cols) * state->width);
        for (int l = 0; l < kLayers; ++l) {
          if (l * arenas_used / kModelLayers != a)
            continue;
          std::ifstream f(weights + "/" + std::to_string(l) + ".bf16",
                          std::ios::binary);
          if (!f)
            continue;
          const auto bytes = std::streamsize(w.size() * sizeof(std::uint16_t));
          f.read(reinterpret_cast<char*>(w.data()), bytes);
          if (f.gcount() != bytes)
            throw std::runtime_error("short weight file");
          state->id[l] =
              state->gemms[a].UploadBf16(state->cols, state->width, w);
          if (std::getenv("NXP_CHECK"))
            state->check[l] = w;
          ++loaded[a];
        }
      } catch (...) {
        failures[a] = std::current_exception();
      }
    };
    {
      std::vector<std::jthread> workers;
      for (int a = 0; a < arenas_used; ++a)
        workers.emplace_back(load, a);
    }
    int layers = 0;
    for (int a = 0; a < arenas_used; ++a) {
      if (failures[a])
        std::rethrow_exception(failures[a]);
      layers += loaded[a];
    }
    if (!layers)
      throw std::runtime_error("no layer weights");
    std::fill_n(state->gate_id, kLayers, -1);
    int gate_width = 0;
    if (std::ifstream(weights + "/gate/shape") >> state->gate_cols >>
        gate_width) {
      if (gate_width != state->width || state->gate_cols > state->cols)
        throw std::runtime_error("gate weights do not fit the job");
      std::vector<std::uint16_t> g(std::size_t(state->gate_cols) * gate_width);
      for (int l = 0; l < kLayers; ++l) {
        std::ifstream f(weights + "/gate/" + std::to_string(l) + ".bf16",
                        std::ios::binary);
        if (!f)
          continue;
        const auto bytes = std::streamsize(g.size() * sizeof(std::uint16_t));
        f.read(reinterpret_cast<char*>(g.data()), bytes);
        if (f.gcount() != bytes)
          throw std::runtime_error("short gate weight file");
        state->gate_id[l] =
            state->gemms[l * state->gemms.size() / kModelLayers].UploadBf16(
                state->gate_cols, gate_width, g);
      }
    }
    std::fprintf(stderr,
                 "nxp: %d layers, up to %d rows, weights %zu MB, %s output\n",
                 layers, state->cap, state->gemms[0].arena_used() >> 20,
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
  const bool gate = (code >> 6) & 1;
  const int bank = (code >> 7) & 1;
  const int rows = (code >> 9) * 16;
  try {
    const int id = gate ? g_state->gate_id[layer] : g_state->id[layer];
    if (rows <= 0 || id < 0)
      throw std::runtime_error("no job");
    if (rows > g_state->cap)
      throw std::runtime_error("more rows than NXG_TILES covers");
    const int cols = gate ? g_state->gate_cols : g_state->cols,
              width_in = g_state->width;
    npu::BfpGemm& gemm =
        g_state->gemms[layer * g_state->gemms.size() / kModelLayers];
    std::uint8_t* a = g_state->tail + kAAt + bank * kABank;
    std::uint16_t* c =
        reinterpret_cast<std::uint16_t*>(g_state->tail + kCAt + bank * kCBank);
    const auto t0 = std::chrono::steady_clock::now();
    npu::host::ParallelFor(
        g_state->packed ? 0 : rows, 32, [&](std::size_t lo, std::size_t hi) {
          flush(a + lo * width_in * 2, (hi - lo) * width_in * 2);
        });
    const auto t1 = std::chrono::steady_clock::now();
    if (const char* dump = std::getenv("NXP_DUMP");
        dump && !gate && !bank && layer % 10 == 1) {
      const std::string path =
          std::string(dump) + std::to_string(layer) + ".bf16";
      if (FILE* file = std::fopen(path.c_str(), "wx")) {
        std::fwrite(a, 2 * width_in, std::min(rows, 1024), file);
        std::fclose(file);
      }
    }
    if (g_state->direct && !gate) {
      npu::BfpGemm::Call call{id, nullptr, rows, nullptr,
                              reinterpret_cast<const std::uint16_t*>(a)};
      call.output_offset = bank * kCBank;
      if (g_state->packed) {
        call.x16 = nullptr;
        call.input_offset = bank * kABank;
      }
      gemm.Run(call);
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
        gemm.Run({id, nullptr, count, nullptr,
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
    if (!gate && !g_state->check[layer].empty())
      check_output(reinterpret_cast<const std::uint16_t*>(a), c,
                   g_state->check[layer], layer, rows, cols, width_in);
    if (const char* delay = std::getenv("NXP_DELAY"))
      std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(delay)));
    if (std::getenv("NXP_TIME")) {
      const auto t2 = std::chrono::steady_clock::now();
      std::fprintf(
          stderr,
          "nxp: at %.1f job %d rows %d flush %.1f run %.1f busy %.1f ms\n",
          std::chrono::duration<double, std::milli>(t0.time_since_epoch())
              .count(),
          code & 511, rows,
          std::chrono::duration<double, std::milli>(t1 - t0).count(),
          std::chrono::duration<double, std::milli>(t2 - t1).count(),
          gemm.TakeBusyMs());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "nxp: layer %d, %d rows failed: %s\n", layer, rows,
                 e.what());
    return -1;
  }
}
