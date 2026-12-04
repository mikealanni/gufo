#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace q = gufo::models::qwen38_flash_next::rocm;

namespace {

constexpr int kWarmup = 3;
constexpr int kIters = 20;

std::uint32_t Next(std::uint32_t* s) {
  *s = *s * 1664525U + 1013904223U;
  return *s >> 8;
}

void Run(std::size_t batch, std::size_t m, std::size_t k) {
  const std::size_t blocks = m * (k / 32);
  std::vector<std::uint8_t> w(blocks * 34 + 4096);
  std::uint32_t s = 12345;
  for (std::size_t b = 0; b < blocks; ++b) {
    auto* p = w.data() + b * 34;
    const std::uint16_t d = 0x2000 + (Next(&s) & 0x3FF);
    p[0] = d & 0xFF;
    p[1] = d >> 8;
    for (int i = 0; i < 32; ++i) {
      p[2 + i] = static_cast<std::uint8_t>(Next(&s));
    }
  }
  std::vector<float> x(batch * k);
  for (auto& v : x) {
    v = (static_cast<float>(Next(&s) & 0xFFFF) / 32768.0F) - 1.0F;
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  void* d_t = nullptr;
  (void)hipMalloc(&d_w, w.size());
  (void)hipMalloc(&d_x, x.size() * 4);
  (void)hipMalloc(&d_y, batch * m * 4);
  (void)hipMalloc(&d_t, q::Q8TiledBytes(batch, k));
  (void)hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice);
  (void)hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice);
  q::QuantizeQ8Tiled(d_x, d_t, batch, k, nullptr);
  for (int i = 0; i < kWarmup; ++i) {
    q::W8A8Gemm(d_w, d_t, d_y, batch, m, k, nullptr);
  }
  hipEvent_t a;
  hipEvent_t b;
  (void)hipEventCreate(&a);
  (void)hipEventCreate(&b);
  (void)hipEventRecord(a, nullptr);
  for (int i = 0; i < kIters; ++i) {
    q::W8A8Gemm(d_w, d_t, d_y, batch, m, k, nullptr);
  }
  (void)hipEventRecord(b, nullptr);
  (void)hipEventSynchronize(b);
  float ms = 0;
  (void)hipEventElapsedTime(&ms, a, b);
  ms /= kIters;
  std::vector<std::uint32_t> y(batch * m);
  (void)hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost);
  std::uint64_t h = 1469598103934665603ULL;
  for (auto v : y) {
    h = (h ^ v) * 1099511628211ULL;
  }
  std::printf("batch %zu m %zu k %zu: %.3f ms %.1f TOPS hash %016llx\n", batch,
              m, k, ms, 2.0 * batch * m * k / (ms * 1e-3) / 1e12,
              static_cast<unsigned long long>(h));
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_y);
  (void)hipFree(d_t);
}

}  // namespace

int main() {
  Run(8192, 2048, 4096);
  Run(8192, 2048, 2048);
  Run(8192, 1024, 2048);
  Run(8192, 6144, 2048);
  Run(2048, 2048, 4096);
  Run(128, 2048, 4096);
  Run(8192, 4096, 2048);
  Run(8192, 512, 2048);
  Run(8192, 256, 8192);
  Run(4096, 2048, 4096);
  return 0;
}
