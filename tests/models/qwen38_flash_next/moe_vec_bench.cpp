// Times the routed decode matvec (qfn_mmq_moe_vec) per weight format at the
// down-projection shape (diagnostic): effective weight bandwidth shows how
// close each format gets to DRAM speed.
//
// moe_vec_bench [reps] [rows] [cols] [used]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

struct Format {
  const char* name;
  int type;
  std::size_t block_elems;
  std::size_t block_bytes;
};

double TimeMs(int reps, const std::function<void()>& launch) {
  hipEvent_t a, b;
  Check(hipEventCreate(&a), "ev");
  Check(hipEventCreate(&b), "ev");
  for (int i = 0; i < 3; ++i)
    launch();
  Check(hipDeviceSynchronize(), "warm");
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    Check(hipEventRecord(a, nullptr), "rec");
    launch();
    Check(hipEventRecord(b, nullptr), "rec");
    Check(hipEventSynchronize(b), "sync");
    Check(hipEventElapsedTime(&ms[i], a, b), "elapsed");
  }
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

}  // namespace

int main(int argc, char** argv) try {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 40;
  const int m = argc > 2 ? std::atoi(argv[2]) : 2048;
  const int k = argc > 3 ? std::atoi(argv[3]) : 512;
  const int used = argc > 4 ? std::atoi(argv[4]) : 8;
  qfn_mmq_init(0);
  const Format formats[] = {{"Q8_0", 8, 32, 34},
                            {"Q6_K", 14, 256, 210},
                            {"Q5_K", 13, 256, 176},
                            {"Q5_1", 7, 32, 24},
                            {"Q4_K", 12, 256, 144}};
  std::printf("routed matvec %d rows x %d cols, %d experts used\n", m, k, used);
  for (int n : {1, 2, 3}) {
    std::printf("n=%d tokens\n", n);
    const int slots = n * used;
    float* x = nullptr;
    float* out = nullptr;
    std::int32_t* ids = nullptr;
    Check(hipMalloc(&x, std::size_t{8} * k * sizeof(float)), "x");
    Check(hipMalloc(&out, std::size_t{8} * used * m * sizeof(float)), "out");
    Check(hipMalloc(&ids, slots * sizeof(std::int32_t)), "ids");
    std::vector<float> hx(std::size_t{8} * k, 0.01F);
    Check(hipMemcpy(x, hx.data(), hx.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "x up");
    // Distinct experts per token slot, as routing mostly picks.
    std::vector<std::int32_t> hi(slots);
    for (int i = 0; i < slots; ++i)
      hi[i] = i % 64;
    Check(hipMemcpy(ids, hi.data(), slots * sizeof(std::int32_t),
                    hipMemcpyHostToDevice),
          "ids up");
    for (const auto& f : formats) {
      constexpr int kExperts = 64;
      const std::size_t bytes = std::size_t{kExperts} * m *
                                (std::size_t{static_cast<unsigned>(k)} /
                                 f.block_elems) *
                                f.block_bytes;
      const int copies = static_cast<int>(
          std::clamp<std::size_t>((std::size_t{1} << 29) / bytes + 1, 2, 8));
      std::vector<void*> ws(copies);
      std::vector<std::uint8_t> filler(std::min<std::size_t>(bytes, 1 << 26));
      for (std::size_t i = 0; i < filler.size(); ++i)
        filler[i] = static_cast<std::uint8_t>(i * 2654435761u >> 24);
      for (auto& w : ws) {
        Check(hipMalloc(&w, bytes + 4096), "w");
        for (std::size_t off = 0; off < bytes; off += filler.size())
          Check(hipMemcpy(static_cast<char*>(w) + off, filler.data(),
                          std::min(filler.size(), bytes - off),
                          hipMemcpyHostToDevice),
                "w up");
      }
      int rc = 0;
      int call = 0;
      const double ms = TimeMs(reps, [&] {
        rc |= qfn_mmq_moe_vec(f.type, ws[call++ % copies], x, ids, out, m, k, n,
                              kExperts, used, nullptr);
      });
      // Bytes the call actually reads: each used expert's rows once.
      const double read =
          static_cast<double>(slots) * m * (k / f.block_elems) * f.block_bytes;
      if (rc != 0) {
        std::printf("  %-5s unsupported (rc %d)\n", f.name, rc);
      } else {
        std::printf("  %-5s %8.1f us  %6.2f MB read  %6.1f GB/s\n", f.name,
                    ms * 1000.0, read / 1e6, read / (ms * 1e6));
      }
      for (auto w : ws)
        Check(hipFree(w), "free w");
    }
    Check(hipFree(x), "free");
    Check(hipFree(out), "free");
    Check(hipFree(ids), "free");
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
