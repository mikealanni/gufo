#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels.hpp"

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr std::uint32_t kLoomThreads = 256;

__device__ inline float LoomBf16Dev(const std::uint8_t* p) {
  const std::uint16_t v = *reinterpret_cast<const std::uint16_t*>(p);
  return __uint_as_float(std::uint32_t{v} << 16);
}
__device__ inline std::uint16_t LoomHalfDev(float f) {
  return __half_as_ushort(__float2half(f));
}

__global__ void LoomConvKernel(const std::uint8_t* src, float* dst,
                               std::uint64_t n) {
  for (std::uint64_t i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < n; i += std::uint64_t{gridDim.x} * blockDim.x)
    dst[i] = LoomBf16Dev(src + 2 * i);
}

__global__ void LoomCopyKernel(const std::uint8_t* src, std::uint8_t* dst,
                               std::uint64_t bytes16) {
  const auto* s = reinterpret_cast<const uint4*>(src);
  auto* d = reinterpret_cast<uint4*>(dst);
  for (std::uint64_t i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < bytes16; i += std::uint64_t{gridDim.x} * blockDim.x)
    d[i] = s[i];
}

__global__ void LoomKvKernel(const std::uint8_t* img, std::uint16_t* o,
                             std::uint32_t kv_row, std::uint64_t fixed,
                             std::uint64_t page_bytes,
                             std::uint64_t plane_bytes, std::uint32_t ord,
                             bool is_key) {
  const std::uint64_t t = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint64_t page = t / 64, in_page = t % 64, pblk = in_page / 4,
                      member = in_page % 4;
  const std::uint8_t* plane =
      img + fixed + page * page_bytes + ord * plane_bytes;
  const std::uint8_t* blk = plane + (pblk * 2 + head) * 4096;
  const std::uint32_t j = threadIdx.x;
  std::uint16_t* row = o + t * kv_row + head * 256;
  if (is_key) {
    const std::uint32_t grp = j / 16, comp = j % 16;
    row[j] = LoomHalfDev(LoomBf16Dev(blk + (grp * 4 + member) * 32 + comp * 2));
  } else {
    row[j] = *reinterpret_cast<const std::uint16_t*>(blk + 2048 +
                                                     (j * 4 + member) * 2);
  }
}

__global__ void LoomIndexerKernel(const std::uint8_t* src, float* dst,
                                  std::uint64_t n) {
  for (std::uint64_t i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < n; i += std::uint64_t{gridDim.x} * blockDim.x)
    dst[i] = LoomBf16Dev(src + 2 * i);
}

__global__ void LoomPooledKernel(const std::uint8_t* img, std::uint16_t* o,
                                 std::uint32_t width, std::uint64_t fixed,
                                 std::uint64_t page_bytes, std::uint64_t base,
                                 std::uint64_t plane) {
  const std::uint64_t b = blockIdx.x;
  const std::uint8_t* src =
      img + fixed + (b / 16) * page_bytes + base + plane + (b % 16) * 256;
  for (std::uint32_t c = threadIdx.x; c < width; c += blockDim.x)
    o[b * width + c] = LoomHalfDev(LoomBf16Dev(src + 2 * c));
}

}  // namespace

void LoomImportConv(const void* src, float* dst, std::uint64_t n,
                    hipStream_t stream) {
  hipLaunchKernelGGL(LoomConvKernel,
                     dim3(static_cast<unsigned>((n + 255) / 256)),
                     dim3(kLoomThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src), dst, n);
}
void LoomImportCopy(const void* src, void* dst, std::uint64_t bytes,
                    hipStream_t stream) {
  const std::uint64_t n16 = bytes / 16;
  hipLaunchKernelGGL(LoomCopyKernel,
                     dim3(static_cast<unsigned>(
                         std::min<std::uint64_t>((n16 + 255) / 256, 4096))),
                     dim3(kLoomThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src),
                     static_cast<std::uint8_t*>(dst), n16);
}
void LoomImportKv(const void* img, void* o, std::uint32_t kv_row,
                  std::uint64_t positions, std::uint64_t fixed,
                  std::uint64_t page_bytes, std::uint64_t plane_bytes,
                  std::uint32_t ord, bool is_key, hipStream_t stream) {
  hipLaunchKernelGGL(LoomKvKernel, dim3(static_cast<unsigned>(positions), 2),
                     dim3(256), 0, stream,
                     static_cast<const std::uint8_t*>(img),
                     static_cast<std::uint16_t*>(o), kv_row, fixed, page_bytes,
                     plane_bytes, ord, is_key);
}
void LoomImportIndexer(const void* src, float* dst, std::uint64_t n,
                       hipStream_t stream) {
  hipLaunchKernelGGL(LoomIndexerKernel,
                     dim3(static_cast<unsigned>((n + 255) / 256)),
                     dim3(kLoomThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src), dst, n);
}
void LoomImportPooled(const void* img, void* o, std::uint32_t width,
                      std::uint64_t blocks, std::uint64_t fixed,
                      std::uint64_t page_bytes, std::uint64_t base,
                      std::uint64_t plane, hipStream_t stream) {
  if (blocks == 0)
    return;
  hipLaunchKernelGGL(
      LoomPooledKernel, dim3(static_cast<unsigned>(blocks)), dim3(kLoomThreads),
      0, stream, static_cast<const std::uint8_t*>(img),
      static_cast<std::uint16_t*>(o), width, fixed, page_bytes, base, plane);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
