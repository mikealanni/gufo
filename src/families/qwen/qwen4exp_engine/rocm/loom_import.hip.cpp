#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {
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
                             std::uint32_t kv_row, std::uint64_t first,
                             std::uint64_t fixed, std::uint64_t page_bytes,
                             std::uint64_t plane_bytes, std::uint32_t ord,
                             bool is_key) {
  const std::uint64_t t = first + blockIdx.x;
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
                                 std::uint32_t width, std::uint64_t first,
                                 std::uint64_t fixed, std::uint64_t page_bytes,
                                 std::uint64_t base, std::uint64_t plane) {
  const std::uint64_t b = first + blockIdx.x;
  const std::uint8_t* src =
      img + fixed + (b / 16) * page_bytes + base + plane + (b % 16) * 256;
  for (std::uint32_t c = threadIdx.x; c < width; c += blockDim.x)
    o[b * width + c] = LoomHalfDev(LoomBf16Dev(src + 2 * c));
}

__device__ inline std::uint16_t LoomBf16Bits(float f) {
  const std::uint32_t x = __float_as_uint(f);
  return static_cast<std::uint16_t>((x + 0x7fffU + ((x >> 16) & 1U)) >> 16);
}
__device__ inline float LoomHalfValue(std::uint16_t v) {
  return __half2float(__ushort_as_half(v));
}

__global__ void LoomRowsOutKernel(const float* src, std::uint16_t* dst,
                                  std::uint64_t n) {
  for (std::uint64_t i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < n; i += std::uint64_t{gridDim.x} * blockDim.x)
    dst[i] = LoomBf16Bits(src[i]);
}

__global__ void LoomKvOutKernel(std::uint8_t* img, const std::uint16_t* rows,
                                std::uint32_t kv_row, std::uint64_t first,
                                std::uint64_t fixed, std::uint64_t page_bytes,
                                std::uint64_t plane_bytes, std::uint32_t ord,
                                bool is_key) {
  const std::uint64_t t = first + blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint64_t page = t / 64, in_page = t % 64, member = in_page % 4;
  std::uint8_t* blk = img + fixed + page * page_bytes + ord * plane_bytes +
                      (in_page / 4 * 2 + head) * 4096;
  const std::uint32_t j = threadIdx.x;
  const std::uint16_t v = rows[t * kv_row + head * 256 + j];
  if (is_key) {
    *reinterpret_cast<std::uint16_t*>(blk + (j / 16 * 4 + member) * 32 +
                                      j % 16 * 2) =
        LoomBf16Bits(LoomHalfValue(v));
  } else {
    *reinterpret_cast<std::uint16_t*>(blk + 2048 + (j * 4 + member) * 2) = v;
  }
}

/// One block's index row, and its 4-bit copy: 32-channel groups scaled to
/// [-7, 7] around 8, 16 rows of 16 words and then 4 half scales per row.
__global__ void LoomPooledOutKernel(
    std::uint8_t* img, const std::uint16_t* rows, std::uint32_t width,
    std::uint64_t first, std::uint64_t fixed, std::uint64_t page_bytes,
    std::uint64_t plane, std::uint64_t packed_plane) {
  constexpr std::uint32_t kGroup = 32;
  constexpr float kSteps = 7.0F;
  constexpr float kFloor = 1.0e-12F;
  const std::uint64_t b = first + blockIdx.x;
  const std::uint32_t group = threadIdx.x;
  if (group * kGroup >= width)
    return;
  std::uint8_t* page = img + fixed + (b / 16) * page_bytes;
  const std::uint32_t row = b % 16;
  auto* out = reinterpret_cast<std::uint16_t*>(page + plane + row * 256);
  float values[kGroup];
  float peak = 0.0F;
  for (std::uint32_t i = 0; i < kGroup; ++i) {
    const std::uint16_t v =
        LoomBf16Bits(LoomHalfValue(rows[b * width + group * kGroup + i]));
    out[group * kGroup + i] = v;
    values[i] = __uint_as_float(std::uint32_t{v} << 16);
    peak = fmaxf(peak, fabsf(values[i]));
  }
  const bool zero = peak <= kFloor;
  const std::uint16_t scale_bits =
      zero ? std::uint16_t{0} : LoomHalfDev(fmaxf(peak / kSteps, kFloor));
  const float scale = LoomHalfValue(scale_bits);
  auto* words =
      reinterpret_cast<std::uint32_t*>(page + packed_plane + row * 64);
  for (std::uint32_t w = 0; w < 4; ++w) {
    std::uint32_t word = 0;
    for (std::uint32_t i = 0; i < 8; ++i) {
      std::uint32_t q = 8;
      if (!zero)
        q = static_cast<std::uint32_t>(
            static_cast<int>(fmaxf(
                fminf(rintf(values[w * 8 + i] / scale), kSteps), -kSteps)) +
            8);
      word |= q << ((i & 1U) * 16 + (i >> 1 & 1U) * 4 + (i >> 2 & 1U) * 8);
    }
    words[group * 4 + w] = word;
  }
  reinterpret_cast<std::uint16_t*>(page + packed_plane + 1024 +
                                   row * 8)[group] = scale_bits;
}

}  // namespace

void LoomExportRows(const float* src, void* dst, std::uint64_t n,
                    hipStream_t stream) {
  hipLaunchKernelGGL(
      LoomRowsOutKernel, dim3(static_cast<unsigned>((n + 255) / 256)),
      dim3(kLoomThreads), 0, stream, src, static_cast<std::uint16_t*>(dst), n);
}
void LoomExportKv(void* img, const void* rows, std::uint32_t kv_row,
                  std::uint64_t first, std::uint64_t positions,
                  std::uint64_t fixed, std::uint64_t page_bytes,
                  std::uint64_t plane_bytes, std::uint32_t ord, bool is_key,
                  hipStream_t stream) {
  if (first >= positions)
    return;
  hipLaunchKernelGGL(LoomKvOutKernel,
                     dim3(static_cast<unsigned>(positions - first), 2),
                     dim3(256), 0, stream, static_cast<std::uint8_t*>(img),
                     static_cast<const std::uint16_t*>(rows), kv_row, first,
                     fixed, page_bytes, plane_bytes, ord, is_key);
}
void LoomExportPooled(void* img, const void* rows, std::uint32_t width,
                      std::uint64_t first, std::uint64_t blocks,
                      std::uint64_t fixed, std::uint64_t page_bytes,
                      std::uint64_t plane, std::uint64_t packed_plane,
                      hipStream_t stream) {
  if (first >= blocks)
    return;
  hipLaunchKernelGGL(
      LoomPooledOutKernel, dim3(static_cast<unsigned>(blocks - first)),
      dim3((width + 31) / 32), 0, stream, static_cast<std::uint8_t*>(img),
      static_cast<const std::uint16_t*>(rows), width, first, fixed, page_bytes,
      plane, packed_plane);
}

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
                  std::uint64_t first, std::uint64_t positions,
                  std::uint64_t fixed, std::uint64_t page_bytes,
                  std::uint64_t plane_bytes, std::uint32_t ord, bool is_key,
                  hipStream_t stream) {
  if (first >= positions)
    return;
  hipLaunchKernelGGL(
      LoomKvKernel, dim3(static_cast<unsigned>(positions - first), 2),
      dim3(256), 0, stream, static_cast<const std::uint8_t*>(img),
      static_cast<std::uint16_t*>(o), kv_row, first, fixed, page_bytes,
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
                      std::uint64_t first, std::uint64_t blocks,
                      std::uint64_t fixed, std::uint64_t page_bytes,
                      std::uint64_t base, std::uint64_t plane,
                      hipStream_t stream) {
  if (first >= blocks)
    return;
  hipLaunchKernelGGL(
      LoomPooledKernel, dim3(static_cast<unsigned>(blocks - first)),
      dim3(kLoomThreads), 0, stream, static_cast<const std::uint8_t*>(img),
      static_cast<std::uint16_t*>(o), width, first, fixed, page_bytes, base,
      plane);
}

}  // namespace gufo::models::qwen4exp::rocm
