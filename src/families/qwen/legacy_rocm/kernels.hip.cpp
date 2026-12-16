#include "src/families/qwen/legacy_rocm/kernels.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hipcub/block/block_radix_sort.hpp>
#include <hipcub/block/block_reduce.hpp>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/legacy_rocm/mtp_sampling.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo {
namespace {
#include "src/runtime/quant/ggml_iq_grids.inc"
}  // namespace

const std::uint32_t* Iq2xxsGridWords() noexcept {
  return reinterpret_cast<const std::uint32_t*>(kIq2xxsGrid);
}

const std::uint32_t* Iq2sGridWords() noexcept {
  return reinterpret_cast<const std::uint32_t*>(kIq2sGrid);
}
}  // namespace gufo

// HIP kernels follow the layouts and operator formulas in reference.cpp.

namespace gufo::models::qwen38_flash_next::rocm {
namespace {

constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}
/// One block_q8_1 (mmq's decode activation format): d and the row sum, then
/// the 32 codes.
struct Q8_1Block {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_1Block) == 36);

/// Keeps fast-math from folding a stored value's arithmetic into what
/// follows: the quantization must see exactly the float that was stored.
__device__ __forceinline__ float Materialize(float v) {
  asm volatile("" : "+v"(v));
  return v;
}

/// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset) does
/// across a wave32. On gfx1151 it is a DPP row_xmask (offsets below 16) or
/// v_permlanex16 (16): a register move instead of an LDS crossbar round trip
/// (ds_bpermute). Only the transport differs, so reductions stay bitwise;
/// every lane must be active, as the shuffle's callers already require.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ unsigned XorLane(unsigned v, int offset) {
  return static_cast<unsigned>(XorLane(static_cast<int>(v), offset));
}

__device__ __forceinline__ float XorLane(float v, int offset) {
  return __builtin_bit_cast(float, XorLane(__builtin_bit_cast(int, v), offset));
}

/// mmq's quantize_q8_1 for element `i` of contiguous rows (row width a
/// multiple of 32), byte for byte: lane i % 32 of an aligned 32-lane group
/// holds element i, and all 32 lanes call this together. A producer that
/// stores `v` and calls this saves the separate quantization launch while
/// handing the projection identical codes.
__device__ __forceinline__ void QuantizeQ8_1Lane(float v, void* y,
                                                 std::size_t i) {
  const float xi = Materialize(v);
  float amax = fabsf(xi);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const std::int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
  // The block sum is d*sum(q), as in quantize_q8_1. The steps are spelled
  // out: after the divergent `q`, a `#pragma unroll` loop stays rolled and
  // dispatches XorLane's switch at run time, doubling HcCombineKernel.
  int sumq = q;
  sumq += XorLane(sumq, 16);
  sumq += XorLane(sumq, 8);
  sumq += XorLane(sumq, 4);
  sumq += XorLane(sumq, 2);
  sumq += XorLane(sumq, 1);
  Q8_1Block* blocks = static_cast<Q8_1Block*>(y);
  blocks[i / 32].qs[i % 32] = q;
  if (i % 32 == 0) {
    blocks[i / 32].ds = make_half2(d, d * sumq);
  }
}

__device__ __forceinline__ float Bf16ToF32(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

/// Reads element i of a Q8_0 / Q6_K / F32 / BF16 / F16 row.
__device__ __forceinline__ float RowElement(const void* row, WeightType type,
                                            std::uint32_t i) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<const float*>(row)[i];
    case WeightType::kBF16:
      return Bf16ToF32(static_cast<const std::uint16_t*>(row)[i]);
    case WeightType::kF16:
      return __half2float(static_cast<const __half*>(row)[i]);
    case WeightType::kQ8_0: {
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 34;
      const __half d = *reinterpret_cast<const __half*>(blk);
      const auto q = static_cast<const std::int8_t*>(
          static_cast<const void*>(blk + 2))[i % 32];
      return __half2float(d) * static_cast<float>(q);
    }
    case WeightType::kIQ4_NL: {
      constexpr std::int8_t kValues[16] = {-127, -104, -83, -65, -49, -35,
                                           -22,  -10,  1,   13,  25,  38,
                                           53,   69,   89,  113};
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 32) * 18;
      const std::uint32_t j = i % 32;
      const std::uint8_t byte = blk[2 + (j % 16)];
      const std::uint8_t nib = j < 16 ? (byte & 15U) : (byte >> 4U);
      return __half2float(*reinterpret_cast<const __half*>(blk)) *
             static_cast<float>(kValues[nib]);
    }
    case WeightType::kQ6_K: {
      // block_q6_K: 128 low nibbles, 64 high 2-bit pairs, 16 int8 scales and
      // a half scale. `half` picks the nibble byte, `segment` the nibble and
      // the scale pair, `lane` the byte inside both planes.
      const auto* blk = static_cast<const std::uint8_t*>(row) + (i / 256) * 210;
      const std::uint32_t half = (i >> 7U) & 1U;
      const std::uint32_t within = i & 127U;
      const std::uint32_t segment = within >> 5U;
      const std::uint32_t lane = within & 31U;
      const std::uint8_t* ql = blk + (half * 64U);
      const std::uint8_t nibble =
          segment < 2U ? static_cast<std::uint8_t>(ql[lane + (segment * 32U)] &
                                                   15U)
                       : static_cast<std::uint8_t>(
                             ql[lane + ((segment - 2U) * 32U)] >> 4U);
      const std::uint8_t high = static_cast<std::uint8_t>(
          (blk[128U + (half * 32U) + lane] >> (segment * 2U)) & 3U);
      const std::int8_t sc = static_cast<std::int8_t>(
          blk[192U + (half * 8U) + (lane >> 4U) + (segment * 2U)]);
      const auto quant = static_cast<int>((high << 4U) | nibble) - 32;
      return __half2float(*reinterpret_cast<const __half*>(blk + 208U)) *
             static_cast<float>(sc) * static_cast<float>(quant);
    }
  }
  return 0.0f;
}

__device__ __forceinline__ std::size_t RowBytes(WeightType type,
                                                std::uint32_t k) {
  switch (type) {
    case WeightType::kF32:
      return static_cast<std::size_t>(k) * 4;
    case WeightType::kBF16:
    case WeightType::kF16:
      return static_cast<std::size_t>(k) * 2;
    case WeightType::kQ8_0:
      return static_cast<std::size_t>(k / 32) * 34;
    case WeightType::kQ6_K:
      return static_cast<std::size_t>(k / 256) * 210;
    case WeightType::kIQ4_NL:
      return static_cast<std::size_t>(k / 32) * 18;
  }
  return 0;
}

/// One wave per Q8_0 block: decodes 32 consecutive Q6_K elements and writes
/// them as block_q8_0 (half scale, 32 int8).
__global__ void Q6KToQ8Kernel(const void* src, void* dst,
                              std::size_t n_blocks) {
  const std::size_t blk = static_cast<std::size_t>(blockIdx.x) *
                              (blockDim.x / 32) +
                          threadIdx.x / 32;
  if (blk >= n_blocks) {
    return;
  }
  const std::uint32_t lane = threadIdx.x % 32;
  const std::size_t e = blk * 32 + lane;
  const float v = RowElement(src, WeightType::kQ6_K, static_cast<std::uint32_t>(e));
  float amax = fabsf(v);
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, XorLane(amax, offset));
  }
  const float d = amax / 127.0f;
  const float inv = d > 0.0f ? 1.0f / d : 0.0f;
  auto* out = static_cast<std::uint8_t*>(dst) + blk * 34;
  if (lane == 0) {
    *reinterpret_cast<__half*>(out) = __float2half(d);
  }
  reinterpret_cast<std::int8_t*>(out + 2)[lane] =
      static_cast<std::int8_t>(roundf(v * inv));
}

/// Sum over one wave; every lane receives the total. The wave-per-row
/// kernels split rows across lanes (gfx1151 runs wave32).
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  return v;
}

/// Block-wide sum over kThreads threads; every thread receives the total.
__device__ float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

__device__ float BlockMax(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, XorLane(v, offset));
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = -INFINITY;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total = fmaxf(total, shared[w]);
  }
  return total;
}

__global__ void EmbedKernel(const void* table, WeightType type,
                            const std::int32_t* tokens, float* res,
                            std::uint32_t hidden, std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const auto* row = static_cast<const std::uint8_t*>(table) +
                    RowBytes(type, hidden) * tokens[t];
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = RowElement(row, type, i);
    for (std::uint32_t s = 0; s < streams; ++s) {
      res[(static_cast<std::size_t>(t) * streams + s) * hidden + i] = v;
    }
  }
}

__global__ void RmsNormKernel(const float* x, const float* gamma, float* out,
                              std::uint32_t group_dim, std::uint32_t groups,
                              float eps) {
  __shared__ float shared[32];
  const std::size_t row = blockIdx.x;
  const float* src = x + row * group_dim;
  float* dst = out + row * group_dim;
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    ss += src[i] * src[i];
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
  // A grouped norm shares one gamma row across the groups of a token.
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  for (std::uint32_t i = threadIdx.x; i < group_dim; i += blockDim.x) {
    dst[i] = src[i] * scale * (g != nullptr ? g[i] : 1.0f);
  }
}

/// RmsNormKernel for rows of exactly kPer * kThreads elements: every load,
/// gamma included, is issued before the sum and the scaling pass reuses the
/// registers. Each thread keeps its elements and its fma chain in the same
/// order, so the sums and the outputs are bit for bit those of the loop.
template<unsigned kPer>
__global__ void RmsNormCachedKernel(const float* x, const float* gamma,
                                    float* out, std::uint32_t group_dim,
                                    std::uint32_t groups, float eps) {
  __shared__ float shared[32];
  const std::size_t row = blockIdx.x;
  const float* src = x + row * group_dim;
  float* dst = out + row * group_dim;
  const float* g =
      gamma == nullptr ? nullptr : gamma + (row % groups) * group_dim;
  float v[kPer];
  float gv[kPer];
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    v[j] = src[threadIdx.x + j * kThreads];
  }
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    gv[j] = g != nullptr ? g[threadIdx.x + j * kThreads] : 1.0f;
  }
  float ss = 0.0f;
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    ss = Materialize(__builtin_fmaf(v[j], v[j], ss));
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(group_dim) + eps);
#pragma unroll
  for (unsigned j = 0; j < kPer; ++j) {
    dst[threadIdx.x + j * kThreads] = Materialize(v[j] * scale) * gv[j];
  }
}

/// grid (tokens, hidden chunks of kThreads): the stream loop stays inside
/// the thread. With `inject_w` every block also contributes its slice of the
/// inject dot products, written as partial sums [t][stream][chunk] that
/// HcCombine totals (a fixed-order reduction, so the result is stable).
/// `kStreams` fixes the stream count (0: the `streams` argument, up to 8) so
/// the stream loops unroll: every read is issued up front, the inject
/// weights before the `mixed` store, and the sums still run stream by
/// stream in order.
template<std::uint32_t kStreams>
__global__ void HcMixEpilogueKernel(const float* xn, const float* gate,
                                    const float* inject_w, float* mixed,
                                    float* inject, std::uint32_t hidden,
                                    std::uint32_t streams, void* mixed_q8) {
  constexpr std::uint32_t kMaxStreams = 8;
  constexpr std::uint32_t kSlots = kStreams != 0 ? kStreams : kMaxStreams;
  if constexpr (kStreams != 0) {
    streams = kStreams;
  }
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(streams) * hidden;
  const float* x = xn + static_cast<std::size_t>(t) * hc_dim;
  const float* g = gate + static_cast<std::size_t>(t) * hc_dim;
  const bool live = i < hidden;
  float v[kSlots];
  float gv[kSlots];
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = live && s < streams ? x[idx] : 0.0f;
    gv[s] = live && s < streams ? g[idx] : 0.0f;
  }
  float wv[kSlots][kSlots];
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kSlots; ++s) {
      wv[o][s] =
          inject_w != nullptr && live && o < streams && s < streams
              ? inject_w[o * hc_dim + static_cast<std::size_t>(s) * hidden + i]
              : 0.0f;
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    if (live && s < streams) {
      acc = Materialize(acc + v[s] * SigmoidF(gv[s]));
    }
  }
  if (live) {
    const float out = acc / static_cast<float>(streams);
    mixed[static_cast<std::size_t>(t) * hidden + i] = out;
    // hidden % 32 == 0, so whole 32-lane groups take this branch together.
    if (mixed_q8 != nullptr) {
      QuantizeQ8_1Lane(out, mixed_q8, static_cast<std::size_t>(t) * hidden + i);
    }
  }
  if (inject_w == nullptr) {
    return;
  }
  // All inject dots reduce through one shared pass: wave sums first, then
  // one thread per logit totals the waves.
  __shared__ float partial[kMaxStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
    if (o >= streams) {
      break;
    }
    float dot = 0.0f;
    if (live) {
#pragma unroll
      for (std::uint32_t s = 0; s < kSlots; ++s) {
        if (s < streams) {
          dot = Materialize(dot + wv[o][s] * v[s]);
        }
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < streams) {
    float total = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * streams + threadIdx.x) * gridDim.y +
           blockIdx.y] = total;
  }
}

/// Four adjacent hidden lanes per thread. This keeps the stream arithmetic in
/// registers while cutting the number of blocks and inject partials by almost
/// four for the model's 2,560-wide, four-stream rows.
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

template<typename XnT>
__global__ void HcMixEpilogueVec4Kernel(const XnT* xn, const float* gate,
                                        const float* inject_w, float* mixed,
                                        float* inject, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const XnT* x = xn + static_cast<std::size_t>(t) * hc_dim;
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = i < hidden ? Load4(x + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      const float4 g = *reinterpret_cast<const float4*>(
          gate + static_cast<std::size_t>(t) * hc_dim + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (i < hidden) {
    constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
  }
  if (inject_w == nullptr) {
    return;
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    const float* w = inject_w + static_cast<std::size_t>(o) * hc_dim;
    float dot = 0.0F;
    if (i < hidden) {
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(
            w + static_cast<std::size_t>(s) * hidden + i);
        dot += q.x * v[s].x;
        dot += q.y * v[s].y;
        dot += q.z * v[s].z;
        dot += q.w * v[s].w;
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.y +
           blockIdx.y] = total;
  }
}

/// The W8A8 GEMM's activation tiles: 16 tokens x one 32-wide K block,
/// codes in fragment order (two 256-byte halves of 16 tokens x 16 codes)
/// followed by the sixteen per-token scales.
constexpr std::size_t kQ8ActTileTokens = 16;
constexpr std::size_t kQ8ActTileBytes = 576;
constexpr std::size_t kQ8ActScaleOffset = 512;
__device__ __forceinline__ std::int8_t* Q8ActTile(void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}

/// One token per block keeps independent rows in flight. The FP32 mixed
/// row, optional F16/Q8 projection inputs and inject partials share one
/// read of the four residual streams. Grid: (inject parts, tokens).
template<bool kMix = true>
__global__ void HcMixEpilogueF16Kernel(const __half* xn, const float* gate,
                                       const float* inject_w, float* mixed,
                                       __half* mixed_half, void* mixed_q8,
                                       float* inject, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t part = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (part * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const bool live = i < hidden;
  float4 wq[kStreams][kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[o][s] = live && inject_w != nullptr
                     ? *reinterpret_cast<const float4*>(
                           inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                           (static_cast<std::size_t>(s) * hidden) + i)
                     : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
  constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = (static_cast<std::size_t>(t) * hc_dim) +
                            (static_cast<std::size_t>(s) * hidden) + i;
    v[s] = live ? Load4(xn + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (kMix && live) {
      const float4 g = *reinterpret_cast<const float4*>(gate + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (kMix && live) {
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
    if (mixed_half != nullptr) {
      __half* out = mixed_half + (static_cast<std::size_t>(t) * hidden) + i;
      *reinterpret_cast<__half2*>(out) = __floats2half2_rn(acc.x, acc.y);
      *reinterpret_cast<__half2*>(out + 2) = __floats2half2_rn(acc.z, acc.w);
    }
  }
  if (kMix && mixed_q8 != nullptr) {
    // Eight lanes hold one 32-wide block (every lane joins the reduction).
    float max_abs = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)),
                          fmaxf(fabsf(acc.z), fabsf(acc.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (live) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(acc.w * id))));
      const std::size_t kb = i / 32;
      const std::uint32_t pos = i % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(mixed_q8, hidden / 32, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if (inject_w == nullptr) {
    return;
  }
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    // HcInjectPart's order, pinned: one product, then FMAs in stream and
    // component order. A plain `dot +=` chain is contracted and reassociated
    // differently per instantiation under fast-math, so a short prefill
    // pass (this epilogue) and a wide one (the combine's fused partials)
    // gave the same token different inject logits in the last bit.
    float dot = __fmul_rn(wq[o][0].x, v[0].x);
    dot = __fmaf_rn(wq[o][0].y, v[0].y, dot);
    dot = __fmaf_rn(wq[o][0].z, v[0].z, dot);
    dot = __fmaf_rn(wq[o][0].w, v[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[o][s].x, v[s].x, dot);
      dot = __fmaf_rn(wq[o][s].y, v[s].y, dot);
      dot = __fmaf_rn(wq[o][s].z, v[s].z, dot);
      dot = __fmaf_rn(wq[o][s].w, v[s].w, dot);
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }

  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      total = __fadd_rn(total, partial[threadIdx.x][w]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           part] = total;
  }
}

/// HcCombineKernel's tiled-Q8 store of element i of stream s: a wave holds
/// one 32-wide block of the row, quantized for the next mixer's W8A8 down
/// projection, K = streams * hidden.
__device__ __forceinline__ void QuantizeQ8TiledLane(
    float v, void* xn_q8, std::uint32_t t, std::uint32_t s, std::uint32_t i,
    std::uint32_t hidden, std::uint32_t streams) {
  float max_abs = fabsf(v);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(v * id));
  const std::size_t num_blocks =
      (static_cast<std::size_t>(streams) * hidden) / 32;
  const std::size_t kb = (static_cast<std::size_t>(s) * hidden + i) / 32;
  const std::size_t lane = threadIdx.x & 31u;
  std::int8_t* tile = Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
  const std::size_t tl = t % kQ8ActTileTokens;
  tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
  if (lane == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// Up to kMaxParts inject partials held in registers: every load issues
/// before the first add (indices clamped, so none waits behind a branch),
/// and Sum adds parts[0] + ... + parts[n - 1] in order from zero.
struct InjectParts {
  static constexpr std::uint32_t kMaxParts = 16;
  const float* parts;
  std::uint32_t n;
  float v[kMaxParts];

  __device__ __forceinline__ InjectParts(const float* p, std::uint32_t count)
      : parts(p), n(count) {
    if (n - 1 < kMaxParts) {
#pragma unroll
      for (std::uint32_t i = 0; i < kMaxParts; ++i) {
        v[i] = parts[i < n ? i : n - 1];
      }
    }
  }

  __device__ __forceinline__ float Sum() const {
    float total = Materialize(0.0f);
    if (n - 1 >= kMaxParts) {
      for (std::uint32_t i = 0; i < n; ++i) {
        total += parts[i];
      }
      return total;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kMaxParts; ++i) {
      if (i < n) {
        total = Materialize(total + v[i]);
      }
    }
    return total;
  }
};

/// grid (tokens, streams): one block owns one residual stream, so the
/// grouped norm of the next mixer reduces over exactly its own elements.
/// `XnT` is float for the reference route and __half for the F16 mixer
/// input route; a non-null `xn_q8` also receives the norm quantized into
/// the tiled Q8 layout (hidden % 32 == 0) for the W8A8 down projection.
template<typename XnT>
__global__ void HcCombineKernel(float* res, const float* block_out,
                                const float* inject, std::uint32_t inject_parts,
                                const float* gamma, XnT* xn, void* xn_q8,
                                std::uint32_t hidden, std::uint32_t streams,
                                float eps, void* xn_q8_1) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const float* parts =
      inject + (static_cast<std::size_t>(t) * streams + s) * inject_parts;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float* dst = res + base;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const float* g = gamma + static_cast<std::size_t>(s) * hidden;
  // A row of up to kHeld elements per thread stays in registers between the
  // two passes, every read issued up front (a strided loop of loads behind
  // stores to `res` would wait out each one): the inject partials first, as
  // the update needs their sum before any row element, then the row at
  // clamped indices (a load under `i < hidden` is a branch of its own, and
  // the compiler waits for it there). Lanes past `hidden` never use theirs.
  // Same arithmetic, same order.
  constexpr std::uint32_t kHeld = 10;
  if (hidden != 0 && hidden <= kHeld * blockDim.x) {
    const InjectParts inject_sum(parts, inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = src[k];
      gv[c] = gamma != nullptr ? g[k] : 0.0f;
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    if (gamma == nullptr) {
      return;
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        xn[base + i] = static_cast<XnT>(v);
        if (xn_q8_1 != nullptr) {
          QuantizeQ8_1Lane(v, xn_q8_1, base + i);
        }
        if (xn_q8 != nullptr) {
          QuantizeQ8TiledLane(v, xn_q8, t, s, i, hidden, streams);
        }
      }
    }
    return;
  }
  const float w = 2.0f * SigmoidF(InjectParts(parts, inject_parts).Sum() /
                                  static_cast<float>(streams));
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] + src[i] * w;
    dst[i] = v;
    ss += v * v;
  }
  if (gamma == nullptr) {
    return;
  }
  ss = BlockSum(ss, shared);
  const float scale = rsqrtf(ss / static_cast<float>(hidden) + eps);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = dst[i] * scale * g[i];
    xn[base + i] = static_cast<XnT>(v);
    if (xn_q8_1 != nullptr) {
      // The small-batch mixer down projection's input, as mmq would
      // quantize xn (float rows only; hidden % 32 == 0).
      QuantizeQ8_1Lane(v, xn_q8_1, base + i);
    }
    if (xn_q8 != nullptr) {
      QuantizeQ8TiledLane(v, xn_q8, t, s, i, hidden, streams);
    }
  }
}

/// Residual rows are float4 groups in F32, or the same four elements stored as
/// F16 on large wide-prefill chunks (halving the combine's residual traffic).
/// Stores saturate at the F16 range instead of overflowing to infinity.
__device__ __forceinline__ float4 LoadResRow(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 LoadResRow(const __half* p) {
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(p));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(p + 2));
  return float4{a.x, a.y, b.x, b.y};
}
__device__ __forceinline__ float SaturateHalf(float x) {
  return x != x ? x : fminf(fmaxf(x, -65504.0F), 65504.0F);
}
__device__ __forceinline__ void StoreResRow(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ void StoreResRow(__half* p, float4 v) {
  *reinterpret_cast<__half2*>(p) =
      __floats2half2_rn(SaturateHalf(v.x), SaturateHalf(v.y));
  *reinterpret_cast<__half2*>(p + 2) =
      __floats2half2_rn(SaturateHalf(v.z), SaturateHalf(v.w));
}

/// Writes inject partial `part` of token t (HcMixEpilogueF16Kernel<false>'s
/// grid (part, t)): `xh` holds this thread's four F16-rounded norm streams
/// at element (part * kThreads + threadIdx.x) * 4, zero past the row.
/// Reuses `shared` behind a barrier.
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + threadIdx.x) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[s] = live ? *reinterpret_cast<const float4*>(
                         inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                         (static_cast<std::size_t>(s) * hidden) + i)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    // The separate kernel's sum from zero: one product, then FMAs in stream
    // and component order.
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();  // earlier readers of `shared`
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[threadIdx.x][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * parts +
           part] = total;
  }
}

/// HcCombineKernel over one token's whole hyper-connection row (all streams,
/// float4 lanes): a block owns streams * hidden elements in up to
/// kMaxChunks float4 per thread, keeps the updated residual in registers
/// between the two passes, reduces the four stream norms in one block
/// reduction, and quantizes each 32-wide block over its eight lanes with a
/// four-code store. Rows of four streams up to 2,560 wide.
template<typename XnT, typename ResT = float>
__global__ void HcCombineVec4Kernel(ResT* res, const float* block_out,
                                    const float* inject,
                                    std::uint32_t inject_parts,
                                    const float* gamma, XnT* xn, void* xn_q8,
                                    std::uint32_t hidden, float eps,
                                    const float* inject_w = nullptr,
                                    float* inject_out = nullptr) {
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 10;  // 4 x 2560 / 4 / kThreads
  constexpr bool kStage = std::is_same_v<XnT, __half>;
  __shared__ float shared[kStreams][kThreads / 32];
  // The F16 norm of the row, for the fused inject logits of the next mixer.
  __shared__ __half s_norm[kStage ? kMaxChunks * kThreads * 4 : 1];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      const float4 r = LoadResRow(dst + e);
      const float4 b = *reinterpret_cast<const float4*>(src + i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      StoreResRow(dst + e, v[c]);
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
      if constexpr (std::is_same_v<XnT, float>) {
        *reinterpret_cast<float4*>(out) = n;
      } else {
        const __half2 h01 = __floats2half2_rn(n.x, n.y);
        const __half2 h23 = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = h01;
        *reinterpret_cast<__half2*>(out + 2) = h23;
        if (inject_w != nullptr) {
          *reinterpret_cast<__half2*>(&s_norm[e]) = h01;
          *reinterpret_cast<__half2*>(&s_norm[e + 2]) = h23;
        }
      }
    }
    if (xn_q8 == nullptr) {
      continue;
    }
    // Eight lanes hold one 32-wide block: absmax over them, then each lane
    // stores its four codes as one word.
    float max_abs =
        fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
    for (int off = 4; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    if (e < hc_dim) {
      const float d = max_abs / 127.0F;
      const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
      const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.x * id))));
      const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.y * id))));
      const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.z * id))));
      const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
          static_cast<std::int8_t>(roundf(n.w * id))));
      const std::size_t kb = e / 32;
      const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
      std::int8_t* tile =
          Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
      const std::size_t tl = t % kQ8ActTileTokens;
      *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                        (pos & 15u)) =
          q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
      if (pos == 0) {
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  (tl * sizeof(float))) = d;
      }
    }
  }
  if constexpr (kStage) {
    if (inject_w == nullptr) {
      return;
    }
    // The next mixer's inject logits from the staged F16 norm: each lane,
    // product, wave sum and wave-order total is HcMixEpilogueF16Kernel's.
    // inject_out may alias the injection read above: this block read its
    // token's row before any write.
    __syncthreads();
    __shared__ float partial_inject[kStreams][kThreads / 32];
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    for (std::uint32_t part = 0; part < inject_parts; ++part) {
      const std::uint32_t i = (part * kThreads + threadIdx.x) * 4;
      const bool live = i < hidden;
      float4 v4[kStreams];
#pragma unroll
      for (std::uint32_t s2 = 0; s2 < kStreams; ++s2) {
        v4[s2] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (live) {
          const std::size_t idx2 = static_cast<std::size_t>(s2) * hidden + i;
          const float2 f01 =
              __half22float2(*reinterpret_cast<const __half2*>(&s_norm[idx2]));
          const float2 f23 = __half22float2(
              *reinterpret_cast<const __half2*>(&s_norm[idx2 + 2]));
          v4[s2] = float4{f01.x, f01.y, f23.x, f23.y};
        }
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kStreams; ++o) {
        float dot = 0.0F;
#pragma unroll
        for (std::uint32_t s2 = 0; s2 < kStreams; ++s2) {
          const float4 wq =
              live ? *reinterpret_cast<const float4*>(
                         inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                         (static_cast<std::size_t>(s2) * hidden) + i)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
          dot += wq.x * v4[s2].x;
          dot += wq.y * v4[s2].y;
          dot += wq.z * v4[s2].z;
          dot += wq.w * v4[s2].w;
        }
        dot = WaveSum(dot);
        if (lane == 0) {
          partial_inject[o][wave] = dot;
        }
      }
      __syncthreads();
      if (threadIdx.x < kStreams) {
        float total = 0.0F;
        for (std::uint32_t w2 = 0; w2 < kThreads / 32; ++w2) {
          total += partial_inject[threadIdx.x][w2];
        }
        inject_out[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) *
                       inject_parts +
                   part] = total;
      }
      __syncthreads();
    }
  }
}

/// HcCombineVec4Kernel<__half> with the MoE epilogue fused in: the block
/// output row is formed in registers from the routed experts' F16 rows,
/// their weights and the gated shared expert (MoeEpilogueVec4Kernel), so the
/// block output never round-trips memory. Threads own hidden lanes (up to
/// three float4 each) across the four streams.
template<typename ResT, bool kNormalize, std::uint32_t kMaxChunks,
         bool kPrefetch = false>
__global__ void HcCombineMoeF16Kernel(
    ResT* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* inject_w = nullptr, float* inject_out = nullptr) {
  constexpr std::uint32_t kStreams = 4;
  __shared__ float shared[kStreams][kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    // The partials in order from zero, pinned like InjectParts::Sum: every
    // instantiation (deferring, inject-writing, MoE-fused) must give a token
    // the same stream weights whichever pass route computes it.
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const __half* rows = expert_out + static_cast<std::size_t>(t) * used * hidden;
  float4 v[kStreams][kMaxChunks];
  float4 rr[kStreams][kMaxChunks];
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      rr[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        rr[s][c] = LoadResRow(dst + (static_cast<std::size_t>(s) * hidden) + i);
      }
    }
  }
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
  constexpr std::uint32_t kPrefetchUsed = 8;
  float4 ev[kPrefetch ? kMaxChunks : 1][kPrefetch ? kPrefetchUsed : 1];
  if constexpr (kPrefetch) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
#pragma unroll
      for (std::uint32_t k = 0; k < kPrefetchUsed; ++k) {
        ev[c][k] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          ev[c][k] = Load4(rows + static_cast<std::size_t>(k) * hidden + i);
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < hidden) {
      if constexpr (kPrefetch) {
#pragma unroll
        for (std::uint32_t k = 0; k < kPrefetchUsed; ++k) {
          const float wk = weights[t * used + k];
          const float4 e = ev[c][k];
          b.x += wk * e.x;
          b.y += wk * e.y;
          b.z += wk * e.z;
          b.w += wk * e.w;
        }
      } else {
#pragma unroll 8
        for (std::uint32_t k = 0; k < used; ++k) {
          const float wk = weights[t * used + k];
          const float4 e =
              Load4(rows + static_cast<std::size_t>(k) * hidden + i);
          b.x += wk * e.x;
          b.y += wk * e.y;
          b.z += wk * e.z;
          b.w += wk * e.w;
        }
      }
      const float4 sh = *reinterpret_cast<const float4*>(
          shared_out + static_cast<std::size_t>(t) * hidden + i);
      b.x += g * sh.x;
      b.y += g * sh.y;
      b.z += g * sh.z;
      b.w += g * sh.w;
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        const float4 r = rr[s][c];
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        StoreResRow(dst + e, v[s][c]);
        {
          // One square-accumulation order for every instantiation. The
          // deferred path must stay bit-identical to the separate-store
          // path, and fast-math reorders a plain `ss += x*x + ...`
          // differently per template instantiation (gfx1151 stream 3), so
          // the two would start from sums differing in the last F32 bits
          // and disagree in the Q8 block scales. The pinned order is the
          // compiled order of the separate-store build this defers.
          const float4 n = v[s][c];
          if (s == 3) {
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
          } else {
            if (s == 0 && c == 0) {
              ss[s] = __fmul_rn(n.y, n.y);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
            }
            ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
            ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
          }
        }
      }
    }
  }
  if constexpr (!kNormalize)
    return;
  float4 wpre[kStreams][kStreams][kPrefetch ? kMaxChunks : 1];
  if constexpr (kPrefetch) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
#pragma unroll
      for (std::uint32_t o = 0; o < kStreams; ++o) {
#pragma unroll
        for (std::uint32_t s = 0; s < kStreams; ++s) {
          wpre[o][s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
          if (inject_w != nullptr && i < hidden) {
            wpre[o][s][c] = *reinterpret_cast<const float4*>(
                inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                (static_cast<std::size_t>(s) * hidden) + i);
          }
        }
      }
    }
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  // The F16 norm as the next mixer reads it, for the fused inject logits.
  float4 hn[kStreams][kMaxChunks];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      hn[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < hidden) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
        const __half2 h01 = __floats2half2_rn(n.x, n.y);
        const __half2 h23 = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = h01;
        *reinterpret_cast<__half2*>(out + 2) = h23;
        const float2 f01 = __half22float2(h01);
        const float2 f23 = __half22float2(h23);
        hn[s][c] = float4{f01.x, f01.y, f23.x, f23.y};
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < hidden) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
  }
  if (inject_w == nullptr) {
    return;
  }
  // The next mixer's inject logits from the F16 norm held in registers: the
  // thread's lanes, products, wave sums and wave-order total are exactly
  // HcMixEpilogueF16Kernel's, one part per chunk. inject_out may alias the
  // injection read above: this block read its token's row before any write.
  __shared__ float partial_inject[kStreams][kThreads / 32];
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    if (c >= inject_parts) {
      break;
    }
    const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
    const bool live = i < hidden;
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o) {
      float dot = 0.0F;
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        float4 wq;
        if constexpr (kPrefetch) {
          wq = wpre[o][s][c];
        } else {
          wq = live ? *reinterpret_cast<const float4*>(
                          inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                          (static_cast<std::size_t>(s) * hidden) + i)
                    : float4{0.0F, 0.0F, 0.0F, 0.0F};
        }
        dot += wq.x * hn[s][c].x;
        dot += wq.y * hn[s][c].y;
        dot += wq.z * hn[s][c].z;
        dot += wq.w * hn[s][c].w;
      }
      dot = WaveSum(dot);
      if (lane == 0) {
        partial_inject[o][wave] = dot;
      }
    }
    __syncthreads();
    if (threadIdx.x < kStreams) {
      float total = 0.0F;
      for (std::uint32_t w2 = 0; w2 < kThreads / 32; ++w2) {
        total += partial_inject[threadIdx.x][w2];
      }
      inject_out[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) *
                     inject_parts +
                 c] = total;
    }
    __syncthreads();
  }
}

__global__ void SiluScaleKernel(float* x, float scale, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] = SiluF(x[i] * scale);
  }
}

/// SiluScaleKernel over rows of `k` that also quantizes its output for the
/// next projection into Q8_1 rows of `k_padded` (k % 32 == 0, so 32-lane
/// groups are whole and stay within a row).
__global__ void SiluScaleQ8Kernel(float* x, float scale, std::size_t count,
                                  std::uint32_t k, std::uint32_t k_padded,
                                  void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = SiluF(x[i] * scale);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, (i / k) * k_padded + i % k);
}

/// out = silu(gate) * up as F16, four elements per thread.
__global__ void SwigluHalfKernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 __half* __restrict__ out, std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 4;
  if (i + 4 > count) {
    for (std::size_t j = i; j < count; ++j) {
      out[j] = __float2half(SiluF(gate[j]) * up[j]);
    }
    return;
  }
  const float4 g = *reinterpret_cast<const float4*>(gate + i);
  const float4 u = *reinterpret_cast<const float4*>(up + i);
  const __half2 lo = __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
  const __half2 hi = __floats2half2_rn(SiluF(g.z) * u.z, SiluF(g.w) * u.w);
  *reinterpret_cast<__half2*>(out + i) = lo;
  *reinterpret_cast<__half2*>(out + i + 2) = hi;
}

/// silu(gate) * up over rows of `k` elements, written only as the W8A8
/// tiled Q8 layout: four elements per lane, eight lanes per K block.
__global__ void SwigluQ8Kernel(const float* gate, const float* up, void* out_q8,
                               std::size_t n_rows, std::size_t k) {
  const std::size_t chunk =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t chunks_per_row = k / 4;
  const std::size_t row = chunk / chunks_per_row;
  const std::size_t i = (chunk % chunks_per_row) * 4;
  // Rows past the batch still join the wave reduction below.
  const bool live = row < n_rows;
  float4 v{0.0F, 0.0F, 0.0F, 0.0F};
  if (live) {
    const std::size_t idx = (row * k) + i;
    const float4 g = *reinterpret_cast<const float4*>(gate + idx);
    const float4 u = *reinterpret_cast<const float4*>(up + idx);
    v = float4{SiluF(g.x) * u.x, SiluF(g.y) * u.y, SiluF(g.z) * u.z,
               SiluF(g.w) * u.w};
  }
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  if (!live) {
    return;
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tl = row % kQ8ActTileTokens;
  const std::uint32_t pos = static_cast<std::uint32_t>(i % 32);
  std::int8_t* tile = Q8ActTile(out_q8, k / 32, row / kQ8ActTileTokens, i / 32);
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (pos == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    gate[i] = SiluF(gate[i]) * up[i];
  }
}

__global__ void SigmoidMulKernel(float* x, const float* g, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] *= SigmoidF(g[i]);
  }
}

/// SigmoidMulKernel that also writes x's unpadded Q8_1 rows (count % 32 == 0).
__global__ void SigmoidMulQ8Kernel(float* x, const float* g, std::size_t count,
                                   void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = x[i] * SigmoidF(g[i]);
  x[i] = v;
  QuantizeQ8_1Lane(v, x_q8, i);
}

template<typename T>
__global__ void NarrowKernel(const float* x, T* out, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    out[i] = T(x[i]);
  }
}

/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;
template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false>
__device__ __forceinline__ void SmallGemmBody(std::uint32_t bx,
                                              std::uint32_t by, const void* w,
                                              const float* x, float* out,
                                              std::uint32_t m,
                                              std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{by} * tokens * k;
    out += std::size_t{by} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      bx * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  const auto* wrow =
      static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * row;
  // A lane's steps are loaded kSteps at a time so their reads overlap (one
  // step at a time leaves a decode-sized projection latency-bound); the
  // steps still accumulate one after another, in order.
  constexpr unsigned kSteps = kWhole || tokens <= 2 ? 4 : 2;
  const std::uint32_t stride = warpSize * 4;
  float acc[tokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    float wv[kSteps][4];
    float xv[kSteps][tokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kWhole) {
        // Rows of whole passes (k a multiple of stride * kSteps): every step
        // is in range, so the four elements arrive as one load: 16 bytes for
        // F32, 8 bytes for F16/BF16 (widened exactly, as RowElement does).
        if constexpr (type == WeightType::kF32) {
          const float4 w4 = reinterpret_cast<const float4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          wv[st][0] = w4.x;
          wv[st][1] = w4.y;
          wv[st][2] = w4.z;
          wv[st][3] = w4.w;
        } else {
          static_assert(type == WeightType::kF16 || type == WeightType::kBF16);
          const ushort4 h4 = reinterpret_cast<const ushort4*>(
              static_cast<const void*>(wrow))[i0 / 4];
          if constexpr (type == WeightType::kBF16) {
            wv[st][0] = Bf16ToF32(h4.x);
            wv[st][1] = Bf16ToF32(h4.y);
            wv[st][2] = Bf16ToF32(h4.z);
            wv[st][3] = Bf16ToF32(h4.w);
          } else {
            wv[st][0] = __half2float(__ushort_as_half(h4.x));
            wv[st][1] = __half2float(__ushort_as_half(h4.y));
            wv[st][2] = __half2float(__ushort_as_half(h4.z));
            wv[st][3] = __half2float(__ushort_as_half(h4.w));
          }
        }
#pragma unroll
        for (unsigned j = 0; j < tokens; ++j) {
          const float4 x4 = reinterpret_cast<const float4*>(
              x + static_cast<std::size_t>(j) * k)[i0 / 4];
          xv[st][j][0] = x4.x;
          xv[st][j][1] = x4.y;
          xv[st][j][2] = x4.z;
          xv[st][j][3] = x4.w;
        }
        continue;
      }
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        wv[st][r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float* xr = x + static_cast<std::size_t>(j) * k + i0;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          xv[st][j][r] = i0 + r < k ? xr[r] : 0.0f;
        }
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if (!kWhole && i0 >= k) {
        break;
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        if constexpr (kWhole) {
          // The bounds-checked path compiles acc + dot to one FMA chain
          // from acc in element order; spelled out so it cannot reassociate.
          float a = acc[j];
#pragma unroll
          for (unsigned r = 0; r < 4; ++r) {
            a = __builtin_fmaf(wv[st][r], xv[st][j][r], a);
          }
          acc[j] = Materialize(a);
          continue;
        }
        float dot = 0.0f;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          dot += wv[st][r] * xv[st][j][r];
        }
        acc[j] = Materialize(acc[j] + dot);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  SmallGemmBody<type, tokens, grouped, kWhole>(blockIdx.x, blockIdx.y, w, x,
                                               out, m, k);
}

__global__ void PleGateKernel(const float* key_n, const float* query_n,
                              const float* value, float* gated,
                              std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float dot = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dot += key_n[base + i] * query_n[base + i];
  }
  dot = BlockSum(dot, shared);
  const float sc = dot * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sign = sc < 0.0f ? -1.0f : (sc > 0.0f ? 1.0f : 0.0f);
  const float gate = SigmoidF(sign * mag);
  const float* v = value + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    gated[base + i] = v[i] * gate;
  }
}

__global__ void PleConvKernel(const float* in, const float* w,
                              const float* history, float* out,
                              std::uint32_t n_tokens, std::uint32_t channels,
                              std::uint32_t kernel, std::uint32_t dilation,
                              std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t) -
        static_cast<std::int32_t>((kernel - 1 - k) * dilation);
    const float v =
        src_t >= 0
            ? in[static_cast<std::size_t>(src_t) * channels + c]
            : history[static_cast<std::size_t>(hist + src_t) * channels + c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// New history row j is row (n_tokens + j) of [history ; in].
__global__ void HistoryShiftKernel(const float* in, std::uint32_t in_stride,
                                   const float* history, float* scratch,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels, std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(hist) * channels) {
    return;
  }
  const std::uint32_t j = idx / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = n_tokens + j;
  scratch[idx] = src < hist
                     ? history[static_cast<std::size_t>(src) * channels + c]
                     : in[static_cast<std::size_t>(src - hist) * in_stride + c];
}

__global__ void PleInjectKernel(float* res, const float* gated,
                                const float* conv, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    res[i] += gated[i] + conv[i];
  }
}

/// L2-normalizes the convolved q and k of one (token, key head) into the
/// packed [t][kh][d] buffers the recurrence streams from, so the serial loop
/// carries no block-wide reductions. One wave per (token, head) row.
constexpr unsigned kGdnDim = 128;
template<bool kBatch>
__device__ __forceinline__ void GdnPrepBody(
    std::uint32_t bx, const float* conv_out, float* qn, float* kn,
    std::uint32_t n_rows, std::uint32_t k_heads, std::uint32_t channels,
    float eps, const GdnBatchItem* batch, std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    n_rows = item.n_tokens * k_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      bx * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  const std::uint32_t t = row / k_heads;
  const std::uint32_t kh = row % k_heads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
  const std::uint32_t per_lane = d / warpSize;
  float qv[d / 32];
  float kv[d / 32];
  float qs = 0.0f;
  float ks = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    qv[r] = conv[kh * d + i];
    kv[r] = conv[k_heads * d + kh * d + i];
    qs += qv[r] * qv[r];
    ks += kv[r] * kv[r];
  }
  qs = rsqrtf(WaveSum(qs) + eps);
  ks = rsqrtf(WaveSum(ks) + eps);
  float* q_out = qn + static_cast<std::size_t>(row) * d;
  float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    q_out[i] = qv[r] * qs;
    k_out[i] = kv[r] * ks;
  }
}

template<bool kBatch>
__global__ void GdnPrepKernel(const float* conv_out, float* qn, float* kn,
                              std::uint32_t n_rows, std::uint32_t k_heads,
                              std::uint32_t channels, float eps,
                              const GdnBatchItem* batch, std::uint32_t active) {
  GdnPrepBody<kBatch>(blockIdx.x, conv_out, qn, kn, n_rows, k_heads, channels,
                      eps, batch, active);
}

__device__ inline float4 LoadHalf4(const __half* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template<bool kHalf = false>
__global__ void GdnPrepKqKernel(const void* conv_raw, float* scales,
                                std::uint32_t n_tokens, std::uint32_t k_heads,
                                std::uint32_t channels, float eps) {
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t kh = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (t >= n_tokens || kh >= k_heads) {
    return;
  }
  float4 q4;
  float4 k4;
  if constexpr (kHalf) {
    const auto* row = static_cast<const __half*>(conv_raw) +
                      static_cast<std::size_t>(t) * channels;
    q4 = LoadHalf4(row + kh * d + lane * 4);
    k4 = LoadHalf4(row + (k_heads + kh) * d + lane * 4);
  } else {
    const float* row = static_cast<const float*>(conv_raw) +
                       static_cast<std::size_t>(t) * channels;
    q4 = reinterpret_cast<const float4*>(row + kh * d)[lane];
    k4 = reinterpret_cast<const float4*>(row + (k_heads + kh) * d)[lane];
  }
  float qs = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w;
  float ks = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
  float kq = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    qs += XorLane(qs, offset);
    ks += XorLane(ks, offset);
    kq += XorLane(kq, offset);
  }
  if (lane == 0) {
    float* dst = scales + (static_cast<std::size_t>(t) * k_heads + kh) * 3;
    dst[0] = rsqrtf(ks + eps);
    dst[1] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
    dst[2] = kq;
  }
}

__global__ void GdnPrepAbKernel(const float* alpha_beta, const float* a,
                                const float* dt, float* ab, std::size_t count,
                                std::uint32_t v_heads) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const std::uint32_t h = i % v_heads;
  const std::size_t t = i / v_heads;
  const float alpha = alpha_beta[t * 2 * v_heads + h];
  const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
  ab[i * 2] = __expf(a[h] * SoftplusF(alpha + dt[h]));
  ab[i * 2 + 1] = SigmoidF(beta);
}

template<int kMask>
__device__ __forceinline__ float GdnXorAddDpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

__device__ __forceinline__ void GdnRowReduce(float& u, float& p) {
  u = GdnXorAddDpp<1>(u);
  p = GdnXorAddDpp<1>(p);
  u = GdnXorAddDpp<2>(u);
  p = GdnXorAddDpp<2>(p);
}

// Two-row LDS reuse adapted from mikealanni/gufo f450218743bc (MIT).
/// Qwen row-split recurrence specialized to the model's 128x128 state. Four
/// lanes own the 32-key slices of a row, eight row groups share a wave and
/// each lane carries kRows state rows. The q/k slices of a token are read from
/// LDS once per lane and applied to all of its rows: with one row per lane
/// the kernel re-read the same 16 float4 for every row and saturated LDS
/// bandwidth. Every row keeps its original per-lane summation order and
/// DPP reduction. A block of kWaves waves covers 8 * kRows * kWaves rows of one
/// head. The block stages four tokens at a time through LDS and keeps three
/// such windows of loads in flight, one window ahead of the one being
/// committed (the conv output is far larger than the caches).
constexpr int kGdnWindow = 4;
constexpr int kGdnWindowsAhead = 3;
constexpr int kGdnRows = 2;  // state rows per lane
constexpr int kGdnWaves =
    2;  // waves per block (tuned on this fork; upstream uses 4)
constexpr int kGdnRowSplitRowsPerBlock = 8 * kGdnRows * kGdnWaves;

template<int kRows, int kWaves, bool kHalf = false>
__launch_bounds__(kWaves * 32) __global__
    void GdnRowSplitKernelT(const void* conv_raw, const float* scales,
                            const float* ab, float* state, float* raw,
                            std::uint32_t n_tokens, std::uint32_t k_heads,
                            std::uint32_t v_heads, GdnCheckpoint checkpoint) {
  constexpr int d = kGdnDim;
  constexpr int kThreadsPerBlock = kWaves * 32;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kRowsPerBlock = kRowsPerWave * kWaves;
  constexpr int kW = kGdnWindow;
  constexpr int kQkChunks = kW * (d / 4) * 2;  // q and k float4 per window
  constexpr int kQkPerThread = kQkChunks / kThreadsPerBlock;
  constexpr int kVChunks = kW * kRowsPerBlock;
  constexpr int kVPerThread = kVChunks / kThreadsPerBlock;
  static_assert(kQkChunks % kThreadsPerBlock == 0);
  static_assert(kVChunks % kThreadsPerBlock == 0);
  static_assert(kW * 5 <= kThreadsPerBlock, "scales and decays per window");
  const float* conv_out = static_cast<const float*>(conv_raw);
  const __half* conv_h = static_cast<const __half*>(conv_raw);
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;

  // Row rr of this lane within the block.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // Two window slots: q and k rows, the block's v rows, the three scales
  // and two decays per token.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float s_v[2][kW][kRowsPerBlock];
  __shared__ float s_misc[2][kW][5];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  // Window loads: chunk c of the q/k plane is (q or k, token, float4 index),
  // laid out so a token's 128 floats are 32 consecutive chunks.
  std::size_t qk_off[kQkPerThread];
  int qk_tok[kQkPerThread];
  int qk_which[kQkPerThread];
  int qk_slot[kQkPerThread];
#pragma unroll
  for (int j = 0; j < kQkPerThread; ++j) {
    const int c = tid + j * kThreadsPerBlock;
    qk_which[j] = c >> 7;
    qk_tok[j] = (c >> 5) & 3;
    const int qk_vec = c & 31;
    qk_off[j] = (qk_which[j] == 0 ? kh : k_heads + kh) * d + (qk_vec * 4);
    // A token's 32 float4 are stored [i][segment] so the four segments of
    // a row's lanes read adjacent 16-byte chunks.
    qk_slot[j] = ((qk_vec % kVec) * kLanesPerRow) + (qk_vec / kVec);
  }
  std::size_t v_off[kVPerThread];
  int v_tok[kVPerThread];
  int v_row[kVPerThread];
#pragma unroll
  for (int j = 0; j < kVPerThread; ++j) {
    const int e = tid + j * kThreadsPerBlock;
    v_tok[j] = e / kRowsPerBlock;
    v_row[j] = e % kRowsPerBlock;
    v_off[j] = 2 * k_heads * d + h * d + blockIdx.x * kRowsPerBlock + v_row[j];
  }
  const int m_tok = tid / 5;
  const int m_idx = tid % 5;
  const float* m_src =
      m_idx < 3 ? scales + kh * 3 + m_idx : ab + h * 2 + (m_idx - 3);
  const std::size_t m_stride = m_idx < 3 ? k_heads * 3 : v_heads * 2;

  // Three windows of loads in flight, as named registers (a ring array
  // lands in scratch).
  struct Window {
    float4 qk[kQkPerThread];
    float v[kVPerThread];
    float m;
  };
  Window r0;
  Window r1;
  Window r2;
  const auto load_window = [&](int w, Window& r) {
    const int last = static_cast<int>(n_tokens) - 1;
#pragma unroll
    for (int j = 0; j < kQkPerThread; ++j) {
      const int t_qk = min((w * kW) + qk_tok[j], last);
      const std::size_t at =
          qk_off[j] + static_cast<std::size_t>(t_qk) * channels;
      if constexpr (kHalf) {
        r.qk[j] = LoadHalf4(conv_h + at);
      } else {
        r.qk[j] = *reinterpret_cast<const float4*>(conv_out + at);
      }
    }
#pragma unroll
    for (int j = 0; j < kVPerThread; ++j) {
      const int t_v = min((w * kW) + v_tok[j], last);
      const std::size_t at =
          v_off[j] + static_cast<std::size_t>(t_v) * channels;
      if constexpr (kHalf) {
        r.v[j] = __half2float(conv_h[at]);
      } else {
        r.v[j] = conv_out[at];
      }
    }
    if (tid < 5 * kW) {
      const int t_m = min((w * kW) + m_tok, last);
      r.m = m_src[static_cast<std::size_t>(t_m) * m_stride];
    }
  };
  const auto commit_window = [&](const Window& r, int lds) {
#pragma unroll
    for (int j = 0; j < kQkPerThread; ++j) {
      s_qk[lds][qk_which[j]][qk_tok[j]][qk_slot[j]] = r.qk[j];
    }
#pragma unroll
    for (int j = 0; j < kVPerThread; ++j) {
      s_v[lds][v_tok[j]][v_row[j]] = r.v[j];
    }
    if (tid < 5 * kW) {
      s_misc[lds][m_tok][m_idx] = r.m;
    }
  };

  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;
  load_window(0, r0);
  if (n_windows > 1) {
    load_window(1, r1);
  }
  if (n_windows > 2) {
    load_window(2, r2);
  }
  commit_window(r0, 0);
  __syncthreads();
  float* out_base = raw + h * d;
  // `cur` held window w (committed already) and takes window w + 3;
  // `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    if (w + kGdnWindowsAhead < n_windows) {
      load_window(w + kGdnWindowsAhead, cur);
    }
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      const float decay = s_misc[lds][tl][3];
      float u[kRows];
      float p[kRows];
      float4 kc[kVec];
      // Each row's u and p are one sequential FMA chain over its 32 keys in
      // natural order, the first term a plain product: the order the
      // single-row kernel compiled to, written out so it cannot change.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta =
            __builtin_fmaf(-u[rr], inv_k, s_v[lds][tl][row_local(rr)]) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        const float update = delta * inv_k;
        if (segment == 0) {
          out_base[blockIdx.x * kRowsPerBlock + row_local(rr)] =
              __builtin_fmaf(kq, update, p[rr]) * q_scale;
        }
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
        if (checkpoint.state != nullptr &&
            w * kW + tl + 1 == checkpoint.tokens) {
          const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
          auto* target = reinterpret_cast<float4*>(
              checkpoint.state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            target[vec0 + i] = s[rr][i];
        }
      }
      out_base += v_heads * d;
    }
    // The other slot was last read one window ago (before the previous
    // barrier), so window w + 1 goes in without a second barrier.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1);
    }
    __syncthreads();
  };
  for (int w = 0; w < n_windows; w += kGdnWindowsAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r2);
    window(w + 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
}

/// grid (value heads, row groups): each block owns kGdnRowsPerBlock state
/// rows of one head, kGdnLanes threads per row, each lane a contiguous
/// slice of the key dimension. Rows of the delta rule are independent, so
/// splitting a head over blocks only re-reads its q/k. The token loop is
/// serial; every reduction stays inside a lane group, so the loop runs
/// barrier-free. The raw attention rows go out unnormalized;
/// GdnEpilogueKernel finishes them.
constexpr unsigned kGdnLanes = 4;
constexpr unsigned kGdnRowsPerBlock = 32;

// The original vector kernel rounds error*key and then beta*correction for
// the last element of each lane, fusing the state decay into that result.
// HIP's FP intrinsics alone still permit reassociation of this three-product
// expression under fast-math. Keep its actual instruction sequence explicit.
__device__ __forceinline__ float GdnLastUpdate(float state, float decay,
                                               float error, float key,
                                               float beta) {
  float value;
  asm volatile(
      "v_mul_f32 %0, %1, %2\n\t"
      "v_mul_f32 %0, %0, %3\n\t"
      "v_fma_f32 %0, %4, %5, %0"
      : "=&v"(value)
      : "v"(error), "v"(key), "v"(beta), "v"(state), "v"(decay));
  return value;
}

template<bool kBatch>
__device__ __forceinline__ void GdnBody(
    std::uint32_t bx, std::uint32_t by, const float* conv_out, const float* qn,
    const float* kn, const float* alpha_beta, const float* a, const float* dt,
    float* state, float* raw, RollbackRows snapshots, std::uint32_t n_tokens,
    std::uint32_t k_heads, std::uint32_t v_heads, const GdnBatchItem* batch,
    std::uint32_t active, GdnCheckpoint checkpoint) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    alpha_beta = item.alpha_beta;
    state = item.state;
    raw = item.raw;
    n_tokens = item.n_tokens;
  }
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = bx;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t j = by + threadIdx.x / kGdnLanes;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const float a_h = a[h];
  const float dt_h = dt[h];
  float* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    row[i] = S[i];
  }
  const float q_scale = rsqrtf(static_cast<float>(d));
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                              2 * k_heads * d + h * d + j];
    const float alpha = alpha_beta[t * 2 * v_heads + h];
    const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
    const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
    const float b = SigmoidF(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      u += XorLane(u, off);
    }
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      // Preserve the original kernel's contraction: round error*key, then
      // fuse beta*correction into the decayed state. Materializing error*beta
      // for rollback would change this order under fast-math.
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      acc += XorLane(acc, off);
    }
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
          acc * q_scale;
    }
    if constexpr (!kBatch) {
      if (checkpoint.state != nullptr && t + 1 == checkpoint.tokens) {
        float* target =
            checkpoint.state + static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          target[i] = row[i];
      }
    }
    if ((kBatch ? batch[blockIdx.z].state_snapshots.rows[0]
                : snapshots.rows[0]) != nullptr &&
        t + 1 < n_tokens) {
      float* snap = kBatch ? batch[blockIdx.z].state_snapshots.rows[t]
                           : snapshots.rows[t];
      if (t == 0) {
        snap += static_cast<std::size_t>(h) * d * d + j * d + i0;
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          snap[i] = row[i];
      } else {
        if (j == 0 && h < k_heads) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            snap[h * d + i0 + i] = kr[i];
        }
        if (lane == 0) {
          if (j == 0) {
            snap[k_heads * d + h] = decay;
            snap[k_heads * d + v_heads + h] = b;
          }
          snap[k_heads * d + 2 * v_heads + h * d + j] = error;
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    S[i] = row[i];
  }
}

template<bool kBatch>
__global__ void GdnKernel(const float* conv_out, const float* qn,
                          const float* kn, const float* alpha_beta,
                          const float* a, const float* dt, float* state,
                          float* raw, RollbackRows snapshots,
                          std::uint32_t n_tokens, std::uint32_t k_heads,
                          std::uint32_t v_heads, const GdnBatchItem* batch,
                          std::uint32_t active, GdnCheckpoint checkpoint) {
  GdnBody<kBatch>(blockIdx.x, blockIdx.y * kGdnRowsPerBlock, conv_out, qn, kn,
                  alpha_beta, a, dt, state, raw, snapshots, n_tokens, k_heads,
                  v_heads, batch, active, checkpoint);
}

__global__ void RestoreGdnStateKernel(float* state, RollbackRows snapshots,
                                      std::uint32_t keep, std::uint32_t k_heads,
                                      std::uint32_t v_heads) {
  constexpr std::uint32_t d = kGdnDim;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{v_heads} * d * d)
    return;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k = i % d;
  float value = snapshots.rows[0][i];
  for (std::uint32_t t = 1; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float key = update[(h % k_heads) * d + k];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
    const float correction = __fmul_rn(error, key);
    value = (k + 1) % (d / kGdnLanes) == 0
                ? GdnLastUpdate(value, decay, error, key, beta)
                : __fmaf_rn(beta, correction, __fmul_rn(value, decay));
  }
  state[i] = value;
}

/// RestoreGdnStateKernel's arithmetic for the four consecutive state
/// elements from `i` (a multiple of four); the loads and stores are 16 bytes.
__device__ __forceinline__ void RestoreGdnState4(
    float* state, const RollbackRows& snapshots, std::uint32_t keep,
    std::uint32_t k_heads, std::uint32_t v_heads, std::size_t i) {
  constexpr std::uint32_t d = kGdnDim;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k0 = i % d;
  const float4 base = *reinterpret_cast<const float4*>(snapshots.rows[0] + i);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 1; t < keep; ++t) {
    const auto* update = snapshots.rows[t];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const auto k = k0 + e;
      const float key = update[(h % k_heads) * d + k];
      const float correction = __fmul_rn(error, key);
      value[e] = (k + 1) % (d / kGdnLanes) == 0
                     ? GdnLastUpdate(value[e], decay, error, key, beta)
                     : __fmaf_rn(beta, correction, __fmul_rn(value[e], decay));
    }
  }
  *reinterpret_cast<float4*>(state + i) =
      make_float4(value[0], value[1], value[2], value[3]);
}

/// Every layer's RestoreGdnState and convolution history copy in one launch:
/// grid row y is layer y; its threads cover the state, then the history, four
/// floats each.
__global__ void RestoreGdnLayersKernel(GdnRestoreLayers layers,
                                       std::uint32_t keep,
                                       std::uint32_t k_heads,
                                       std::uint32_t v_heads,
                                       std::uint32_t conv_elems) {
  const std::size_t state4 = std::size_t{v_heads} * kGdnDim * kGdnDim / 4;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t l = blockIdx.y;
  if (i < state4) {
    RestoreGdnState4(layers.state[l], layers.rows[l], keep, k_heads, v_heads,
                     i * 4);
    return;
  }
  const std::size_t c = i - state4;
  if (c < conv_elems / 4) {
    reinterpret_cast<float4*>(layers.conv[l])[c] =
        reinterpret_cast<const float4*>(layers.conv_src[l])[c];
  }
}

/// Per-head RMSNorm of the raw attention rows and the sigmoid output gate,
/// one wave per (token, head) row.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * d) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows.
// The NPU kernel's C tiles (512 x 128, row-major, 2x2 super blocks of 8x8
// blocks): the layout of the block-float output streams NpuDecodeOutput reads.
constexpr int kNpuTileM = 128;
constexpr int kNpuTileK = 64;
constexpr int kNpuTileN = 128;
constexpr int kNpuTileRowsC = 4 * kNpuTileM;

__host__ __device__ constexpr std::uint32_t NpuPaddedRows(
    std::uint32_t tokens) {
  return (tokens + kNpuTileRowsC - 1) / kNpuTileRowsC * kNpuTileRowsC;
}

/// One value of a 1024-column C stream: token `tl` of its group, column `cc`.
__device__ inline float NpuStreamValue(const std::uint8_t* stream,
                                       std::uint32_t tl, std::uint32_t cc) {
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  constexpr std::uint32_t kTilesN = 1024 / kNpuTileN;
  const std::uint32_t tile_row = tl / kNpuTileRowsC;
  const std::uint32_t r = tl % kNpuTileRowsC;
  const std::uint32_t tile_col = cc / kNpuTileN;
  const std::uint32_t c = cc % kNpuTileN;
  const std::uint32_t rib = r & 7;
  const std::uint32_t br = (r >> 3) & 1;
  const std::uint32_t sr = r >> 4;
  const std::uint32_t bc = (c >> 3) & 1;
  const std::uint32_t sc = c >> 4;
  const std::uint32_t gi = rib | (bc << 3) | (br << 4) | (sc << 5) | (sr << 8);
  const std::uint8_t* p =
      stream +
      (std::size_t{tile_row * kTilesN + tile_col} * kGroupsPerTile + gi) * 9;
  return static_cast<float>(static_cast<std::int8_t>(p[1 + (c & 7)])) *
         (ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F);
}

__global__ void NpuDecodeStreamRowsKernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    float* __restrict__ out, std::uint32_t row0, std::uint32_t rows,
    std::uint32_t cols, std::size_t out_pitch, std::uint32_t col0) {
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows || col >= cols) {
    return;
  }
  const std::uint32_t gt = row0 + row;
  const std::uint32_t slice = col / 1024;
  const std::uint8_t* stream =
      streams[static_cast<std::size_t>(gt / stream_tokens) * stream_stride +
              slice];
  out[static_cast<std::size_t>(row) * out_pitch + col0 + col] =
      NpuStreamValue(stream, gt % stream_tokens, col % 1024);
}

template<bool kBatch, bool kRawHalf = false>
__device__ __forceinline__ void GdnEpilogueBody(
    std::uint32_t bx, const void* raw_in, const float* z,
    std::uint32_t z_stride, const float* norm_w, float* out, void* out_q8,
    __half* out_half, std::uint32_t n_rows, std::uint32_t v_heads, float eps,
    const GdnBatchItem* batch, std::uint32_t active, void* out_q8_1,
    std::uint32_t out_half_stride = 0,
    const std::uint8_t* const* z_streams = nullptr,
    std::uint32_t z_stream_stride = 0, std::uint32_t z_tokens = 0,
    std::uint32_t z_gpu_cols = 0) {
  const float* raw = static_cast<const float*>(raw_in);
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    raw = item.raw;
    z = item.z;
    out = item.out;
    n_rows = item.n_tokens * v_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::size_t row = bx * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  // z rows are [t][v_heads*d] with a caller-side row stride.
  const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
  // Columns from z_gpu_cols on are read from the NPU's C tile streams (one
  // per z_tokens tokens and 1024 columns) instead of F32 rows.
  const auto z_at = [&](std::uint32_t i) -> float {
    if (z_streams == nullptr) {
      return zrow[i];
    }
    const std::uint32_t col = (row % v_heads) * d + i;
    if (col < z_gpu_cols) {
      return zrow[i];
    }
    const std::size_t t = row / v_heads;
    const std::uint32_t ncol = col - z_gpu_cols;
    return NpuStreamValue(
        z_streams[(t / z_tokens) * z_stream_stride + ncol / 1024],
        static_cast<std::uint32_t>(t % z_tokens), ncol % 1024);
  };
  const std::uint32_t per_lane = d / warpSize;
  float v[d / 32];
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    if constexpr (kRawHalf) {
      v[r] = __half2float(
          static_cast<const __half*>(raw_in)[row * d + r * warpSize + lane]);
    } else {
      v[r] = raw[row * d + r * warpSize + lane];
    }
    ss += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = v[r] * scale * norm_w[i] * SigmoidF(z_at(i));
      if (out_half != nullptr) {
        const auto offset =
            out_half_stride != 0
                ? (row / v_heads) * out_half_stride + (row % v_heads) * d
                : row * d;
        out_half[offset + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    const float n = v[r] * scale * norm_w[i] * SigmoidF(z_at(i));
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

template<bool kBatch, bool kRawHalf = false>
__global__ void GdnEpilogueKernel(
    const void* raw_in, const float* z, std::uint32_t z_stride,
    const float* norm_w, float* out, void* out_q8, __half* out_half,
    std::uint32_t n_rows, std::uint32_t v_heads, float eps,
    const GdnBatchItem* batch, std::uint32_t active, void* out_q8_1,
    std::uint32_t out_half_stride = 0,
    const std::uint8_t* const* z_streams = nullptr,
    std::uint32_t z_stream_stride = 0, std::uint32_t z_tokens = 0,
    std::uint32_t z_gpu_cols = 0) {
  GdnEpilogueBody<kBatch, kRawHalf>(
      blockIdx.x, raw_in, z, z_stride, norm_w, out, out_q8, out_half, n_rows,
      v_heads, eps, batch, active, out_q8_1, out_half_stride, z_streams,
      z_stream_stride, z_tokens, z_gpu_cols);
}

/// Row j of the rolling state after token t is row (t + 1 + j) of the
/// concatenation [history ; rows], for any history depth `hist`.
__global__ void RollingSnapshotKernel(
    const float* rows, std::uint32_t row_stride, const float* history,
    RollbackRows snapshots, std::uint32_t n_tokens, std::uint32_t channels,
    std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t per_token = static_cast<std::size_t>(hist) * channels;
  if (idx >= per_token * n_tokens) {
    return;
  }
  const std::uint32_t t = idx / per_token;
  const std::uint32_t j = (idx % per_token) / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = t + 1 + j;
  snapshots.rows[t][idx % per_token] =
      src < hist ? history[static_cast<std::size_t>(src) * channels + c]
                 : rows[static_cast<std::size_t>(src - hist) * row_stride + c];
}

/// Causal conv over the chunk with the rolling state, SiLU applied.
__global__ void SsmConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* w, const float* conv_state,
                              float* out, std::uint32_t n_tokens,
                              std::uint32_t channels, std::uint32_t kernel) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t = static_cast<std::int32_t>(t) -
                               static_cast<std::int32_t>(kernel - 1 - k);
    const float v =
        src_t >= 0 ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
                   : conv_state[static_cast<std::size_t>(kernel - 1 + src_t) *
                                    channels +
                                c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// SsmConvKernel with one thread per (channel, kTokensPerThread tokens) for
/// the 4-tap kernel: the taps stay in one float4 and the window slides in
/// registers, so a token costs one load and one store instead of eight
/// loads. Lanes run along channels, so every access is a contiguous row.
constexpr std::uint32_t kSsmConvTaps = 4;
constexpr std::uint32_t kSsmConvTokensPerThread = 8;
/// The four-tap convolution of one channel, SiLU applied, in one pinned
/// F32 order. Every route uses it: a prefill pass of eight rows or fewer
/// (SsmConv4Kernel<true, ...>), a wider one (SsmConv4Kernel<false, ...>) and
/// the fused projection over its LDS tile, so a token's convolution does not
/// depend on the pass width.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

template<bool kSaveHistory, bool kBatch>
__device__ __forceinline__ void SsmConv4Body(
    std::uint32_t bx, std::uint32_t by, const float* qkv,
    std::uint32_t qkv_stride, const float* w, float* conv_state, float* out,
    std::uint32_t n_tokens, std::uint32_t channels, RollbackRows snapshots,
    const GdnBatchItem* batch, std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    qkv = item.qkv;
    conv_state = item.conv_state;
    out = item.conv_scratch;
    n_tokens = item.n_tokens;
  }
  const std::uint32_t c = bx * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t t0 = by * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);
  // window[i] holds token t0 - 3 + i.
  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    window[i] =
        src_t >= 0
            ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
            : conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                             channels +
                         c];
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
    out[static_cast<std::size_t>(t) * channels + c] =
        SsmConv4Value(taps, window[0], window[1], window[2], v);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
    if constexpr (kSaveHistory) {
      if ((kBatch ? batch[blockIdx.z].conv_snapshots.rows[0]
                  : snapshots.rows[0]) != nullptr &&
          t + 1 < n_tokens) {
        float* snapshot = kBatch ? batch[blockIdx.z].conv_snapshots.rows[t]
                                 : snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
  }
  if constexpr (kSaveHistory) {
    // Only one token tile may update history: each channel then has one
    // owner, which has already consumed all three original history values.
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
  }
}

template<bool kSaveHistory, bool kBatch>
__global__ void SsmConv4Kernel(const float* qkv, std::uint32_t qkv_stride,
                               const float* w, float* conv_state, float* out,
                               std::uint32_t n_tokens, std::uint32_t channels,
                               RollbackRows snapshots,
                               const GdnBatchItem* batch,
                               std::uint32_t active) {
  SsmConv4Body<kSaveHistory, kBatch>(blockIdx.x, blockIdx.y, qkv, qkv_stride, w,
                                     conv_state, out, n_tokens, channels,
                                     snapshots, batch, active);
}

__global__ void SsmConv4StreamsKernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    const float* __restrict__ w, float* __restrict__ conv_state,
    float* __restrict__ out, std::uint32_t n_tokens, std::uint32_t channels) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t slice = c / 1024;
  const std::uint32_t col = c % 1024;
  const std::uint32_t t0 = blockIdx.y * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);

  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    if (src_t >= 0) {
      const std::uint32_t gt = static_cast<std::uint32_t>(src_t);
      const std::uint8_t* stream =
          streams[static_cast<std::size_t>(gt / stream_tokens) * stream_stride +
                  slice];
      window[i] = NpuStreamValue(stream, gt % stream_tokens, col);
    } else {
      window[i] =
          conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                         channels +
                     c];
    }
  }

#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const std::uint8_t* stream =
        streams[static_cast<std::size_t>(t / stream_tokens) * stream_stride +
                slice];
    const float v = NpuStreamValue(stream, t % stream_tokens, col);
    const float acc = taps.x * window[0] + taps.y * window[1] +
                      taps.z * window[2] + taps.w * v;
    out[static_cast<std::size_t>(t) * channels + c] = SiluF(acc);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
  }
}

// One thread convolves eight adjacent channels (one C-stream group) over
// kRunsPerThread runs of 16 tokens. A run's eight tokens of a group are
// consecutive 9-byte groups, so they load as nine aligned 64-bit words.
constexpr std::uint32_t kStreamConvRuns = 2;
constexpr std::uint32_t kStreamConvTokens = 16 * kStreamConvRuns;

struct StreamRunWords {
  unsigned long long w[9];
};

__device__ inline StreamRunWords LoadStreamWords(const std::uint8_t* stream,
                                                 std::uint32_t tl,
                                                 std::uint32_t cc) {
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  constexpr std::uint32_t kTilesN = 1024 / kNpuTileN;
  const std::uint32_t tile_row = tl / kNpuTileRowsC;
  const std::uint32_t r = tl % kNpuTileRowsC;
  const std::uint32_t tile_col = cc / kNpuTileN;
  const std::uint32_t c = cc % kNpuTileN;
  const std::uint32_t br = (r >> 3) & 1;
  const std::uint32_t sr = r >> 4;
  const std::uint32_t bc = (c >> 3) & 1;
  const std::uint32_t sc = c >> 4;
  const std::uint32_t gi = (bc << 3) | (br << 4) | (sc << 5) | (sr << 8);
  const auto* p = reinterpret_cast<const unsigned long long*>(
      stream +
      (std::size_t{tile_row * kTilesN + tile_col} * kGroupsPerTile + gi) * 9);
  StreamRunWords words;
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    words.w[i] = p[i];
  }
  return words;
}

__device__ inline void DecodeStreamWords(const StreamRunWords& words,
                                         float (&v)[8][8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto byte_at = [&](int j) {
      return static_cast<std::uint32_t>((words.w[j >> 3] >> ((j & 7) * 8)) &
                                        0xFFU);
    };
    const float scale =
        ldexpf(1.0F, static_cast<int>(byte_at(9 * i)) - 127) / 64.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v[i][k] =
          static_cast<float>(static_cast<std::int8_t>(byte_at(9 * i + 1 + k))) *
          scale;
    }
  }
}

template<bool kHalfOut = false>
__global__ void SsmConv4StreamsV2Kernel(
    const std::uint8_t* const* __restrict__ streams,
    std::uint32_t stream_stride, std::uint32_t stream_tokens,
    const float* __restrict__ w, const float* __restrict__ conv_state,
    void* __restrict__ out_raw, std::uint32_t n_tokens,
    std::uint32_t channels) {
  float* const out = static_cast<float*>(out_raw);
  __half* const out_h = static_cast<__half*>(out_raw);
  const std::uint32_t cg = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t c0 = cg * 8;
  if (c0 >= channels) {
    return;
  }
  const std::uint32_t slice = c0 / 1024;
  const std::uint32_t col0 = c0 % 1024;
  const std::uint32_t t0 = blockIdx.y * kStreamConvTokens;
  constexpr std::uint32_t kRuns = 2 * kStreamConvRuns;
  // The tile's tokens never straddle two stream sets (stream_tokens is a
  // multiple of kStreamConvTokens), so one table lookup serves the thread.
  const std::uint8_t* const tile_stream =
      streams[static_cast<std::size_t>(t0 / stream_tokens) * stream_stride +
              slice];
  const std::uint32_t tl0 = t0 % stream_tokens;
  StreamRunWords cur = LoadStreamWords(tile_stream, tl0, col0);
  float4 taps[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    taps[k] = *reinterpret_cast<const float4*>(w + (c0 + k) * kSsmConvTaps);
  }
  float win[8][3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (src_t >= 0) {
        const std::uint32_t gt = static_cast<std::uint32_t>(src_t);
        win[k][i] = NpuStreamValue(
            streams[static_cast<std::size_t>(gt / stream_tokens) *
                        stream_stride +
                    slice],
            gt % stream_tokens, col0 + k);
      } else {
        win[k][i] =
            conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                           channels +
                       c0 + k];
      }
    }
  }
#pragma unroll 1
  for (std::uint32_t run = 0; run < kRuns; ++run) {
    const std::uint32_t tb = t0 + run * 8;
    if (tb >= n_tokens) {
      break;
    }
    StreamRunWords next = cur;
    if (run + 1 < kRuns && tb + 8 < n_tokens) {
      next = LoadStreamWords(tile_stream, tl0 + (run + 1) * 8, col0);
    }
    float v[8][8];
    DecodeStreamWords(cur, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float res[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float x = v[i][k];
        const float acc = taps[k].x * win[k][0] + taps[k].y * win[k][1] +
                          taps[k].z * win[k][2] + taps[k].w * x;
        res[k] = SiluF(acc);
        win[k][0] = win[k][1];
        win[k][1] = win[k][2];
        win[k][2] = x;
      }
      if constexpr (kHalfOut) {
        __half2 packed[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          packed[k] = __floats2half2_rn(res[2 * k], res[2 * k + 1]);
        }
        *reinterpret_cast<uint4*>(
            out_h + static_cast<std::size_t>(tb + i) * channels + c0) =
            *reinterpret_cast<const uint4*>(packed);
      } else {
        float4* dst = reinterpret_cast<float4*>(
            out + static_cast<std::size_t>(tb + i) * channels + c0);
        dst[0] = make_float4(res[0], res[1], res[2], res[3]);
        dst[1] = make_float4(res[4], res[5], res[6], res[7]);
      }
    }
    cur = next;
  }
}

__global__ void UnpackQGateKernel(const float* qg, std::uint32_t qg_stride,
                                  float* q, float* gate, float* k, float* v,
                                  std::uint32_t heads, std::uint32_t d,
                                  std::uint32_t kv_width) {
  const std::uint32_t t = blockIdx.x;
  const std::size_t width = static_cast<std::size_t>(heads) * d;
  const float* row = qg + static_cast<std::size_t>(t) * qg_stride;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const std::uint32_t h = i / d;
    const std::uint32_t j = i % d;
    q[t * width + i] = row[h * 2 * d + j];
    gate[t * width + i] = row[h * 2 * d + d + j];
  }
  // A stacked [q|gate ; k ; v] projection carries k and v after the heads.
  if (k != nullptr) {
    for (std::size_t i = threadIdx.x; i < kv_width; i += blockDim.x) {
      k[t * kv_width + i] = row[2 * width + i];
      v[t * kv_width + i] = row[2 * width + kv_width + i];
    }
  }
}

// Keep each head's original eight-wave reduction. Heads in a block share
// rotary angles; normalization statistics remain independent.
template<std::uint32_t kHeadsPerBlock, bool kStreams = false>
__global__ void PrepareAttentionKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const qwen::vision::DeviceRope* rope,
    std::uint32_t q_only_heads = 0,
    const std::uint8_t* const* streams = nullptr,
    std::uint32_t stream_stride = 0, std::uint32_t stream_tokens = 0,
    std::uint32_t first_token = 0, std::uint32_t head_block0 = 0,
    const float* yarn = nullptr, float mscale = 1.0f) {
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  const std::uint32_t t = blockIdx.x + first_token,
                      first = (blockIdx.y + head_block0) * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  // q_only_heads: only the first heads' query and gate rows (the rest of the
  // projection was prepared by the projection kernel itself).
  const std::uint32_t total =
      q_only_heads != 0 ? q_only_heads : heads + kv_heads;
  const std::uint32_t live = min(kHeadsPerBlock, total - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const float* row = packed + std::size_t(t) * stride;
  // kStreams: the packed query/gate rows are still in the NPU's C streams
  // (1024 columns per stream, one stream set per stream_tokens tokens).
  const auto packed_at = [&](std::uint32_t col) -> float {
    if constexpr (kStreams) {
      return NpuStreamValue(
          streams[(t / stream_tokens) * stream_stride + col / 1024],
          t % stream_tokens, col % 1024);
    } else {
      return row[col];
    }
  };
  float values[kHeadsPerBlock];
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    values[j] =
        j < live && tid < d
            ? (kStreams
                   ? packed_at(head * 2 * d + tid)
                   : row[(query ? head * 2 * d : 2 * width + head * d) + tid])
            : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    // Otherwise fast-math can contract it with the first shuffle addition.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total += partial[j][w];
    const float scale = rsqrtf(total / static_cast<float>(d) + eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query)
        gate[std::size_t(t) * width + head * d + tid] =
            kStreams ? packed_at(head * 2 * d + d + tid)
                     : row[head * 2 * d + d + tid];
      else
        v_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(row[2 * width + kv_width + head * d + tid]);
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  float sine = 0.0f, cosine = 0.0f;
  if (tid < half) {
    const float freq = yarn ? yarn[tid]
                            : powf(theta, -2.0f * static_cast<float>(tid) /
                                              static_cast<float>(rotary));
    sincosf(qwen::vision::RopePosition(rope, *start_pos + t, tid) * freq, &sine,
            &cosine);
    if (mscale != 1.0f) {
      sine *= mscale;
      cosine *= mscale;
    }
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const float lo = __fmaf_rn(a, cosine, -__fmul_rn(b, sine)),
                  hi = __fmaf_rn(a, sine, __fmul_rn(b, cosine));
      if (query) {
        q[std::size_t(t) * width + head * d + tid] = lo;
        q[std::size_t(t) * width + head * d + tid + half] = hi;
      } else {
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(lo);
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid +
                half] = __float2half(hi);
      }
    }
    if (tid >= rotary && tid < d) {
      if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else
        k_cache[std::size_t(*start_pos + t) * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
}

__global__ void RopeKernel(float* x, std::uint32_t heads, std::uint32_t d,
                           std::uint32_t rotary_dim,
                           const std::uint32_t* start_pos, float theta,
                           const qwen::vision::DeviceRope* rope,
                           const float* yarn = nullptr, float mscale = 1.0f) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t half = rotary_dim / 2;
  for (std::uint32_t idx = threadIdx.x; idx < heads * half; idx += blockDim.x) {
    const std::uint32_t h = idx / half;
    const std::uint32_t i = idx % half;
    float* v = x + (static_cast<std::size_t>(t) * heads + h) * d;
    const float freq = yarn ? yarn[i]
                            : powf(theta, -2.0f * static_cast<float>(i) /
                                              static_cast<float>(rotary_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(qwen::vision::RopePosition(rope, *start_pos + t, i) * freq, &s, &c);
    if (mscale != 1.0f) {
      s *= mscale;
      c *= mscale;
    }
    const float a = v[i];
    const float b = v[i + half];
    v[i] = a * c - b * s;
    v[i + half] = a * s + b * c;
  }
}

__global__ void StoreKvKernel(const float* src, __half* cache,
                              std::uint32_t row_dim,
                              const std::uint32_t* start_pos) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    cache[static_cast<std::size_t>(*start_pos + t) * row_dim + i] =
        __float2half(src[static_cast<std::size_t>(t) * row_dim + i]);
  }
}

__global__ void StoreRowsKernel(const float* src, float* dst,
                                std::uint32_t row_dim,
                                const std::uint32_t* start_pos,
                                std::uint32_t capacity) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t row = (*start_pos + t) & (capacity - 1);
  for (std::uint32_t i = threadIdx.x; i < row_dim; i += blockDim.x) {
    dst[static_cast<std::size_t>(row) * row_dim + i] =
        src[static_cast<std::size_t>(t) * row_dim + i];
  }
}

/// grid: the most blocks a batch can complete. Block b pools raw keys
/// [b*ratio, (b+1)*ratio) once every one of them is stored, i.e. for
/// b in [*first_block, (*start_pos + n_tokens) / ratio).
__global__ void PoolBlocksKernel(
    const float* raw, const float* gamma, __half* blocks,
    const std::uint32_t* first_block, const std::uint32_t* start_pos,
    std::uint32_t n_tokens, std::uint32_t ratio, std::uint32_t dim,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t capacity,
    const qwen::vision::DeviceRope* rope, const float* yarn = nullptr,
    float mscale = 1.0f) {
  __shared__ float v[256];
  __shared__ float shared[32];
  const std::uint32_t b = *first_block + blockIdx.x;
  if (b >= (*start_pos + n_tokens) / ratio) {
    return;
  }
  const std::uint32_t i = threadIdx.x;
  float mean = 0.0f;
  if (i < dim) {
    for (std::uint32_t r = 0; r < ratio; ++r) {
      const std::uint32_t row = (b * ratio + r) & (capacity - 1);
      mean += raw[static_cast<std::size_t>(row) * dim + i];
    }
    mean /= static_cast<float>(ratio);
  }
  const float ss = BlockSum(i < dim ? mean * mean : 0.0f, shared);
  const float scale = rsqrtf(ss / static_cast<float>(dim) + eps);
  if (i < dim) {
    v[i] = mean * scale * gamma[i];
  }
  __syncthreads();
  const std::uint32_t half = rotary_dim / 2;
  float outv = i < dim ? v[i] : 0.0f;
  if (i < rotary_dim) {
    const std::uint32_t p = i < half ? i : i - half;
    const float freq = yarn ? yarn[p]
                            : powf(theta, -2.0f * static_cast<float>(p) /
                                              static_cast<float>(rotary_dim));
    float s = 0.0f;
    float c = 0.0f;
    sincosf(qwen::vision::RopePosition(rope, b * ratio, p) * freq, &s, &c);
    if (mscale != 1.0f) {
      s *= mscale;
      c *= mscale;
    }
    const float a = v[p];
    const float bb = v[p + half];
    outv = i < half ? a * c - bb * s : a * s + bb * c;
  }
  if (i < dim) {
    blocks[static_cast<std::size_t>(b) * dim + i] = __float2half_rn(outv);
  }
}

// F16 WMMA fragments (wave32): sixteen halves per lane, eight F32
// accumulators per lane.
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// BF16 fragments carry the same sixteen 16-bit lanes.
using v16bf = __attribute__((ext_vector_type(16))) __bf16;

__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}

// Keep indexer queries in F32: narrowing them before ranking can swap blocks
// at the selection boundary. A thread scores one key, reusing it across all
// four heads. Preserve the original wave32 F32 accumulation and reduction
// tree: even tiny changes can exchange blocks at the top-k boundary.
constexpr std::uint32_t kSelectHeads = 4;
constexpr std::uint32_t kSelectDim = 128;
// Query rows scored per key load by the wide-prefill selector.
constexpr std::uint32_t kSelectTile = 8;

// F16 fragments are used by attention and projection kernels below.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__global__ void SelectScoreKernel(const float* q, const __half* blocks,
                                  float* scores, std::uint32_t n_tokens,
                                  const std::uint32_t* start_pos,
                                  std::uint32_t first_token,
                                  std::uint32_t ratio, std::uint32_t budget,
                                  std::uint32_t max_blocks) {
#pragma clang fp reassociate(off)
  const auto t0 = blockIdx.x;
  const auto complete = (*start_pos + first_token + t0 + 1) / ratio;
  const auto b = blockIdx.y * blockDim.x + threadIdx.x;
  // The position comes from the device, the row size from the host: a block
  // past max_blocks has no score slot in this row.
  if (t0 >= n_tokens || complete <= budget || b >= complete || b >= max_blocks)
    return;
  // Load both stored halves together. Unpacking preserves their exact F32
  // values while avoiding a separate narrow memory load for each component.
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#pragma unroll
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    __builtin_amdgcn_sched_barrier(0);
    const auto* query = q + (std::size_t{t0} * kSelectHeads + h) * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
      // Bound query-load hoisting: keeping all 128 scalar values live spills
      // registers on gfx1151. Scheduling groups retain every FMA and sum.
      if ((lane + 1) % 16 == 0)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  scores[std::size_t{t0} * max_blocks + b] = total;
}

// Wide prefill scores many query rows against the same keys. A thread converts
// its key to F32 once and scores kTokens consecutive query rows with it, so the
// 128 F16 conversions and the key load are shared. Every product and sum keeps
// the order of SelectScoreKernel, so the scores are bit-identical.
template<std::uint32_t kTokens>
__global__ __launch_bounds__(kThreads) void SelectScoreTiledKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks) {
#pragma clang fp reassociate(off)
  const auto first = blockIdx.x * kTokens;
  const auto last = min(first + kTokens, n_tokens) - 1;
  const auto b = blockIdx.y * blockDim.x + threadIdx.x;
  const auto complete_last = (*start_pos + first_token + last + 1) / ratio;
  if (first >= n_tokens || complete_last <= budget || b >= complete_last)
    return;
  float key[kSelectDim];
  {
    const auto* packed = reinterpret_cast<const std::uint32_t*>(blocks) +
                         std::size_t{b} * kSelectDim / 2;
#pragma unroll
    for (unsigned i = 0; i < kSelectDim / 2; ++i) {
      const std::uint32_t pair = packed[i];
      key[i * 2] =
          __half2float(__ushort_as_half(static_cast<unsigned short>(pair)));
      key[i * 2 + 1] = __half2float(
          __ushort_as_half(static_cast<unsigned short>(pair >> 16)));
    }
  }
  for (std::uint32_t t0 = first; t0 <= last; ++t0) {
    const auto complete = (*start_pos + first_token + t0 + 1) / ratio;
    if (complete <= budget || b >= complete || b >= max_blocks)
      continue;
    float total = 0.0F;
#pragma unroll
    for (unsigned h = 0; h < kSelectHeads; ++h) {
      __builtin_amdgcn_sched_barrier(0);
      const auto* query = q + (std::size_t{t0} * kSelectHeads + h) * kSelectDim;
      float partial[32];
#pragma unroll
      for (unsigned lane = 0; lane < 32; ++lane) {
        float dot = 0.0F;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i)
          dot = fmaf(query[lane + i * 32], key[lane + i * 32], dot);
        partial[lane] = dot;
        if ((lane + 1) % 16 == 0)
          __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
        for (unsigned lane = 0; lane < delta; ++lane)
          partial[lane] += partial[lane + delta];
      }
      total += fmaxf(partial[0], 0.0F);
    }
    scores[std::size_t{t0} * max_blocks + b] = total;
  }
}

// Wide prefill scoring on the matrix cores. The F32 query is split into two
// F16 halves (hi + lo carries about 22 bits); the stored keys are exact F16, so
// every product is exact in F32 and only the accumulation order differs from
// SelectScoreKernel. Tokens of a tile share one key fragment per 16 blocks.
constexpr std::uint32_t kSelWmmaTokens = 16;
constexpr std::uint32_t kSelWmmaWaves = 8;
constexpr std::uint32_t kSelWmmaKeyTiles = 4;
constexpr std::uint32_t kSelWmmaBlocks = kSelWmmaWaves * kSelWmmaKeyTiles * 16;
constexpr std::uint32_t kSelQStride = kSelectDim + 8;

__global__ __launch_bounds__(kThreads) void SelectScoreWmmaKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks,
    std::uint32_t parts) {
  __shared__ __half qs[kSelectHeads][2][kSelWmmaTokens][kSelQStride];
  const std::uint32_t tile0 = blockIdx.x * kSelWmmaTokens;
  const std::uint32_t last = min(tile0 + kSelWmmaTokens, n_tokens) - 1;
  const std::uint32_t complete_last =
      (*start_pos + first_token + last + 1) / ratio;
  const std::uint32_t block0 = blockIdx.y * kSelWmmaBlocks;
  if (tile0 >= n_tokens || complete_last <= budget || block0 >= complete_last)
    return;
  for (std::uint32_t idx = threadIdx.x;
       idx < kSelWmmaTokens * kSelectHeads * kSelectDim; idx += kThreads) {
    const std::uint32_t t = idx / (kSelectHeads * kSelectDim);
    const std::uint32_t rem = idx % (kSelectHeads * kSelectDim);
    const std::uint32_t h = rem / kSelectDim;
    const std::uint32_t d = rem % kSelectDim;
    const float v =
        tile0 + t <= last
            ? q[(std::size_t{tile0 + t} * kSelectHeads) * kSelectDim + rem]
            : 0.0F;
    const __half hi = __float2half_rn(v);
    qs[h][0][t][d] = hi;
    qs[h][1][t][d] = __float2half_rn(v - __half2float(hi));
  }
  __syncthreads();
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4;
  for (std::uint32_t kt = 0; kt < kSelWmmaKeyTiles; ++kt) {
    const std::uint32_t b0 = block0 + (wave * kSelWmmaKeyTiles + kt) * 16;
    if (b0 >= complete_last)
      break;
    const std::uint32_t row = min(b0 + sub, complete_last - 1);
    v16h kf[kSelectDim / 16];
#pragma unroll
    for (unsigned s = 0; s < kSelectDim / 16; ++s)
      kf[s] = LoadFrag(blocks + std::size_t{row} * kSelectDim + s * 16);
    v8f total = {};
#pragma unroll
    for (unsigned h = 0; h < kSelectHeads; ++h) {
      v8f acc = {};
#pragma unroll
      for (unsigned part = 0; part < parts; ++part)
#pragma unroll
        for (unsigned s = 0; s < kSelectDim / 16; ++s)
          acc = Wmma(LoadFrag(&qs[h][part][sub][s * 16]), kf[s], acc);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        total[i] += fmaxf(acc[i], 0.0F);
    }
    const std::uint32_t b = b0 + sub;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const std::uint32_t t = tile0 + 2 * i + half_id;
      if (t > last)
        continue;
      const std::uint32_t complete = (*start_pos + first_token + t + 1) / ratio;
      if (b < complete && b < max_blocks)
        scores[std::size_t{t} * max_blocks + b] = total[i];
    }
  }
}

/// Locate a descending histogram rank cooperatively. Each thread owns
/// consecutive bins; state receives the bin, its remaining rank and count.
template<std::uint32_t kBinsPerThread>
__device__ void FindHistogramThreshold(const std::uint32_t* histogram,
                                       std::uint32_t wanted,
                                       std::uint32_t* wave_sums,
                                       std::uint32_t* state) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t first =
      kThreads * kBinsPerThread - 1 - threadIdx.x * kBinsPerThread;
  std::uint32_t count = 0;
#pragma unroll
  for (std::uint32_t j = 0; j < kBinsPerThread; ++j)
    count += histogram[first - j];
  std::uint32_t inclusive = count;
#pragma unroll
  for (std::uint32_t distance = 1; distance < 32; distance *= 2) {
    const std::uint32_t other = __shfl_up(inclusive, distance);
    if (lane >= distance)
      inclusive += other;
  }
  if (lane == 31)
    wave_sums[wave] = inclusive;
  __syncthreads();
  std::uint32_t before = inclusive - count;
  for (std::uint32_t w = 0; w < wave; ++w)
    before += wave_sums[w];
  if (before < wanted && before + count >= wanted) {
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j) {
      const std::uint32_t bin = first - j;
      const std::uint32_t bin_count = histogram[bin];
      if (before + bin_count >= wanted) {
        state[0] = bin;
        state[1] = wanted - before;
        state[2] = bin_count;
        break;
      }
      before += bin_count;
    }
  }
  __syncthreads();
}

/// Exact top-k over non-negative score bits. A sample chooses a histogram
/// window; a clipped threshold falls back to the full key range. At most
/// 4096 candidates are refined in LDS; larger bins use the original scores.
/// Every score participates, and the final mask keeps lowest-index ties.
/// One query row's score for one block, in the order of SelectScoreKernel:
/// the reference arithmetic the matrix-core scorer is reconciled against.
__device__ float ExactSelectScore(const float* q, const __half* blocks,
                                  std::uint32_t t0, std::uint32_t b) {
#pragma clang fp reassociate(off)
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#pragma unroll
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    const auto* query = q + (std::size_t{t0} * kSelectHeads + h) * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  return total;
}

// kThresholdOnly stops after finding the budget-th score and records it (and
// the row maximum) in `limits`. kReconcile first recomputes, in F32, every
// score within the matrix-core scorer's error of that threshold, so the final
// mask is the one the F32 scorer would have produced.
template<bool kThresholdOnly, bool kReconcile>
__global__ __launch_bounds__(kThreads) void SelectMarkKernel(
    std::uint32_t* mask, float* scores, const std::uint32_t* start_pos,
    std::uint32_t first_token, std::uint32_t ratio, std::uint32_t budget,
    std::uint32_t mask_words, std::uint32_t max_blocks, const float* q,
    const __half* keys, float* limits, float margin_rel, float margin_abs) {
  __shared__ std::uint32_t candidates[4096];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t candidate_count;
  __shared__ std::uint32_t wave_ties[kThreads / 32];
  __shared__ std::uint32_t state[3];  // threshold, remaining, bin count
  __shared__ std::uint32_t row_max_bits;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = *start_pos + first_token + t;
  // Only max_blocks scores exist per row (see SelectScoreKernel).
  const std::uint32_t complete = min((pos + 1) / ratio, max_blocks);
  std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  }
  if (complete <= budget) {
    return;
  }
  float* row_scores = scores + static_cast<std::size_t>(t) * max_blocks;
  const auto* sc = reinterpret_cast<const std::uint32_t*>(row_scores);
  if constexpr (kReconcile) {
    // The matrix-core scores differ from the F32 ones by a few parts in 1e6,
    // so only scores that close to the cut-off can change the selection.
    const float limit = limits[2 * t];
    const float margin = margin_rel * limit + margin_abs * limits[2 * t + 1];
    for (std::uint32_t b = threadIdx.x; b < complete; b += blockDim.x) {
      if (fabsf(row_scores[b] - limit) <= margin)
        row_scores[b] = ExactSelectScore(q, keys, t, b);
    }
    __syncthreads();
  }
  if constexpr (kThresholdOnly) {
    if (threadIdx.x == 0)
      row_max_bits = 0;
  }
  std::uint32_t local_max = 0;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  // Short rows already fit the original histogram cheaply.
  const bool windowed = complete >= 4096;
  std::uint32_t maximum = 0;
  if (windowed) {
    maximum = threadIdx.x < min(complete, kThreads) ? sc[threadIdx.x] : 0u;
#pragma unroll
    for (unsigned offset = 16; offset > 0; offset /= 2)
      maximum = max(maximum, XorLane(maximum, offset));
    if (lane == 0)
      wave_ties[wave] = maximum;
    __syncthreads();
    for (unsigned w = 0; w < kThreads / 32; ++w)
      maximum = max(maximum, wave_ties[w]);
  }
  // Finer bins reduce contention among scores with similar exponents.
  // The sample only places the window: clipped tails are still counted.
  unsigned prefix_bits = windowed ? 14 : 20;
  unsigned base =
      (maximum >> prefix_bits) > 2047 ? (maximum >> prefix_bits) - 2047 : 0;
  if (threadIdx.x == 0)
    candidate_count = 0;
  for (unsigned attempt = 0; attempt < 2; ++attempt) {
    for (unsigned i = threadIdx.x; i < 4096; i += blockDim.x)
      candidates[i] = 0;
    __syncthreads();
    const auto bin = [&](std::uint32_t value) {
      const auto key = value >> prefix_bits;
      return key > base ? min(key - base, 4095u) : 0u;
    };
    // Aligned production rows use four adjacent scores per lane.
    for (unsigned b = threadIdx.x * 4; b < complete; b += blockDim.x * 4) {
      if (b + 3 < complete && max_blocks % 4 == 0) {
        const uint4 v = *reinterpret_cast<const uint4*>(sc + b);
        atomicAdd(&candidates[bin(v.x)], 1u);
        atomicAdd(&candidates[bin(v.y)], 1u);
        atomicAdd(&candidates[bin(v.z)], 1u);
        atomicAdd(&candidates[bin(v.w)], 1u);
        if constexpr (kThresholdOnly)
          local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
      } else {
        for (unsigned j = 0; j < 4 && b + j < complete; ++j) {
          atomicAdd(&candidates[bin(sc[b + j])], 1u);
          if constexpr (kThresholdOnly)
            local_max = max(local_max, sc[b + j]);
        }
      }
    }
    if constexpr (kThresholdOnly)
      atomicMax(&row_max_bits, local_max);
    __syncthreads();
    FindHistogramThreshold<16>(candidates, budget, wave_ties, state);
    if (!windowed || attempt != 0 ||
        (state[0] != 4095 && (state[0] != 0 || base == 0)))
      break;
    // A clipped threshold needs a histogram over the full 32-bit keys.
    prefix_bits = 20;
    base = 0;
  }
  std::uint32_t prefix = (base + state[0]) << prefix_bits;
  std::uint32_t remaining = state[1];
  // Reuse the first histogram as a bounded candidate list. If its bin is
  // larger, later radix passes read the original scores instead.
  const bool compact = state[2] <= 4096 && remaining != state[2];
  const std::uint32_t input_count = compact ? state[2] : complete;
  if (compact) {
    for (std::uint32_t b = threadIdx.x; b < complete; b += blockDim.x) {
      std::uint32_t v = sc[b];
      if ((v & (~0u << prefix_bits)) == prefix)
        candidates[atomicAdd(&candidate_count, 1u)] = v;
    }
    __syncthreads();
  }
  // A whole bin can be accepted as soon as its count fills the remaining
  // budget. Otherwise refine the remaining bits, at most eight per pass.
  for (unsigned bits = prefix_bits; bits > 0 && remaining != state[2];) {
    const unsigned digit_bits = min(bits, 8u);
    const std::uint32_t prefix_mask = ~0u << bits;
    bits -= digit_bits;
    const std::uint32_t radix_mask = (1u << digit_bits) - 1;
    hist[threadIdx.x] = 0;
    __syncthreads();
    for (std::uint32_t b = threadIdx.x; b < input_count; b += blockDim.x) {
      const std::uint32_t v = compact ? candidates[b] : sc[b];
      if ((v & prefix_mask) == prefix)
        atomicAdd(&hist[(v >> bits) & radix_mask], 1u);
    }
    __syncthreads();
    FindHistogramThreshold<1>(hist, remaining, wave_ties, state);
    prefix |= state[0] << bits;
    remaining = state[1];
    __syncthreads();
  }
  const std::uint32_t threshold = prefix;
  if constexpr (kThresholdOnly) {
    if (threadIdx.x == 0) {
      limits[2 * t] = __uint_as_float(threshold);
      limits[2 * t + 1] = __uint_as_float(row_max_bits);
    }
    return;
  }
  // Blocks strictly above the threshold are in; the first `remaining` ties
  // in index order fill the budget. Ties are ranked with a wave ballot and
  // a per-chunk scan over the eight waves.
  if (remaining == state[2]) {
    // Every threshold tie fits (in particular, a unique threshold). No
    // prefix scan is needed: each wave writes one complete mask word.
    for (std::uint32_t chunk = 0; chunk < complete; chunk += blockDim.x) {
      const std::uint32_t b = chunk + threadIdx.x;
      const bool selected = b < complete && sc[b] >= threshold;
      const auto bits = static_cast<std::uint32_t>(__ballot(selected));
      if (lane == 0 && b < complete) {
        words[b / 32] = bits;
      }
    }
    return;
  }
  std::uint32_t ties_before = 0;
  for (std::uint32_t chunk = 0; chunk < complete; chunk += blockDim.x) {
    const std::uint32_t b = chunk + threadIdx.x;
    const std::uint32_t v = b < complete ? sc[b] : 0u;
    const bool tie = b < complete && v == threshold;
    if (b < complete && v > threshold) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    const std::uint64_t ballot = __ballot(tie);
    if (lane == 0) {
      wave_ties[wave] = static_cast<std::uint32_t>(__popcll(ballot));
    }
    __syncthreads();
    std::uint32_t before = ties_before;
    for (std::uint32_t w = 0; w < wave; ++w) {
      before += wave_ties[w];
    }
    before += static_cast<std::uint32_t>(
        __popcll(ballot & ((std::uint64_t{1} << lane) - 1)));
    if (tie && before < remaining) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    std::uint32_t chunk_ties = 0;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      chunk_ties += wave_ties[w];
    }
    ties_before += chunk_ties;
    __syncthreads();
  }
}

/// grid (queries), block 256. Writes each query's selected block indices,
/// ascending, to list[t * stride + 1 ...] and their count to list[t * stride],
/// so the decode attention reads a ready list instead of every one of its
/// heads and splits rescanning the whole mask.
__global__ void CompactSelectionKernel(
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    std::uint32_t* __restrict__ list, std::uint32_t stride,
    const std::uint32_t* __restrict__ start_pos, std::uint32_t ratio) {
  // Each thread owns kWords consecutive mask words, so one pass covers
  // 256 * kWords * 32 blocks (131,072 tokens at ratio 4) and the loads are
  // issued together instead of one dependent window at a time.
  constexpr std::uint32_t kWords = 4;
  constexpr std::uint32_t kChunk = 256 * kWords;  // words per pass
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  const std::uint32_t n_complete = (*start_pos + t + 1) / ratio;
  const std::uint32_t n_words = (n_complete + 31) / 32;
  const std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  std::uint32_t* out = list + static_cast<std::size_t>(t) * stride + 1;
  std::uint32_t written = 0;  // selected blocks of the earlier passes
  for (std::uint32_t c0 = 0; c0 < n_words; c0 += kChunk) {
    std::uint32_t bits[kWords];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      bits[j] = w < n_words ? words[w] : 0u;
      // Only complete blocks are listed.
      if ((w + 1) * 32 > n_complete) {
        bits[j] &= w * 32 >= n_complete ? 0u : (1u << (n_complete % 32)) - 1u;
      }
      count += __popc(bits[j]);
    }
    std::uint32_t incl = count;
    for (std::uint32_t off = 1; off < 32; off <<= 1) {
      const std::uint32_t v = __shfl_up(incl, off);
      incl += lane >= off ? v : 0u;
    }
    if (lane == 31) {
      wave_total[wave] = incl;
    }
    __syncthreads();
    std::uint32_t base = 0;
    for (std::uint32_t w = 0; w < wave; ++w) {
      base += wave_total[w];
    }
    std::uint32_t total = 0;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += wave_total[w];
    }
    std::uint32_t slot = written + base + incl - count;
#pragma unroll
    for (std::uint32_t j = 0; j < kWords; ++j) {
      const std::uint32_t w = c0 + (i * kWords) + j;
      for (std::uint32_t b = bits[j]; b != 0; b &= b - 1) {
        if (slot + 1 < stride) {
          out[slot] = (w * 32) + static_cast<std::uint32_t>(__builtin_ctz(b));
        }
        ++slot;
      }
    }
    written += total;
    __syncthreads();  // wave_total is rewritten by the next pass
  }
  if (i == 0) {
    list[static_cast<std::size_t>(t) * stride] = min(written, stride - 1);
  }
}

/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks, tiles cut across windows), so the key
/// work costs the budget rather than the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and AttentionMergeKernel
/// combines them, otherwise the normalized row goes straight to `out`.
template<std::uint32_t kGroup>
__global__ void AttentionKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    float* partials, const std::uint32_t* start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
    const std::uint32_t* sel_list, std::uint32_t list_stride) {
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[kGroup][256];
  __shared__ float p[kGroup][kTile];
  __shared__ float shared[kGroup][8];
  __shared__ std::uint32_t keys[kTile];
  // Room for one carried partial tile at the model's ratio of 4 (under a
  // tile's worth of blocks). A whole tile of keys would push the kernel past
  // 16 KiB of LDS and cost a resident block per CU on multi-row calls; below
  // ratio 4 a partial tile too big to carry is attended in its window.
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  // A block serves kGroup query heads of one KV head: every K and V row it
  // loads feeds each head's unchanged arithmetic.
  const std::uint32_t h0 = blockIdx.x * kGroup;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = *start_pos + t;
  const std::uint32_t kvh = h0 / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  const std::uint32_t* words =
      mask == nullptr ? nullptr
                      : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    qs[g][i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h0 + g) * d + i]
                     : 0.0f;
  }
  __syncthreads();
  float m[kGroup];
  float l[kGroup];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[kGroup][8] = {};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Rows are read eight contiguous halves per lane, one 16-byte load, so a
  // wave reads a whole 256-wide row at once. A wave issues the rows of
  // `kBatch` consecutive keys of its 32 before using any, so their loads
  // overlap instead of each waiting out its own latency. Empty lanes read
  // the last key's row and are never used; a batch with no key at all is
  // skipped (returns false).
  constexpr std::uint32_t kBatch = 8;
  const auto load_batch = [&](const __half* head, std::uint32_t base,
                              uint4* rows) {
    bool any = false;
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      any = any || keys[base + b] < n_kv;
    }
    if (!any) {
      return false;
    }
#pragma unroll
    for (std::uint32_t b = 0; b < kBatch; ++b) {
      const std::uint32_t j = min(keys[base + b], n_kv - 1);
      rows[b] = *reinterpret_cast<const uint4*>(
          head + (static_cast<std::size_t>(j) * kv_stride) + (lane * 8));
    }
    return true;
  };
  const auto unpack8 = [](const uint4& packed, float* out8) {
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  // The block reductions of every head in one pass: each head keeps
  // BlockMax/BlockSum's order (lane tree, then waves in order).
  const auto group_max = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] = fmaxf(v[g], XorLane(v[g], offset));
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = -INFINITY;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total = fmaxf(total, shared[g][w]);
      }
      v[g] = total;
    }
  };
  const auto group_sum = [&](float* v) {
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        v[g] += XorLane(v[g], offset);
      }
    }
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (std::uint32_t g = 0; g < kGroup; ++g)
        shared[g][wave] = v[g];
    }
    __syncthreads();
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      float total = 0.0f;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += shared[g][w];
      }
      v[g] = total;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[kGroup][8];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        qv[g][j] = qs[g][(lane * 8) + j];
      }
    }
    float s_mine[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      s_mine[g] = -INFINITY;
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(k_head, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        const std::uint32_t j = keys[(wave * 32) + k0 + b];
        float kv[8];
        unpack8(rows[b], kv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          // The lane's eight products in the order fast-math has always
          // summed them, spelled out so the scores stay bitwise.
          float dot = qv[g][7] * kv[7];
          dot = fmaf(qv[g][3], kv[3], dot);
          dot = fmaf(qv[g][5], kv[5], dot);
          dot = fmaf(qv[g][1], kv[1], dot);
          dot = fmaf(qv[g][6], kv[6], dot);
          dot = fmaf(qv[g][2], kv[2], dot);
          dot = fmaf(qv[g][4], kv[4], dot);
          dot = fmaf(qv[g][0], kv[0], dot);
          dot = WaveSum(dot);
          if (lane == k0 + b) {
            s_mine[g] = j < n_kv ? dot * scale : -INFINITY;
          }
        }
      }
    }
    float tile_max[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g)
      tile_max[g] = s_mine[g];
    group_max(tile_max);
    float rescale[kGroup];
    float tile_sum[kGroup];
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      const float m_new = fmaxf(m[g], tile_max[g]);
      rescale[g] = m[g] == -INFINITY ? 0.0f : __expf(m[g] - m_new);
      const float pj =
          s_mine[g] == -INFINITY ? 0.0f : __expf(s_mine[g] - m_new);
      p[g][i] = pj;
      tile_sum[g] = pj;
      m[g] = m_new;
    }
    group_sum(tile_sum);
#pragma unroll
    for (std::uint32_t g = 0; g < kGroup; ++g) {
      l[g] = l[g] * rescale[g] + tile_sum[g];
#pragma unroll
      for (std::uint32_t x = 0; x < 8; ++x) {
        acc[g][x] *= rescale[g];
      }
    }
    __syncthreads();
    for (std::uint32_t k0 = 0; k0 < 32; k0 += kBatch) {
      uint4 rows[kBatch];
      if (!load_batch(v_head, (wave * 32) + k0, rows)) {
        continue;
      }
#pragma unroll
      for (std::uint32_t b = 0; b < kBatch; ++b) {
        float vv[8];
        unpack8(rows[b], vv);
#pragma unroll
        for (std::uint32_t g = 0; g < kGroup; ++g) {
          const float w = p[g][(wave * 32) + k0 + b];
          if (w != 0.0f) {
#pragma unroll
            for (std::uint32_t x = 0; x < 8; ++x) {
              acc[g][x] = fmaf(w, vv[x], acc[g][x]);
            }
          }
        }
      }
    }
    __syncthreads();
  };

  if (words == nullptr) {
    for (std::uint32_t tile = split * kTile; tile < n_kv;
         tile += kTile * splits) {
      keys[i] = tile + i < n_kv ? tile + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
    const std::uint32_t n_complete = tail_start / ratio;
    const std::uint32_t lane = i & 31u;
    const std::uint32_t wave = i >> 5u;
    // Tiles are cut from the running compacted list, not per window: the
    // budget's ~512 selected blocks make the same eight full tiles at any
    // depth, dealt round-robin over the splits. Cut per window, a deep
    // context scattered them into dozens of mostly empty tiles, and every
    // window holding fewer than one tile's blocks landed on split 0 alone,
    // so decode attention grew with the context instead of the budget.
    const std::uint32_t per_tile = kTile / ratio;
    std::uint32_t carry = 0;    // compacted blocks not yet cut into a tile
    std::uint32_t tile_no = 0;  // tiles cut so far (the same in every split)
    if (sel_list != nullptr) {
      // The selection arrives compacted: tile k is entries 64k..64k+63 of the
      // ascending list (count at slot 0), the same cut the window scan below
      // makes, dealt round-robin over the splits. The last tile may be
      // partial.
      const std::uint32_t* picked =
          sel_list + static_cast<std::size_t>(t) * list_stride;
      const std::uint32_t n = picked[0];
      const std::uint32_t* row = picked + 1;
      const std::uint32_t entry = i / ratio;   // this thread's block in a tile
      const std::uint32_t offset = i % ratio;  // and its key within the block
      for (std::uint32_t t0 = 0; t0 < n; t0 += per_tile, ++tile_no) {
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t len = min(per_tile, n - t0);
        keys[i] = entry < len ? (row[t0 + entry] * ratio) + offset : n_kv;
        __syncthreads();
        tile_step();
      }
    }
    for (std::uint32_t w0 = 0; sel_list == nullptr && w0 < n_complete;
         w0 += kWindow) {
      // Thread i owns blocks w0 + 4i .. +3 of the window: flag the selected
      // ones and compact their indices with a block-wide exclusive scan,
      // appending after the carried-over blocks.
      // The four blocks share one mask word: read it once.
      std::uint32_t flags = 0;
      std::uint32_t count = 0;
      const std::uint32_t b0 = w0 + (i * 4);
      // Blocks past the mask row are unselected.
      const std::uint32_t word =
          b0 < n_complete && b0 / 32 < mask_words ? words[b0 / 32] : 0u;
      for (std::uint32_t k = 0; k < 4; ++k) {
        const std::uint32_t b = b0 + k;
        const bool set = b < n_complete && ((word >> (b % 32)) & 1u);
        flags |= (set ? 1u : 0u) << k;
        count += set ? 1u : 0u;
      }
      std::uint32_t incl = count;
      for (std::uint32_t off = 1; off < 32; off <<= 1) {
        const std::uint32_t v = __shfl_up(incl, off);
        incl += lane >= off ? v : 0u;
      }
      if (lane == 31) {
        wave_total[wave] = incl;
      }
      __syncthreads();
      std::uint32_t base = 0;
      for (std::uint32_t w = 0; w < wave; ++w) {
        base += wave_total[w];
      }
      std::uint32_t total = 0;
      for (std::uint32_t w = 0; w < 8; ++w) {
        total += wave_total[w];
      }
      std::uint32_t slot = carry + base + incl - count;
      for (std::uint32_t k = 0; k < 4; ++k) {
        if ((flags >> k) & 1u) {
          list[slot++] = w0 + (i * 4) + k;
        }
      }
      __syncthreads();
      const std::uint32_t n = carry + total;
      std::uint32_t t0 = 0;
      for (; t0 < n; t0 += per_tile, ++tile_no) {
        const std::uint32_t len = min(per_tile, n - t0);
        if (len < per_tile && len <= kCarry) {
          break;  // carried into the next window
        }
        if (tile_no % splits != split) {
          continue;
        }
        const std::uint32_t entry = i / ratio;
        keys[i] = entry < len ? (list[t0 + entry] * ratio) + (i % ratio) : n_kv;
        __syncthreads();
        tile_step();
      }
      // Move the partial tile's blocks to the front for the next window.
      carry = t0 < n ? n - t0 : 0;
      if (t0 > 0) {
        const std::uint32_t moved = i < carry ? list[t0 + i] : 0u;
        __syncthreads();
        if (i < carry) {
          list[i] = moved;
        }
      }
      __syncthreads();
    }
    if (carry > 0 && tile_no % splits == split) {
      const std::uint32_t entry = i / ratio;
      keys[i] = entry < carry ? (list[entry] * ratio) + (i % ratio) : n_kv;
      __syncthreads();
      tile_step();
    }
    // The incomplete tail block is always visible.
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  }
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroup; ++g) {
    const std::uint32_t h = h0 + g;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      red[wave][(lane * 8) + x] = acc[g][x];
    }
    __syncthreads();
    float total = 0.0f;
    for (std::uint32_t w = 0; w < 8; ++w) {
      total += red[w][i];
    }
    if (splits == 1) {
      if (i < d) {
        out[(static_cast<std::size_t>(t) * heads + h) * d + i] =
            l[g] == 0.0f ? 0.0f : total / l[g];
      }
    } else {
      float* part =
          partials +
          ((static_cast<std::size_t>(t) * heads + h) * splits + split) *
              (d + 2);
      if (i < d) {
        part[2 + i] = total;
      }
      if (i == 0) {
        part[0] = m[g];
        part[1] = l[g];
      }
    }
    __syncthreads();  // red is rewritten by the next head
  }
}

/// grid (heads, queries): merges the split partials of one row with the
/// usual log-sum-exp rescaling.
__global__ void AttentionMergeKernel(const float* partials, float* out,
                                     std::uint32_t heads, std::uint32_t d,
                                     std::uint32_t splits) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = threadIdx.x;
  const float* base =
      partials + (static_cast<std::size_t>(t) * heads + h) * splits * (d + 2);
  float m = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    m = fmaxf(m, base[s * (d + 2)]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* part = base + s * (d + 2);
    const float ms = part[0];
    const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l += part[1] * scale;
    if (i < d) {
      acc += part[2 + i] * scale;
    }
  }
  if (i < d) {
    out[(static_cast<std::size_t>(t) * heads + h) * d + i] =
        l == 0.0f ? 0.0f : acc / l;
  }
}

// Keep the original block-wide softmax reduction. Selection then stays in
// one wave's registers, retaining probability ordering and lowest-index ties.
template<unsigned MaxExperts>
__device__ __forceinline__ void RouterTopKBody(
    std::uint32_t t, const float* logits, std::uint32_t stride,
    std::int32_t* ids, float* weights, std::uint32_t n_experts, std::uint32_t k,
    float* probs, float* shared, std::uint32_t* chosen, float* chosen_p) {
  const float* src = logits + static_cast<std::size_t>(t) * stride;
  float local_max = -INFINITY;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, src[e]);
  }
  const float max_logit = BlockMax(local_max, shared);
  float local_sum = 0.0f;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] = __expf(src[e] - max_logit);
    local_sum += probs[e];
  }
  const float denom = BlockSum(local_sum, shared);
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] /= denom;
  }
  __syncthreads();

  if (threadIdx.x >= 32)
    return;
  constexpr unsigned Items = MaxExperts / 32;
  float values[Items];
#pragma unroll
  for (unsigned j = 0; j < Items; ++j) {
    unsigned e = threadIdx.x + j * 32;
    values[j] = e < n_experts ? probs[e] : -1.0f;
  }
  for (unsigned slot = 0; slot < k; ++slot) {
    float best = -1.0f;
    unsigned index = 0xffffffffu;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      unsigned e = threadIdx.x + j * 32;
      if (values[j] > best) {
        best = values[j];
        index = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float other = XorLane(best, offset);
      unsigned oi = XorLane(index, offset);
      if (other > best || (other == best && oi < index)) {
        best = other;
        index = oi;
      }
    }
    if (threadIdx.x == 0) {
      chosen[slot] = index;
      chosen_p[slot] = best;
    }
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      if (threadIdx.x + j * 32 == index)
        values[j] = -1.0f;
    }
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      sum += chosen_p[slot];
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      ids[t * k + slot] = static_cast<std::int32_t>(chosen[slot]);
      weights[t * k + slot] = chosen_p[slot] / sum;
    }
  }
}

template<unsigned MaxExperts>
__global__ void RouterTopKKernel(const float* logits, std::uint32_t stride,
                                 std::int32_t* ids, float* weights,
                                 std::uint32_t n_experts, std::uint32_t k) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  RouterTopKBody<MaxExperts>(blockIdx.x, logits, stride, ids, weights,
                             n_experts, k, probs, shared, chosen, chosen_p);
}

/// grid (tokens, dim chunks of kThreads). Up to kMaxSlots slots, every read
/// is issued before the first product (a slot loop waits out each load in
/// turn), and the sum still runs slot by slot from zero.
__global__ void MoeEpilogueKernel(const float* expert_out, const float* weights,
                                  const float* shared_out, const float* gate,
                                  std::uint32_t gate_stride, float* out,
                                  std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= dim) {
    return;
  }
  constexpr std::uint32_t kMaxSlots = 16;
  if (k <= kMaxSlots) {
    const float* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
    float w[kMaxSlots];
    float v[kMaxSlots];
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      w[s] = s < k ? weights[t * k + s] : 0.0f;
      v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
    }
    const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
    const float sh = shared_out[idx];
    const float g = gate[static_cast<std::size_t>(t) * gate_stride];
    float acc = Materialize(0.0f);
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      if (s < k) {
        acc = Materialize(acc + w[s] * v[s]);
      }
    }
    out[idx] = acc + SigmoidF(g) * sh;
    return;
  }
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < k; ++s) {
    acc += weights[t * k + s] *
           expert_out[(static_cast<std::size_t>(t) * k + s) * dim + i];
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  out[idx] = acc + SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]) *
                       shared_out[idx];
}

/// Four adjacent output lanes per thread: the same reduction over the top-k
/// slots with a quarter of the waves, so the per-wave issue overhead no
/// longer hides the streaming reads.
/// `ExpertT` is float, or __half when the routed down projection wrote its
/// rows as F16.
template<typename ExpertT>
__global__ void MoeEpilogueVec4Kernel(const ExpertT* expert_out,
                                      const float* weights,
                                      const float* shared_out,
                                      const float* gate,
                                      std::uint32_t gate_stride, float* out,
                                      std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  if (i >= dim) {
    return;
  }
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
  const ExpertT* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
  for (std::uint32_t s = 0; s < k; ++s) {
    const float w = weights[t * k + s];
    const float4 v = Load4(rows + static_cast<std::size_t>(s) * dim);
    acc.x += w * v.x;
    acc.y += w * v.y;
    acc.z += w * v.z;
    acc.w += w * v.w;
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const float4 sh = *reinterpret_cast<const float4*>(shared_out + idx);
  acc.x += g * sh.x;
  acc.y += g * sh.y;
  acc.z += g * sh.z;
  acc.w += g * sh.w;
  *reinterpret_cast<float4*>(out + idx) = acc;
}

/// dst[t] = row < 0 ? alt[t] : base[(row + t)]: the draft block's hidden
/// input, a kept trunk row or its own carried residual.
__global__ void MtpHiddenKernel(const float* base, const float* alt,
                                const std::int32_t* row, float* dst,
                                std::uint32_t width) {
  const std::uint32_t t = blockIdx.x;
  const float* src = *row < 0
                         ? alt + static_cast<std::size_t>(t) * width
                         : base + (static_cast<std::size_t>(*row) + t) * width;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    dst[static_cast<std::size_t>(t) * width + i] = src[i];
  }
}

/// MtpHiddenKernel in 16-byte pieces over grid (tokens, chunks of kThreads).
__global__ void MtpHiddenVec4Kernel(const float4* base, const float4* alt,
                                    const std::int32_t* row, float4* dst,
                                    std::uint32_t width4) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= width4) {
    return;
  }
  const float4* src =
      *row < 0 ? alt + static_cast<std::size_t>(t) * width4
               : base + (static_cast<std::size_t>(*row) + t) * width4;
  dst[static_cast<std::size_t>(t) * width4 + i] = src[i];
}

__global__ void MtpAddEmbeddingKernel(const float* embedding, float* residual,
                                      std::uint32_t hidden,
                                      std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < streams * hidden; i += blockDim.x) {
    residual[static_cast<std::size_t>(t) * streams * hidden + i] +=
        embedding[static_cast<std::size_t>(t) * hidden + i % hidden];
  }
}

/// MtpAddEmbeddingKernel in 16-byte pieces over grid (tokens, chunks of
/// kThreads): the same one add per element. `hidden4` is hidden / 4.
__global__ void MtpAddEmbeddingVec4Kernel(const float4* embedding,
                                          float4* residual,
                                          std::uint32_t hidden4,
                                          std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= streams * hidden4) {
    return;
  }
  const float4 a =
      embedding[static_cast<std::size_t>(t) * hidden4 + i % hidden4];
  float4& r = residual[static_cast<std::size_t>(t) * streams * hidden4 + i];
  float4 v = r;
  v.x += a.x;
  v.y += a.y;
  v.z += a.z;
  v.w += a.w;
  r = v;
}

__device__ __forceinline__ ArgmaxCandidate BetterCandidate(ArgmaxCandidate a,
                                                           ArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ ArgmaxCandidate ArgmaxBlock(ArgmaxCandidate best,
                                       ArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1) {
    best = BetterCandidate(
        best, {XorLane(best.value, offset), XorLane(best.index, offset)});
  }
  if (lane == 0) {
    shared[wave] = best;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w) {
      best = BetterCandidate(best, shared[w]);
    }
  }
  return best;
}

__global__ void ArgmaxPartialKernel(const float* logits,
                                    ArgmaxCandidate* partial,
                                    std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.y;
  const float* src = logits + static_cast<std::size_t>(t) * vocab;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[t * kArgmaxParts + blockIdx.x] = best;
  }
}

__global__ void ArgmaxFinishKernel(const float* logits,
                                   const ArgmaxCandidate* partial,
                                   std::int32_t* out, std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts) {
    best = partial[t * kArgmaxParts + threadIdx.x];
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    // std::max_element keeps element zero when it is NaN; later NaNs
    // never replace a finite candidate.
    out[t] =
        isnan(logits[static_cast<std::size_t>(t) * vocab]) ? 0 : best.index;
  }
}

__device__ __forceinline__ PenaltyArgmaxCandidate
BetterPenaltyCandidate(PenaltyArgmaxCandidate a, PenaltyArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ PenaltyArgmaxCandidate PenaltyArgmaxBlock(
    PenaltyArgmaxCandidate best, PenaltyArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1)
    best = BetterPenaltyCandidate(
        best, {__shfl_xor(best.value, offset), __shfl_xor(best.index, offset)});
  if (lane == 0)
    shared[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w)
      best = BetterPenaltyCandidate(best, shared[w]);
  }
  return best;
}

__global__ void PenaltyArgmaxPartialKernel(const float* logits,
                                           GreedyPenaltyRows penalties,
                                           float repeat, float frequency,
                                           float presence,
                                           PenaltyArgmaxCandidate* partial,
                                           std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * vocab;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (unsigned token = blockIdx.x * kThreads + threadIdx.x; token < vocab;
       token += kArgmaxParts * kThreads) {
    if (!isfinite(src[token]))
      continue;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < token)
        begin = mid + 1;
      else
        end = mid;
    }
    double value = src[token];
    if (begin < penalties.offsets[row + 1] &&
        penalties.penalties[begin].token == token) {
      const auto penalty = penalties.penalties[begin];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

__global__ void PenaltyArgmaxFinishKernel(const float* logits,
                                          const PenaltyArgmaxCandidate* partial,
                                          ArgmaxCandidate* out,
                                          std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const auto row = blockIdx.x;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts)
    best = partial[row * kArgmaxParts + threadIdx.x];
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    out[row] =
        best.index < vocab
            ? ArgmaxCandidate{logits[std::size_t(row) * vocab + best.index],
                              best.index}
            : ArgmaxCandidate{NAN, -1};
}

constexpr unsigned kMtpCandidateTile = 1024;

__global__ void GatherArgmaxCandidatesKernel(const float* logits,
                                             const std::uint32_t* ids,
                                             ArgmaxCandidate* out,
                                             std::uint32_t rows,
                                             std::uint32_t vocab) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto id = ids[row];
    out[row] = id < vocab
                   ? ArgmaxCandidate{logits[std::size_t(row) * vocab + id],
                                     static_cast<std::int32_t>(id)}
                   : ArgmaxCandidate{NAN, -1};
  }
}

// A token excluded from its tile's top Keep cannot enter the global top Keep.
// Reduce tiles repeatedly, retaining the original order of equal scores.
// Only token IDs need to survive between passes; the original logit buffer
// supplies scores and preserves the sign of zero in the final output.
template<unsigned Keep>
__global__ void MtpCandidateTileKernel(const float* logits,
                                       const std::uint32_t* input,
                                       std::uint32_t* output, float* scores,
                                       std::uint32_t size,
                                       std::uint32_t vocab) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const std::size_t i =
        std::size_t(blockIdx.x) * kMtpCandidateTile + threadIdx.x * 4 + j;
    const auto id = i < size ? (input != nullptr ? input[i] : i) : UINT32_MAX;
    ids[j] = static_cast<std::uint32_t>(id);
    const float value = id < vocab ? logits[id] : -INFINITY;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned rank = threadIdx.x * 4 + j;
    if (rank < min(Keep, size)) {
      output[blockIdx.x * Keep + rank] = ids[j];
      if (scores != nullptr) {
        const float value = ids[j] < vocab ? logits[ids[j]] : -INFINITY;
        scores[rank] = isfinite(value) ? value : -INFINITY;
      }
    }
  }
}

// Verification candidates: the exact top-kMtpCandidates tokens of a row plus
// every penalized token, so the CPU can reproduce the post-penalty top-k
// without a vocabulary row download. A token excluded from its tile's top
// kMtpCandidates cannot enter the global top kMtpCandidates; penalized tokens
// are marked excluded on the first pass only, where every entry is a raw
// vocabulary index.
template<bool First>
__global__ void VerificationCandidateTileKernel(
    const float* logits, GreedyPenaltyRows penalties,
    const std::uint32_t* input, std::uint32_t* output, std::uint32_t size,
    std::uint32_t vocab, std::uint32_t stride) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  __shared__ unsigned excluded[kMtpCandidateTile / 32];
  __shared__ unsigned first_penalty;
  const unsigned row = blockIdx.y;
  const auto begin = blockIdx.x * kMtpCandidateTile;
  if constexpr (First) {
    if (threadIdx.x < kMtpCandidateTile / 32)
      excluded[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
      auto lo = penalties.offsets[row];
      auto hi = penalties.offsets[row + 1];
      while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (penalties.penalties[mid].token < begin)
          lo = mid + 1;
        else
          hi = mid;
      }
      first_penalty = lo;
    }
    __syncthreads();
    for (auto i = first_penalty + threadIdx.x; i < penalties.offsets[row + 1];
         i += blockDim.x) {
      const auto token = penalties.penalties[i].token;
      if (token >= begin + kMtpCandidateTile)
        break;
      const auto offset = token - begin;
      atomicOr(&excluded[offset / 32], 1U << (offset % 32));
    }
    __syncthreads();
  }
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto offset = threadIdx.x * 4 + j;
    const auto i = begin + offset;
    auto id = i < size ? (First ? i : input[std::size_t(row) * stride + i])
                       : UINT32_MAX;
    if constexpr (First) {
      if ((excluded[offset / 32] >> (offset % 32)) & 1U)
        id = UINT32_MAX;
    }
    const float value =
        id < vocab ? logits[std::size_t(row) * vocab + id] : -INFINITY;
    // Drop the ID too: a subsequent pass must never resurrect an excluded
    // or nonfinite entry by reading its original logit.
    ids[j] = isfinite(value) ? id : UINT32_MAX;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto rank = threadIdx.x * 4 + j;
    if (rank < kMtpCandidates)
      output[std::size_t(row) * stride + blockIdx.x * kMtpCandidates + rank] =
          ids[j];
  }
}

__global__ void GatherVerificationCandidatesKernel(
    const float* logits, GreedyPenaltyRows penalties, const std::uint32_t* ids,
    sampling::LogitCandidate* out, std::uint32_t vocab, std::uint32_t stride) {
  const auto row = blockIdx.x;
  const auto count =
      kMtpCandidates + penalties.offsets[row + 1] - penalties.offsets[row];
  auto* destination = out + row * kMtpCandidates + penalties.offsets[row];
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    const auto id =
        i < kMtpCandidates
            ? ids[std::size_t(row) * stride + i]
            : penalties.penalties[penalties.offsets[row] + i - kMtpCandidates]
                  .token;
    destination[i] =
        id < vocab
            ? sampling::LogitCandidate{id,
                                       logits[std::size_t(row) * vocab + id]}
            : sampling::LogitCandidate{UINT32_MAX, -INFINITY};
  }
}

__global__ void CopyKernel(const float* src, float* dst, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}
inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/models/qwen/hip/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Every block owns 32
// queries x 2 heads = 64 rows against one 16-key tile at a time; eight waves
// split as four S tiles x two halves of the head dimension, and the next
// tile's K/V is prefetched into registers behind the current tile's S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.
// Debug probes for the fused attention kernel (inf/NaN counters filled through
// `dbg`, printed when GUFO_ATTN_DBG=1). Compiled out by default: they sit
// inside the key sweep and cost register pressure and speed at depth even when
// unused.
#ifndef GUFO_ATTN_PROBE
#define GUFO_ATTN_PROBE 0
#endif

#if GUFO_ATTN_PROBE
__device__ __forceinline__ bool HalfInfWord(unsigned w) {
  const auto inf = [](unsigned h) {
    return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) == 0u;
  };
  return inf(w & 0xFFFFu) || inf(w >> 16);
}
#endif

constexpr std::uint32_t kWmmaHeadDim = 256;
constexpr std::uint32_t kWmmaQueryHeads = 24;
constexpr std::uint32_t kWmmaSmallQueryHeads = 16;
constexpr std::uint32_t kWmmaKvHeads = 2;
constexpr std::uint32_t kWmmaGqa = kWmmaQueryHeads / kWmmaKvHeads;
constexpr std::uint32_t kWmmaAttnWidth = kWmmaQueryHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaKvWidth = kWmmaKvHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaHeads = 2;  // query heads per block, divides GQA
// Sixteen queries keep the causal-tail accumulator in registers.
constexpr std::uint32_t kWmmaQueryRows = 16;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaRatio = 4;
constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;
// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;
// The sparse window builds its union mask in passes of 256 threads x eight
// words (one bit per 4-token block, 262,144 visible tokens per pass), so the
// live extent is not bounded by the pass. A compact list entry keeps the block
// index below its membership bits, which bounds the extent at 2^28 blocks.
constexpr std::uint32_t kWmmaPassWords = 256 * 8;
constexpr std::uint32_t kWmmaMemberShift = 28;

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The sparse window packs four queries x twelve heads into three row
/// blocks without padding, with adjacent blocks covering both KV heads: the key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         bool kLateV = false, std::uint32_t kQHeads = kWmmaQueryHeads,
         bool kWideSplit = false>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0
#if GUFO_ATTN_PROBE
    ,
    int* __restrict__ dbg = nullptr
#endif
) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kGqa = kQHeads / kWmmaKvHeads;
  constexpr std::uint32_t kAttnWidth = kQHeads * kWmmaHeadDim;
  static_assert(kGqa % kWmmaHeads == 0, "head pairs divide the GQA group");
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || kQueryRows * kGqa == 48 ||
                    kQueryRows * kGqa == 32,
                "four queries pack twelve or eight heads into whole tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  // Sparse S tiles split their K sweep over every wave; the dense window
  // keeps its two-way order.
  constexpr std::uint32_t kKSplit =
      (kPackHeads && kWideSplit && 8 % kSTiles == 0) ? 8 / kSTiles : 2;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / kKSplit;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == (kPackHeads ? kRowBlocks : 2),
                "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * kKSplit == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kWmmaKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kWmmaKvHeads : blockIdx.y / (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kGqa
                 : (kv_head * kGqa) +
                       ((blockIdx.y % (kGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kGqa);
  };

  constexpr std::uint32_t kKvLdsHalves =
      (kKeys * kWmmaKStride > kHeadDim * kVtStride) ? (kKeys * kWmmaKStride)
                                                    : (kHeadDim * kVtStride);
  __shared__ __half kv_lds[kKvLdsHalves];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  __shared__ float s_lds[kKSplit][kSTiles][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < kKSplit * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) * kAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#if GUFO_ATTN_PROBE
        if (dbg && !(std::isfinite(f.x) && std::isfinite(f.y) &&
                     std::isfinite(f.z) && std::isfinite(f.w))) {
          atomicAdd(dbg + 0, 1);
        }
#endif
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores the union words of wider selections used by operator callers
  // while they fit.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = kWmmaMemberShift;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  const unsigned word_count = (n_blocks + 31) / 32;
  // A non-compact union keeps its words in LDS while they fit; past that the
  // walk recomputes each word from the rows' masks.
  const bool words_in_lds = word_count <= kListCapacity;
  const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
  // Union word `w` once the always-visible tail and the live extent apply.
  const auto clip_word = [&](unsigned w, unsigned bits) {
    if (w * 32 >= tail_block)
      bits = ~0u;
    else if ((w + 1) * 32 > tail_block)
      bits |= ~0u << (tail_block % 32);
    if ((w + 1) * 32 > n_blocks)
      bits &= (1u << (n_blocks % 32)) - 1u;
    return bits;
  };
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    // A pass covers 256 x 8 words; wider extents take several in block order.
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned pass_first = 0;
    unsigned pass_words = 0;
    unsigned words_per_thread = 0;
    const auto load_pass = [&](unsigned first_word) {
      pass_first = first_word;
      pass_words = min(word_count - first_word, kWmmaPassWords);
      words_per_thread = (pass_words + 255) / 256;
      unsigned count = 0;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        const unsigned w = first_word + offset;
        unsigned bits = 0;
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r)
          row_words[j][r] = 0;
        if (j < words_per_thread && offset < pass_words) {
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r) {
            if (r < live_rows) {
              row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
              bits |= row_words[j][r];
            }
          }
          bits = clip_word(w, bits);
        }
        local_words[j] = bits;
        count += __popc(bits);
      }
      return count;
    };
    // Block-wide exclusive prefix of `count` in thread order, and the total.
    const auto scan_counts = [&](unsigned count, unsigned* prefix) {
      unsigned scan = count;
#pragma unroll
      for (unsigned offset = 1; offset < 32; offset *= 2) {
        unsigned before = __shfl_up(scan, offset, 32);
        if (lane >= offset)
          scan += before;
      }
      if (lane == 31)
        wave_counts[wave] = scan;
      __syncthreads();
      unsigned before = scan - count;
      unsigned total = 0;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        if (w < wave)
          before += wave_counts[w];
        total += wave_counts[w];
      }
      *prefix = before;
      return total;
    };
    // This thread's list entries of the loaded pass from `index` on; a
    // bounded emission drops the entries past the list capacity.
    const auto emit_entries = [&](unsigned index, bool bounded) {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned word = pass_first + tid * words_per_thread + j;
        unsigned bits = local_words[j];
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          if (!bounded || index < kListCapacity)
            union_words[index] = (word * 32 + bit) | (members << kMemberShift);
          ++index;
          bits &= bits - 1;
        }
      }
    };
    const auto store_words = [&] {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        if (j < words_per_thread && offset < pass_words)
          union_words[pass_first + offset] = local_words[j];
      }
    };
    if (word_count <= kWmmaPassWords) {
      unsigned prefix = 0;
      selected = scan_counts(load_pass(0), &prefix);
      compact = selected <= kListCapacity;
      if (compact)
        emit_entries(prefix, false);
      else
        store_words();
    } else {
      // Count and emit in one read of the masks. Entries keep block order
      // across passes, so the first kListCapacity are exact; an overflowing
      // union is rewritten as words when they fit LDS.
      for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
        if (first != 0)
          __syncthreads();  // every wave has read wave_counts
        unsigned prefix = 0;
        const unsigned total = scan_counts(load_pass(first), &prefix);
        emit_entries(selected + prefix, true);
        selected += total;
      }
      compact = selected <= kListCapacity;
      if (!compact && words_in_lds) {
        __syncthreads();  // the dropped list is overwritten
        for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
          load_pass(first);
          store_words();
        }
      }
    }
    __syncthreads();
  }
  // Word `w` of the non-compact union.
  const auto union_word = [&](std::uint32_t w) -> std::uint32_t {
    if (words_in_lds)
      return union_words[w];
    unsigned bits = 0;
#pragma unroll
    for (unsigned r = 0; r < kMaskRows; ++r) {
      if (r < live_rows)
        bits |= mask[size_t(query_start + r) * mask_words + w];
    }
    return clip_word(w, bits);
  };
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_word(b / 32) >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
#if GUFO_ATTN_PROBE
    if (dbg && live) {
      bool bad = false;
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        const unsigned* w = reinterpret_cast<const unsigned*>(&dst[j]);
#pragma unroll
        for (std::uint32_t t = 0; t < 4; ++t)
          bad |= HalfInfWord(w[t]);
      }
      if (bad) {
        atomicAdd(dbg + 2, 1);
        atomicExch(reinterpret_cast<unsigned*>(dbg + 3), key_position);
      }
    }
#endif
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      dst[n] =
          live ? *reinterpret_cast<const uint4*>(
                     k_base +
                     (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                     d8)
               : make_uint4(0u, 0u, 0u, 0u);
#if GUFO_ATTN_PROBE
      if (dbg && live) {
        const unsigned* w = reinterpret_cast<const unsigned*>(&dst[n]);
        if (HalfInfWord(w[0]) | HalfInfWord(w[1]) | HalfInfWord(w[2]) |
            HalfInfWord(w[3])) {
          atomicAdd(dbg + 1, 1);
          atomicExch(reinterpret_cast<unsigned*>(dbg + 12), key_position);
        }
      }
#endif
    }
  };

  uint4 k_cur[kKRegs];
  uint4 v_cur[kVRegs];
  uint4 k_pre[kKRegs];
  uint4 v_pre[kVRegs];
  Tile cur;
  Tile pre;
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_cur);
    load_v(cur, v_cur);
  }

  while (cur.count != 0) {
    // --- stage K from the registers the previous iteration prefetched
    SyncLds();
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kWmmaKStride) + d8]) =
          k_cur[n];
    }
    SyncLds();

    // --- prefetch the next tile. Everything below covers its latency.
    cursor = gather_tile(cursor, pre);
    if (pre.count != 0) {
      load_k(pre, k_pre);
      if constexpr (!kLateV)
        load_v(pre, v_pre);
    }

    // --- S = Q K^T ---
    if (wave < kKSplit * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
      }
      // Each half writes its own slot; the reader sums them.
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
#if GUFO_ATTN_PROBE
        if (dbg && !std::isfinite(s_acc[i])) {
          atomicAdd(dbg + 4, 1);
        }
#endif
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
    SyncLds();

    // QK has finished reading K. V and softmax P use separate LDS, so
    // their writes can share the barrier at the end of softmax.
    {
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        const auto* packed = reinterpret_cast<const __half*>(&v_cur[j]);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          kv_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
        }
      }
    }
    if constexpr (kLateV) {
      if (pre.count != 0)
        load_v(pre, v_pre);
    }

    // --- online softmax: kSoftmaxLanes threads per query row ---
    {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      if (rg < kRows) {
        const std::uint32_t seg = tid % kSoftmaxLanes;
        constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
        const std::uint32_t rb = rg / 16;
        const std::uint32_t row = rg % 16;
        const std::uint32_t local_query = row_query(rb, row);
        const bool live_row = row_live(rb, row);
        const std::uint32_t absolute_query = start_pos + local_query;
        // Keys in the query's own incomplete block are always visible; earlier
        // blocks follow the selection mask.
        const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
        const std::uint32_t* words =
            mask == nullptr || !live_row
                ? nullptr
                : mask + static_cast<std::size_t>(local_query) * mask_words;
        float part_max = -INFINITY;
        float vals[kPerLane];
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m) {
          const std::uint32_t col = (seg * kPerLane) + m;
          const std::uint32_t key_position = tile_key(cur, col);
          bool valid = live_row && key_position <= absolute_query &&
                       key_position < context_end;
          if (valid && words != nullptr && key_position < tail_start) {
            if (compact) {
              const std::uint32_t slot =
                  ((col / ratio) * kMaskRows) + (local_query - query_start);
              valid = ((cur.members >> slot) & 1u) != 0u;
            } else {
              const std::uint32_t b = key_position / ratio;
              valid = ((words[b / 32] >> (b % 32)) & 1u) != 0u;
            }
          }
          const std::uint32_t tile = ((col / 16) * kRowBlocks) + rb;
          float score = s_lds[0][tile][row][col % 16];
#pragma unroll
          for (std::uint32_t part = 1; part < kKSplit; ++part) {
            score += s_lds[part][tile][row][col % 16];
          }
          vals[m] = valid ? score : -INFINITY;
#if GUFO_ATTN_PROBE
          if (dbg && !std::isfinite(vals[m])) {
            atomicAdd(dbg + 5, 1);
            vals[m] = -INFINITY;
          }
#endif
          part_max = fmaxf(part_max, vals[m]);
        }
#pragma unroll
        for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
          part_max = fmaxf(part_max, XorLane(part_max, off));
        }
        const float prev_max = running_max;
        const float next_max = fmaxf(prev_max, part_max);
        const float prior_scale =
            isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
        float part_sum = 0.0F;
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m) {
          const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
          part_sum += w;
          p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
        }
#pragma unroll
        for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
          part_sum += XorLane(part_sum, off);
        }
        running_max = next_max;
        running_sum = (running_sum * prior_scale) + part_sum;
        if (seg == 0) {
          row_scale[rg] = prior_scale;
        }
      }
    }
    SyncLds();

    // --- rescale the running O by the new maximum. A lane touches only rows
    // 2i + half_id, so the factors are read once per row block.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }

    // --- O += P V ---
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] = LoadFrag(
            &kv_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = cur.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            kv_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }

#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      k_cur[n] = k_pre[n];
    }
#pragma unroll
    for (std::uint32_t n = 0; n < kVRegs; ++n) {
      v_cur[n] = v_pre[n];
    }
    cur = pre;
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        // The attention output is mathematically bounded by |v|max; any
        // non-finite value here (e.g. a racing writer into the output
        // buffer's tile) must never enter the residual stream.
        if (!std::isfinite(value)) {
          value = 0.0F;
        }
        out[offset] = value;
      }
    }
  }
}

// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights, ported from the Qwen 27B
// route (src/models/qwen/hip/kernels/prefill_quant_gemm.hip,
// opt-c163-blocked-w8a8 with the opt-c179 addressing). Weights stay in their
// row-major 34-byte block_q8_0 layout; activations are quantized per 32-wide
// block into WMMA B-fragment order:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block, 576 bytes per tile.
struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

/// Four elements per lane, eight lanes per 32-wide K block, four blocks per
/// wave: per-block absmax scale, four codes stored as one word straight
/// into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledVec4Kernel(const float* __restrict__ x,
                                          void* __restrict__ y,
                                          std::size_t batch, std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) >> 3u;
  const std::uint32_t lane8 = threadIdx.x & 7u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float4 v = *reinterpret_cast<const float4*>(x + (tok * k) + (blk * 32) +
                                                    (lane8 * 4));
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::uint32_t pos = lane8 * 4;  // 0, 4, ..., 28
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// One wave per (token, 32-wide K block): per-block absmax scale, codes
/// written straight into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledKernel(const float* __restrict__ x,
                                      void* __restrict__ y, std::size_t batch,
                                      std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float val = x[(tok * k) + (blk * 32) + lane_id];
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(val * id));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = q;
  if (lane_id == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

// Preserve the separate scale/SiLU kernel's F32 intermediates before narrowing.
// Without these compiler boundaries, fused F16 output can round differently.
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false,
         int kRowGroup = 1>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  // kRowGroup row tiles of one token tile run back to back in launch order,
  // so they share its activation tile; every dot product keeps its K order.
  const unsigned row_group = blockIdx.y / kRowGroup;
  const unsigned within = (blockIdx.y % kRowGroup) * gridDim.x + blockIdx.x;
  const std::size_t r_block =
      static_cast<std::size_t>(row_group * kRowGroup + within % kRowGroup) * BM;
  const std::size_t t_block = static_cast<std::size_t>(within / kRowGroup) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

struct Q4_1Block {
  __half d;
  __half m;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q4_1Block) == 20, "block_q4_1 must be 20 bytes");

/// Byte `i` of the 16-byte block header (d, dmin, scales[12]).
__device__ __forceinline__ std::uint32_t HeaderByte(const uint4& h,
                                                    std::uint32_t i) {
  const std::uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
  return (word >> (8U * (i & 3U))) & 0xFFU;
}

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ3_K      ? (k / 256) * 110
         : kType == WeightType::kQ4_K    ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K    ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ6_K    ? (k / 256) * 210
         : kType == WeightType::kQ5_1    ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kIQ4_NL  ? (k / 32) * 18
         : kType == WeightType::kIQ3_S   ? (k / 256) * 110
         : kType == WeightType::kIQ2_XXS ? (k / 256) * 66
         : kType == WeightType::kIQ2_S   ? (k / 256) * 82
         : kType == WeightType::kIQ4_XS  ? (k / 256) * 136
         : kType == WeightType::kNVFP4   ? ((k / 2 + k / 16 + 15) / 16) * 16
         : kType == WeightType::kQ8Rep   ? ((k + k / 16 + 15) / 16) * 16
                                         : (k / 32) * sizeof(Q8_0Block);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

const std::uint32_t* Iq3sGridDevice();
const std::uint32_t* Iq2xxsGridDevice();
const std::uint32_t* Iq2sGridDevice();

/// Four IQ4_NL codes (one nibble per byte) to their codebook values carried
/// as signed bytes plus 128, for the 1152-magic half conversion.
__device__ __forceinline__ std::uint32_t Iq4NlBytes(std::uint32_t nibbles) {
  // kvalues_iq4nl + 128, four per word, low byte first.
  constexpr std::uint32_t kT0 = 0x3F2D1801U;  // 1, 24, 45, 63
  constexpr std::uint32_t kT1 = 0x766A5D4FU;  // 79, 93, 106, 118
  constexpr std::uint32_t kT2 = 0xA6998D81U;  // 129, 141, 153, 166
  constexpr std::uint32_t kT3 = 0xF1D9C5B5U;  // 181, 197, 217, 241
  const std::uint32_t sel = nibbles & 0x07070707U;
  const std::uint32_t lo = __builtin_amdgcn_perm(kT1, kT0, sel);
  const std::uint32_t hi = __builtin_amdgcn_perm(kT3, kT2, sel);
  const std::uint32_t mask = ((nibbles >> 3U) & 0x01010101U) * 0xFFU;
  return (hi & mask) | (lo & ~mask);
}

/// IQ3_S: the four grid magnitudes of group g of a staged 32-element
/// sub-block, signed and carried as bytes plus 128 for the 1152-magic
/// conversion. The sub-block multiplier 1 + 2 scale is in the staged scale.
__device__ __forceinline__ std::uint32_t Iq3sBytes(const uint4& chunk, int g,
                                                   const std::uint32_t* grid) {
  const std::uint32_t words[4] = {chunk.x, chunk.y, chunk.z, chunk.w};
  const unsigned index = ((words[g / 4] >> (8 * (g % 4))) & 0xFFU) |
                         (((chunk.w & 0xFFU) << (8 - g)) & 256U);
  const std::uint32_t magnitudes = grid[index];
  const std::uint32_t signs = (chunk.z >> (8 * (g / 2) + 4 * (g % 2))) & 0xFU;
  // 0xFF in each negated byte; magnitudes are odd and at least 1, so the
  // per-byte two's complement never carries into the next byte.
  const std::uint32_t neg =
      SpreadHighBits(signs) >> 4U;  // 0x01 per negated byte
  const std::uint32_t mask = neg * 0xFFU;
  return ((magnitudes ^ mask) + neg) ^ 0x80808080U;
}

/// Four signed grid magnitudes (carried as bytes plus 128): `magnitudes` with
/// byte j negated when bit j of `signs` is set. The IQ2 magnitudes (8, 25, 43)
/// are never zero, so the per-byte two's complement does not carry.
__device__ __forceinline__ std::uint32_t ApplySigns4(std::uint32_t magnitudes,
                                                     std::uint32_t signs) {
  const std::uint32_t neg = SpreadHighBits(signs) >> 4U;
  const std::uint32_t mask = neg * 0xFFU;
  return ((magnitudes ^ mask) + neg) ^ 0x80808080U;
}

/// IQ2_XXS group g (0-7) of a staged 32-element sub-block: chunk.x holds the
/// four grid indices, chunk.y the four 7-bit sign indices (the eighth sign
/// bit is the parity of the seven) and the scale in its top nibble.
__device__ __forceinline__ std::uint32_t Iq2xxsBytes(
    const uint4& chunk, int g, const std::uint32_t* grid) {
  const int l = g >> 1;
  const unsigned index = (chunk.x >> (8 * l)) & 0xFFU;
  const std::uint32_t s7 = (chunk.y >> (7 * l)) & 127U;
  const std::uint32_t sign_byte = s7 | ((__popc(s7) & 1U) << 7U);
  return ApplySigns4(grid[2 * index + (g & 1)],
                     (sign_byte >> (4 * (g & 1))) & 0xFU);
}

/// IQ2_S group g of a staged sub-block: chunk.x holds the four low grid index
/// bytes, chunk.y the four sign bytes and chunk.z the high-bit byte.
__device__ __forceinline__ std::uint32_t Iq2sBytes(const uint4& chunk, int g,
                                                   const std::uint32_t* grid) {
  const int l = g >> 1;
  const unsigned index = ((chunk.x >> (8 * l)) & 0xFFU) |
                         (((chunk.z & 0xFFU) << (8 - 2 * l)) & 0x300U);
  const std::uint32_t sign_byte = (chunk.y >> (8 * l)) & 0xFFU;
  return ApplySigns4(grid[2 * index + (g & 1)],
                     (sign_byte >> (4 * (g & 1))) & 0xFU);
}

// A 16-byte load from a 2-byte aligned address. Going through memcpy into an
// array element keeps the destination in scratch memory, which forces the
// prefetch to wait for its global load and then bounce through scratch.
typedef uint4 UnalignedUint4 __attribute__((aligned(2)));
__device__ __forceinline__ uint4 LoadUint4Aligned2(const std::uint8_t* p) {
  return *reinterpret_cast<const UnalignedUint4*>(p);
}

/// NVFP4 (E2M1) nibbles as signed bytes plus 128 (doubled values 0, 1, 2, 3,
/// 4, 6, 8, 12), four per word, for the 1152 magic conversion.
__device__ __forceinline__ std::uint32_t Nv4Bytes(std::uint32_t nibbles) {
  constexpr std::uint32_t kP0 = 0x83828180U;  // 128 + 0, 1, 2, 3
  constexpr std::uint32_t kP1 = 0x8C888684U;  // 128 + 4, 6, 8, 12
  constexpr std::uint32_t kN0 = 0x7D7E7F80U;  // 128 - 0, 1, 2, 3
  constexpr std::uint32_t kN1 = 0x74787A7CU;  // 128 - 4, 6, 8, 12
  const std::uint32_t sel = nibbles & 0x07070707U;
  const std::uint32_t pos = __builtin_amdgcn_perm(kP1, kP0, sel);
  const std::uint32_t neg = __builtin_amdgcn_perm(kN1, kN0, sel);
  const std::uint32_t mask = ((nibbles >> 3U) & 0x01010101U) * 0xFFU;
  return (neg & mask) | (pos & ~mask);
}

/// UE4M3 scale byte of an NVFP4 sub-block (includes the 0.5 of the doubled
/// E2M1 values).
__device__ __forceinline__ float Nv4Scale(std::uint32_t x) {
  const std::uint32_t e = (x >> 3) & 0xFU;
  const std::uint32_t m = x & 7U;
  const float normal = __uint_as_float(((e + 119U) << 23) | (m << 20));
  const float sub = static_cast<float>(m) * 0.0009765625F;
  const float v = e == 0 ? sub : normal;
  return x == 0x7F ? 0.0F : v;
}

template<WeightType kType, int BM, int BN, int BK, bool kPair = false,
         bool kClampSwiglu = false, bool kSitu = false>
__launch_bounds__(256) __global__ void RoutedF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out,
    const float* __restrict__ swiglu_gate, float* __restrict__ out,
    __half* __restrict__ out_half, std::size_t m, std::size_t k,
    const void* __restrict__ w_up,
    const std::uint32_t* __restrict__ iq3s_grid = nullptr,
    float out_scale = 1.0F, const float* __restrict__ expert_scale = nullptr,
    std::size_t expert_rows = 0) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 16);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ3 = kType == WeightType::kQ3_K;
  constexpr bool kQ6 = kType == WeightType::kQ6_K;
  constexpr bool kQ8R = kType == WeightType::kQ8Rep;
  constexpr bool kQ8 = kType == WeightType::kQ8_0 || kQ8R;
  constexpr bool kNL = kType == WeightType::kIQ4_NL;
  constexpr bool kXs = kType == WeightType::kIQ4_XS;
  constexpr bool kI3 = kType == WeightType::kIQ3_S;
  constexpr bool kI2X = kType == WeightType::kIQ2_XXS;
  constexpr bool kI2S = kType == WeightType::kIQ2_S;
  constexpr bool kNV = kType == WeightType::kNVFP4;
  static_assert(!kQ8R || BM == 128, "Q8Rep loads rows straight into registers");
  static_assert(!kNV || BM == 128,
                "NVFP4 loads each wave's 16 rows straight into registers");
  constexpr bool kGrid = kI3 || kI2X || kI2S;
  // GLM-5.3 experts clamp the gate at 10 and the up projection to +-10.
  // IQ2_XXS always carried it; other types ask for it via kClampSwiglu.
  constexpr bool kSwigluClamp = kI2X || kClampSwiglu;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = (kQ8 || kQ3 || kQ6) ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  constexpr int kCodeBytes = BM * kChunks * 16;
  constexpr int kHighBytes = (kQ5 || kQ5K) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  // The IQ3_S codebook is gathered eight times per K block and lane; staged
  // in LDS it costs no global round trip.
  constexpr int kGridWords = kI2S ? 2048 : 512;
  __shared__ std::uint32_t s_grid[kGrid ? kGridWords : 1];
  if constexpr (kGrid) {
    for (int i = threadIdx.x; i < kGridWords; i += 256) {
      s_grid[i] = iq3s_grid[i];
    }
  }
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  if (bucket_rows - t_local <= 0)
    return;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  // Rows between two experts' weights; a fused gate/up tensor holds 2 m.
  const std::size_t expert_stride = expert_rows != 0 ? expert_rows : m;
  const auto* w_expert =
      static_cast<const std::uint8_t*>(w) +
      static_cast<std::size_t>(expert) * expert_stride * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * expert_stride * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_i3_qh[kWaveRowTiles];  ///< IQ3_S: word with the high-bit byte
  std::uint32_t f_i3_sc[kWaveRowTiles];  ///< IQ3_S: word with the scale byte
  int f_i3_ib32[kWaveRowTiles];       ///< IQ3_S: sub-block in its super-block
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  // Q3_K: the superblock's packed scales and d (.w low half), fetched once
  // per superblock, plus the current group's 16 qs bytes and 16 hmask bytes
  // (one 16-element half each, selected by the fetch chunk).
  uint4 f_q3_hdr[kWaveRowTiles];  ///< scales[0..11] as three words, then d
  uint4 f_q3_q[kWaveRowTiles];    ///< qs bytes 16 f_c .. 16 f_c + 15
  uint4 f_q3_h[kWaveRowTiles];    ///< hmask bytes 16 f_c .. 16 f_c + 15
  // Q6_K: the half's two 16-byte nibble rows (segments 0/2 and 1/3), the
  // 16 high-bit bytes, the superblock's 16 scales and d.
  uint4 f_q6_lo[kWaveRowTiles];
  uint4 f_q6_hi[kWaveRowTiles];
  uint4 f_q6_qh[kWaveRowTiles];
  uint4 f_q6_sc[kWaveRowTiles];
  std::uint32_t f_q6_d[kWaveRowTiles];
  constexpr int kActFetch = BN <= 64 ? 2 : BN <= 128 ? 4 : (BN * 8 + 255) / 256;
  uint4 a_data[kActFetch];
  // NVFP4: each wave owns its 16 weight rows, so their codes and scales go
  // straight from global memory into registers, bypassing LDS.
  uint4 w_code[2], cur_code[2];
  std::uint32_t w_sc = 0, cur_sc = 0;
  // Q8Rep: the same direct path with two 32-code blocks per stage.
  uint4 q_code[4], q_cur[4];
  std::uint32_t q_sc = 0, q_cur_sc = 0;
  const int d_local =
      kPair ? (wave_id & 3) * 16 + sub_lane : wave_id * 16 + sub_lane;
  const int d_row = r_block + d_local;
  const bool d_live = d_row < m_i;
  const std::uint8_t* d_base = w_expert;
  if constexpr (kPair) {
    if (wave_id >= 4)
      d_base = static_cast<const std::uint8_t*>(w_up) +
               static_cast<std::size_t>(expert) * expert_stride * row_bytes;
  }
  const std::uint8_t* d_ptr =
      d_base + static_cast<std::size_t>(d_live ? d_row : m_i - 1) * row_bytes;

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  const __half* a_src[kActFetch];
  bool a_ok[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    // Dead rows read row 0 of x (always valid) and are zeroed after the
    // load: straight-line loads keep the outstanding-load count static, so
    // the wait lands at the first use instead of right after the fetch.
    a_ok[i] = src >= 0;
    a_src[i] =
        src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8) : x;
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = chunk < kActChunks ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      if constexpr (kQ5) {
        const int kb = kb0 + f_c;
        const auto* words = reinterpret_cast<const uint2*>(f_ptr[u]) + (kb * 3);
        const uint2 w0 = words[0];
        const uint2 w1 = words[1];
        const uint2 w2 = words[2];
        f_codes[u] = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high[u] = w0.y;
        f_dm[u] = w0.x;
      } else if constexpr (kNL) {
        // block_iq4_nl is 18 bytes: d, then the 16 code bytes.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 18);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        f_codes[u] = LoadUint4Aligned2(blk + 2);
      } else if constexpr (kXs) {
        // block_iq4_xs: d, scales_h, scales_l[4], then 8 sub-blocks of 16
        // code bytes. The 6-bit scale is formed in commit_stage.
        const int kb = kb0 + f_c;
        const int ib32 = kb % 8;
        const std::uint8_t* blk = f_ptr[u] + (kb / 8) * 136;
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        f_i3_qh[u] = *reinterpret_cast<const std::uint16_t*>(blk + 2);
        f_i3_sc[u] = *reinterpret_cast<const std::uint32_t*>(blk + 4);
        f_i3_ib32[u] = ib32;
        f_codes[u] = LoadUint4Aligned2(blk + 8 + ib32 * 16);
      } else if constexpr (kI3) {
        // One 32-element sub-block per thread: its 8 grid indices, 4 sign
        // bytes, high index bits and scale nibble packed into one chunk.
        const int kb = kb0 + f_c;
        const int ib32 = kb % 8;
        const std::uint8_t* blk = f_ptr[u] + (kb / 8) * 110;
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        std::uint32_t q[2];
        std::uint32_t sg = 0;
        __builtin_memcpy(q, blk + 2 + ib32 * 8, 8);
        __builtin_memcpy(&sg, blk + 74 + ib32 * 4, 4);
        // Raw 16-bit words holding the high-bit byte and the scale byte; the
        // bytes are picked out in commit_stage, so nothing consumes these
        // loads before the compute.
        f_i3_qh[u] =
            *reinterpret_cast<const std::uint16_t*>(blk + 66 + (ib32 & ~1));
        f_i3_sc[u] = *reinterpret_cast<const std::uint16_t*>(blk + 106 +
                                                             ((ib32 / 2) & ~1));
        f_i3_ib32[u] = ib32;
        f_codes[u] = make_uint4(q[0], q[1], sg, 0u);
      } else if constexpr (kI2X) {
        // block_iq2_xxs is 66 bytes: d, then eight 8-byte sub-blocks of four
        // grid indices and four sign indices plus the scale nibble.
        const int kb = kb0 + f_c;
        const int ib32 = kb % 8;
        const std::uint8_t* blk = f_ptr[u] + (kb / 8) * 66;
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        std::uint32_t q[2];
        __builtin_memcpy(q, blk + 2 + ib32 * 8, 8);
        f_codes[u] = make_uint4(q[0], q[1], 0u, 0u);
      } else if constexpr (kI2S) {
        // block_iq2_s is 82 bytes: d, 32 grid index bytes, 32 sign bytes, 8
        // high-bit bytes, 8 scale bytes (a nibble per 16 elements).
        const int kb = kb0 + f_c;
        const int ib32 = kb % 8;
        const std::uint8_t* blk = f_ptr[u] + (kb / 8) * 82;
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        std::uint32_t idx = 0;
        std::uint32_t sgn = 0;
        __builtin_memcpy(&idx, blk + 2 + ib32 * 4, 4);
        __builtin_memcpy(&sgn, blk + 34 + ib32 * 4, 4);
        const std::uint32_t qh = blk[66 + ib32];
        const std::uint32_t sc = blk[74 + ib32];
        f_codes[u] = make_uint4(idx, sgn, qh | (sc << 8U), 0u);
      } else if constexpr (kNV) {
        // Repacked row: 16 nibble bytes per 32-element block, then one UE4M3
        // scale byte per 16 elements.
        w_code[0] = *reinterpret_cast<const uint4*>(d_ptr + (kb0 * 16));
        w_code[1] = *reinterpret_cast<const uint4*>(d_ptr + (kb0 * 16) + 16);
        w_sc = *reinterpret_cast<const std::uint32_t*>(d_ptr + (k / 2) +
                                                       (kb0 * 2));
      } else if constexpr (kQ8R) {
        // Repacked row: 32 code bytes per K block, then one fp16 scale per
        // block; every load is 16-byte aligned.
        const int j = kb0 + f_c;
        (void)j;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          q_code[c] =
              *reinterpret_cast<const uint4*>(d_ptr + (kb0 * 32) + (c * 16));
        q_sc = *reinterpret_cast<const std::uint32_t*>(d_ptr + k + (kb0 * 2));
      } else if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        f_codes[u] = LoadUint4Aligned2(blk + 2);
        f_codes_hi[u] = LoadUint4Aligned2(blk + 18);
      } else if constexpr (kQ6) {
        // block_q6_K is 210 bytes: ql[0..127], qh[128..191], scales[192..207],
        // d[208..209]. Stage kb0 covers two of the half's four segments.
        const std::uint8_t* blk = f_ptr[u] + ((kb0 / 8) * 210);
        const int half = (kb0 & 7) >> 2;
        f_q6_lo[u] = LoadUint4Aligned2(blk + (half * 64) + (16 * f_c));
        f_q6_hi[u] = LoadUint4Aligned2(blk + (half * 64) + 32 + (16 * f_c));
        f_q6_qh[u] = LoadUint4Aligned2(blk + 128 + (half * 32) + (16 * f_c));
        f_q6_sc[u] = LoadUint4Aligned2(blk + 192);
        f_q6_d[u] = *reinterpret_cast<const std::uint16_t*>(blk + 208);
      } else if constexpr (kQ3) {
        // block_q3_K is 110 bytes: hmask[0..31], qs[32..95], scales[96..107],
        // d[108..109]. The thread's 16 elements are group bytes 16 f_c into
        // the half's qs row and the hmask (shared by every group).
        const std::uint8_t* blk = f_ptr[u] + ((kb0 / 8) * 110);
        if ((kb0 & 7) == 0) {
          uint4 hdr;
          __builtin_memcpy(&hdr.x, blk + 96, 4);
          __builtin_memcpy(&hdr.y, blk + 100, 4);
          __builtin_memcpy(&hdr.z, blk + 104, 4);
          __builtin_memcpy(&hdr.w, blk + 108, 2);
          f_q3_hdr[u] = hdr;
        }
        const int half = ((kb0 & 7) >> 2);
        const std::uint8_t* qsb = blk + 32 + half * 32 + 16 * f_c;
        f_q3_q[u] = LoadUint4Aligned2(qsb);
        f_q3_h[u] = LoadUint4Aligned2(blk + 16 * f_c);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        if constexpr (kPair) {
          const int group = sb32 / 2;
          // Select register values explicitly: a runtime array index or C++
          // conditional can become an address select and spill the cache.
          // Three cndmask instructions per word also avoid four ANDs and
          // three ORs. These are wave32 predicates; group is uniform.
          const std::uint32_t low = 0u - (group & 1u);
          const std::uint32_t high = 0u - ((group >> 1u) & 1u);
          const auto select = [](std::uint32_t a, std::uint32_t b,
                                 std::uint32_t mask) {
            std::uint32_t value;
            asm("v_cndmask_b32_e64 %0, %1, %2, %3"
                : "=v"(value)
                : "v"(a), "v"(b), "s"(mask));
            return value;
          };
          const uint4& c0 = code_cache[u][0];
          const uint4& c1 = code_cache[u][1];
          const uint4& c2 = code_cache[u][2];
          const uint4& c3 = code_cache[u][3];
          f_codes[u] = make_uint4(
              select(select(c0.x, c1.x, low), select(c2.x, c3.x, low), high),
              select(select(c0.y, c1.y, low), select(c2.y, c3.y, low), high),
              select(select(c0.z, c1.z, low), select(c2.z, c3.z, low), high),
              select(select(c0.w, c1.w, low), select(c2.w, c3.w, low), high));
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  const auto commit_stage = [&](int kb_commit) {
    if constexpr (kNV) {
      cur_code[0] = w_code[0];
      cur_code[1] = w_code[1];
      cur_sc = w_sc;
    }
    if constexpr (kQ8R) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
        q_cur[c] = q_code[c];
      q_cur_sc = q_sc;
    }
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kI3) {
        // Fold the sub-block's scale nibble into the staged chunk here, once
        // the fetch has had the whole compute stage to land.
        const int ib32 = f_i3_ib32[u];
        const std::uint32_t qh = (f_i3_qh[u] >> (8 * (ib32 & 1))) & 0xFFU;
        const std::uint32_t scale_byte =
            (f_i3_sc[u] >> (8 * ((ib32 >> 1) & 1))) & 0xFFU;
        const std::uint32_t sc =
            ib32 % 2 == 0 ? (scale_byte & 0x0FU) : (scale_byte >> 4U);
        f_codes[u].w = qh | (sc << 8U);
      }
      if constexpr (kQ6) {
        // Codes are final bytes 0x60 + q (q = 0..63), which the signed magic
        // turns into q - 32; each segment's two 16-element halves have their
        // own scale.
        const int g = kb_commit & 7;
        const int half = g >> 2;
        const int sp = g & 3;
        const uint4 qh = f_q6_qh[u];
        const std::uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
        const uint4 sc = f_q6_sc[u];
        const std::uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(f_q6_d[u])));
#pragma unroll
        for (int kbl = 0; kbl < BK; ++kbl) {
          const int seg = sp + kbl;
          const uint4 src = kbl == 0 ? f_q6_lo[u] : f_q6_hi[u];
          const std::uint32_t qw[4] = {src.x, src.y, src.z, src.w};
          const unsigned nibble_shift = seg >= 2 ? 4U : 0U;
          std::uint32_t cw[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            cw[i] = 0x60606060U + ((qw[i] >> nibble_shift) & 0x0F0F0F0FU) +
                    (((qhw[i] >> (2 * seg)) & 0x03030303U) << 4U);
          }
          s_codes[swizzle(row, (2 * kbl) + f_c)] =
              make_uint4(cw[0], cw[1], cw[2], cw[3]);
          const int i0 = (half * 8) + (2 * seg);
          const auto scale_at = [&](int i) -> int {
            return static_cast<std::int8_t>((scw[i >> 2] >> (8 * (i & 3))) &
                                            0xFFU);
          };
          const float s0 =
              f_live[u] ? d * static_cast<float>(scale_at(i0)) : 0.F;
          const float s1 =
              f_live[u] ? d * static_cast<float>(scale_at(i0 + 1)) : 0.F;
          s_scale[(kbl * BM) + row] =
              __builtin_bit_cast(std::uint32_t, __floats2half2_rn(s0, s1));
        }
      } else if constexpr (kQ3) {
        // Codes are final per-element bytes here: 0x7C + q2 + 4*hmask_bit
        // (range 124..127), so the signed-magic conversion recovers q - 4.
        const uint4& qs = f_q3_q[u];
        const uint4& hm = f_q3_h[u];
        const std::uint32_t qw[4] = {qs.x, qs.y, qs.z, qs.w};
        const std::uint32_t hw[4] = {hm.x, hm.y, hm.z, hm.w};
        const int g = kb_commit & 7;
        const int half = g >> 2;
        const unsigned sp = static_cast<unsigned>(g & 3);
        const uint4 hdr = f_q3_hdr[u];
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(hdr.w & 0xFFFFu)));
        const auto byte_at = [hdr](int i) -> unsigned {
          const std::uint32_t wd = i < 4 ? hdr.x : (i < 8 ? hdr.y : hdr.z);
          return (wd >> (8 * (i & 3))) & 0xFFu;
        };
        const auto scv = [byte_at](int i) -> int {
          const unsigned low =
              i < 8 ? (byte_at(i) & 0xFu) : ((byte_at(i - 8) >> 4) & 0xFu);
          const unsigned hi = (byte_at(8 + (i & 3)) >> (2 * (i >> 2))) & 3u;
          return static_cast<int>(low | (hi << 4)) - 32;
        };
#pragma unroll
        for (int kbl = 0; kbl < BK; ++kbl) {
          const unsigned shift = 2u * (sp + kbl);
          const unsigned bit = static_cast<unsigned>((half << 2) + sp) + kbl;
          std::uint32_t cw[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            cw[i] = 0x7C7C7C7Cu + ((qw[i] >> shift) & 0x03030303u) +
                    (((hw[i] >> bit) & 0x01010101u) << 2);
          }
          s_codes[swizzle(row, (2 * kbl) + f_c)] =
              make_uint4(cw[0], cw[1], cw[2], cw[3]);
          const int i0 = (half * 8) + 2 * static_cast<int>(sp + kbl);
          const float s0 = f_live[u] ? d * static_cast<float>(scv(i0)) : 0.F;
          const float s1 =
              f_live[u] ? d * static_cast<float>(scv(i0 + 1)) : 0.F;
          s_scale[(kbl * BM) + row] =
              __builtin_bit_cast(std::uint32_t, __floats2half2_rn(s0, s1));
        }
      } else if constexpr (kQ8) {
        if constexpr (!kQ8R) {
          s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
          s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
          scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
        }
      } else if constexpr (!kNV) {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ8 || kQ6) {
      } else if constexpr (kNL) {
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else if constexpr (kNV) {
        const float lo = f_live[u] ? Nv4Scale(f_dm[u] & 0xFFU) : 0.0F;
        const float hi = f_live[u] ? Nv4Scale((f_dm[u] >> 8U) & 0xFFU) : 0.0F;
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(lo, hi));
      } else if constexpr (kXs) {
        const int ib32 = f_i3_ib32[u];
        const std::uint32_t ls =
            ((f_i3_sc[u] >> (8 * (ib32 / 2) + 4 * (ib32 & 1))) & 0x0FU) |
            (((f_i3_qh[u] >> (2 * ib32)) & 3U) << 4U);
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(f_dm[u])));
        scale_bias =
            f_live[u]
                ? __builtin_bit_cast(
                      std::uint32_t,
                      __floats2half2_rn(
                          d * static_cast<float>(static_cast<int>(ls) - 32),
                          0.0F))
                : 0U;
      } else if constexpr (kI2X) {
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(f_dm[u])));
        const float mult =
            (0.5F + static_cast<float>(f_codes[u].y >> 28U)) * 0.25F;
        scale_bias = f_live[u]
                         ? __builtin_bit_cast(std::uint32_t,
                                              __floats2half2_rn(d * mult, 0.0F))
                         : 0U;
      } else if constexpr (kI2S) {
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(f_dm[u])));
        const std::uint32_t sc = (f_codes[u].z >> 8U) & 0xFFU;
        const float lo = d * (0.5F + static_cast<float>(sc & 0x0FU)) * 0.25F;
        const float hi = d * (0.5F + static_cast<float>(sc >> 4U)) * 0.25F;
        scale_bias = f_live[u] ? __builtin_bit_cast(std::uint32_t,
                                                    __floats2half2_rn(lo, hi))
                               : 0U;
      } else if constexpr (kI3) {
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(f_dm[u])));
        const float mult =
            static_cast<float>(1 + 2 * ((f_codes[u].w >> 8U) & 0x0FU));
        scale_bias = f_live[u]
                         ? __builtin_bit_cast(std::uint32_t,
                                              __floats2half2_rn(d * mult, 0.0F))
                         : 0U;
      } else if constexpr (kQ5) {
        s_high[(f_c * BM) + row] = f_high[u];
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d = f_live[u] ? __low2float(dm) : 0.0F;
        const float mn = f_live[u] ? __high2float(dm) : 0.0F;
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d, mn));
      } else {
        const int sb32 = f_sb32[u];
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (!kQ3 && !kQ6 && !kNV && !kQ8R) {
        s_scale[(f_c * BM) + row] = scale_bias;
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_ok[i] ? a_data[i] : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  constexpr bool kTwoScale = kI2S || kQ3 || kQ6 || kNV;
  constexpr bool kSigned =
      kQ8 || kNL || kXs || kI3 || kI2X || kI2S || kQ3 || kQ6 || kNV;
  const __half2 magic = __floats2half2_rn(kSigned ? -1152.0F : -1024.0F,
                                          kSigned ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kQ8 && !kQ3 && !kQ6) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          if constexpr (kNV)
            raw[u][c] = cur_code[c];
          else
            raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        __half2 sb;
        if constexpr (kNV) {
          const std::uint32_t dmw = (cur_sc >> (16 * kb)) & 0xFFFFU;
          sb = __floats2half2_rn(d_live ? Nv4Scale(dmw & 0xFFU) : 0.0F,
                                 d_live ? Nv4Scale(dmw >> 8U) : 0.0F);
        } else if constexpr (kQ8R) {
          const std::uint32_t dw = (q_cur_sc >> (16 * kb)) & 0xFFFFU;
          sb = __builtin_bit_cast(__half2, d_live ? dw : 0U);
        } else {
          sb = __builtin_bit_cast(__half2, s_scale[(kb * BM) + row]);
        }
        const __half2 scale2 = __low2half2(sb);
        // IQ2_S and Q3_K carry one scale per 16 elements: (low, high).
        const __half2 scale_hi2 = kTwoScale ? __high2half2(sb) : scale2;
        const __half2 bias2 =
            kTwoScale ? __floats2half2_rn(0.0F, 0.0F) : __high2half2(sb);
        std::uint32_t nib[8];
        __half2 h[16];
        if constexpr (kQ3 || kQ6) {
          // Q3_K/Q6_K: commit_stage already produced final one-byte codes, so
          // the block's 32 elements are just its two staged 16-byte chunks.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i];
          }
        } else if constexpr (kI3) {
          const uint4 r = raw[u][kb];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            nib[g] = Iq3sBytes(r, g, s_grid);
          }
        } else if constexpr (kI2X) {
          const uint4 r = raw[u][kb];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            nib[g] = Iq2xxsBytes(r, g, s_grid);
          }
        } else if constexpr (kI2S) {
          const uint4 r = raw[u][kb];
#pragma unroll
          for (int g = 0; g < 8; ++g) {
            nib[g] = Iq2sBytes(r, g, s_grid);
          }
        } else if constexpr (kNV) {
          // Elements 0-7 / 8-15 are the low / high nibbles of bytes 0-7
          // (scale 0); 16-23 / 24-31 those of bytes 8-15 (scale 1).
          const uint4 r = raw[u][kb];
          nib[0] = Nv4Bytes(r.x & 0x0F0F0F0FU);
          nib[1] = Nv4Bytes(r.y & 0x0F0F0F0FU);
          nib[2] = Nv4Bytes((r.x >> 4U) & 0x0F0F0F0FU);
          nib[3] = Nv4Bytes((r.y >> 4U) & 0x0F0F0F0FU);
          nib[4] = Nv4Bytes(r.z & 0x0F0F0F0FU);
          nib[5] = Nv4Bytes(r.w & 0x0F0F0F0FU);
          nib[6] = Nv4Bytes((r.z >> 4U) & 0x0F0F0F0FU);
          nib[7] = Nv4Bytes((r.w >> 4U) & 0x0F0F0F0FU);
        } else if constexpr (kNL || kXs) {
          const uint4 r = raw[u][kb];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = Iq4NlBytes(words[i] & 0x0F0F0F0FU);
            nib[4 + i] = Iq4NlBytes((words[i] >> 4U) & 0x0F0F0F0FU);
          }
        } else if constexpr (kQ8) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out.
          const uint4 c0 = kQ8R ? q_cur[2 * kb] : s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 =
              kQ8R ? q_cur[(2 * kb) + 1] : s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i] ^ 0x80808080U;
          }
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes are chunk kb; elements 0-15 take
          // the low nibbles, 16-31 the high, plus bit j of the high-bit
          // word.
          const uint4 r = raw[u][kb];
          const std::uint32_t high = s_high[(kb * BM) + row];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(nib[i], magic,
                        (kTwoScale && i >= 4) ? scale_hi2 : scale2, bias2,
                        h[2 * i], h[2 * i + 1]);
        }
        __builtin_memcpy(&a_lo[u], &h[0], 32);
        __builtin_memcpy(&a_hi[u], &h[8], 32);
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8 || kQ3 || kQ6 || kNL || kXs ||
                                 kNV || kGrid || kKQuant) &&
                                BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8 || kQ3 || kQ6 || kNL || kXs ||
                                  kNV || kGrid || kKQuant) &&
                                 BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage(kb0);
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = t_local + j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < bucket_rows && r_block + r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
            // Preserve the separate projection epilogue's F32 evaluation
            // order before narrowing. Fast-math can otherwise regroup the
            // products and change an F16 rounding tie.
            __half values[2];
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              float gate_v = base[idx + v];
              float up_v = base[idx + v + 4 * plane];
              if constexpr (kSitu) {
                // Inkling's SiTU activation; swiglu_gate carries {beta, lb}
                const float es =
                    expert_scale != nullptr ? expert_scale[expert] : 1.0F;
                const float g = gate_v * es;
                const float u = up_v * es;
                const float beta = swiglu_gate[0];
                const float lb = swiglu_gate[1];
                values[v] = __float2half(beta * tanhf(g / beta) * SigmoidF(g) *
                                         lb * tanhf(u / lb));
                continue;
              }
              if constexpr (kSwigluClamp) {
                gate_v = fminf(gate_v, 10.0F);
                up_v = fminf(fmaxf(up_v, -10.0F), 10.0F);
              }
              float product = up_v * gate_v;
              asm volatile("" : "+v"(product));
              float value = product * SigmoidF(gate_v);
              asm volatile("" : "+v"(value));
              values[v] = __float2half(value * out_scale);
            }
            const auto offset = static_cast<std::size_t>(dst) * m + r_block + r;
            if (m % 2 == 0 && r_block + r + 1 < m_i) {
              *reinterpret_cast<__half2*>(out_half + offset) =
                  __halves2half2(values[0], values[1]);
            } else {
              out_half[offset] = values[0];
              if (r_block + r + 1 < m_i)
                out_half[offset + 1] = values[1];
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      constexpr int kRounds = 16 * BM / (256 * 2);
      float* scratch = reinterpret_cast<float*>(lds);
      // Destination rows for every (token tile, round), loaded together so
      // their latency overlaps instead of repeating behind each barrier.
      std::int32_t dsts[kTokTiles][kRounds];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int round = 0; round < kRounds; ++round) {
          const unsigned tr = ((round * 256 + tid) * 2) / BM;
          const unsigned t = t_local + j * 16 + tr;
          dsts[j][round] =
              t < unsigned(bucket_rows) ? rows_out[bucket_begin + t] : -1;
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < kRounds; ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned r = r_block + row;
          if (r < m) {
            const int dst = dsts[j][round];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              if (expert_scale != nullptr) {
                const float es = expert_scale[expert];
                v.x *= es;
                v.y *= es;
              }
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (expert_scale != nullptr)
              v *= expert_scale[expert];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
__global__ void RoutedPadBoundsKernel(std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ rows_token,
                                      std::int32_t* __restrict__ rows_slot,
                                      std::uint32_t n_experts, bool clear_counts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
  __syncthreads();
  // Scatter overwrites every occupied row. Only the padding can retain a
  // previous batch's assignments; clear it while the bucket bounds are hot.
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = pad_bounds[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
  if (clear_counts) {
    __syncthreads();
    for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x)
      counts[e] = 0;
  }
}

constexpr std::uint32_t kRoutedTileEmpty = 0x7FFFu << 16;

/// The four wide-chunk tile maps (gate/up big and small buckets, down big and
/// small buckets) built from the device counts: each expert contributes
/// ceil(count / rows) tiles in expert order, and the rest of every segment up
/// to its launch bound is padded with a tile past any bucket.
__global__ void RoutedBuildTilesKernel(const std::uint32_t* __restrict__ counts,
                                       std::int32_t* __restrict__ tiles,
                                       std::uint32_t n_experts,
                                       RoutedTileLayout layout) {
  __shared__ std::uint32_t start[kRoutedTileSegments][1024];
  __shared__ std::uint32_t total[kRoutedTileSegments];
  const auto member = [&](std::uint32_t seg, std::uint32_t c) {
    return seg == 0   ? c >= layout.gate_min
           : seg == 1 ? c < layout.gate_min
           : seg == 2 ? c >= layout.down_min
                      : c < layout.down_min;
  };
  for (std::uint32_t seg = 0; seg < kRoutedTileSegments; ++seg) {
    for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
      const std::uint32_t c = counts[e];
      start[seg][e] =
          member(seg, c) ? (c + layout.rows[seg] - 1) / layout.rows[seg] : 0u;
    }
  }
  __syncthreads();
  if (threadIdx.x < kRoutedTileSegments) {
    std::uint32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      const std::uint32_t n = start[threadIdx.x][e];
      start[threadIdx.x][e] = running;
      running += n;
    }
    total[threadIdx.x] = running;
  }
  __syncthreads();
  for (std::uint32_t seg = 0; seg < kRoutedTileSegments; ++seg) {
    std::int32_t* out = tiles + layout.offset[seg];
    for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
      const std::uint32_t c = counts[e];
      if (!member(seg, c))
        continue;
      const std::uint32_t n = (c + layout.rows[seg] - 1) / layout.rows[seg];
      for (std::uint32_t j = 0; j < n; ++j)
        out[start[seg][e] + j] = static_cast<std::int32_t>(e | (j << 16));
    }
    for (std::uint32_t i = total[seg] + threadIdx.x; i < layout.bound[seg];
         i += blockDim.x)
      out[i] = static_cast<std::int32_t>(kRoutedTileEmpty);
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k,
                                    std::uint32_t n_experts) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0 || e >= static_cast<std::int32_t>(n_experts)) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

// A decode batch's mixer in one launch (HcMixQ8Fused). Its five kernels,
// HcCombineKernel with Q8_1 rows, qfn_q8_hc_down_kernel, SiluScaleQ8Kernel,
// mul_mat_vec_q8 and HcMixEpilogueKernel<4>, each cost a replayed graph
// ~1.9 us of idle gap. Here every phase is a list of items the running
// blocks take from a counter, starting a phase once the previous one's
// done count is complete. Only a running block ever holds an item, so the
// launch neither needs co-resident blocks nor can deadlock behind other
// work, and the last block to exit zeroes every counter for the next
// launch or graph replay. Each item repeats its kernel's lane mapping,
// rounded products, FMA operands and reduction order.
constexpr std::uint32_t kFusedStreams = 4;
constexpr std::uint32_t kFusedWaves = kThreads / 32;
/// Geometries the launch accepts (hidden, rank): Flash-Next 2560 / 320 and
/// Qwen4 2048 / 256. The state is sized for the largest of each.
constexpr std::uint32_t kFusedMaxHidden = 2560;
constexpr std::uint32_t kFusedMaxRank = 320;
constexpr std::uint32_t kFusedMaxUnits = kFusedMaxHidden / 32;
constexpr std::uint32_t kFusedMaxParts = kFusedMaxHidden / kThreads;
constexpr std::uint32_t kFusedMaxTokens = 8;

struct HcFusedState {
  unsigned taken[3];  ///< items taken: combine rows, down tiles, mix units
  unsigned done[2];   ///< combine rows and down tiles finished
  unsigned exited;    ///< blocks finished
  unsigned parts[kFusedMaxParts];  ///< mix units finished per inject part
  float down[kFusedMaxTokens * kFusedMaxRank];  ///< down projection outputs
  /// Epilogue wave sums [t][o][unit], totalled per part of eight units.
  float dots[kFusedMaxTokens * kFusedStreams * kFusedMaxUnits];
};

/// The next item of a phase, for the whole block.
__device__ __forceinline__ unsigned FusedTake(unsigned* counter,
                                              unsigned* item) {
  __syncthreads();  // readers of the previous item
  if (threadIdx.x == 0) {
    *item = atomicAdd(counter, 1u);
  }
  __syncthreads();
  return *item;
}

/// Publishes the block's writes, then counts its item done.
__device__ __forceinline__ void FusedDone(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Waits for `count` done items, then reads their writes from L2.
__device__ __forceinline__ void FusedWait(unsigned* counter, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/// Zeroes a counter no other block of this launch uses any more.
__device__ __forceinline__ void FusedClear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

/// mmq's scatter_reduce_sum (the warp_reduce_sum<32> pairs and operands;
/// lane l finishes sum l >> (5 - levels)).
template<int kOffset, int kCount>
__device__ __forceinline__ void FusedScatterLevel(float* s, int lane) {
  const bool upper = (lane & kOffset) != 0;
#pragma unroll
  for (int i = 0; i < kCount / 2; ++i) {
    const float keep = upper ? s[kCount / 2 + i] : s[i];
    const float send = upper ? s[i] : s[kCount / 2 + i];
    s[i] = keep + XorLane(send, kOffset);
  }
}

constexpr int FusedScatterLevels(int n) {
  return n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3;
}

template<int kN>
__device__ __forceinline__ float FusedScatterSum(const float (&v)[kN],
                                                 int lane) {
  constexpr int kLevels = FusedScatterLevels(kN);
  float s[1 << kLevels];
#pragma unroll
  for (int j = 0; j < (1 << kLevels); ++j) {
    s[j] = j < kN ? v[j] : 0.0f;
  }
  if constexpr (kLevels == 3) {
    FusedScatterLevel<16, 8>(s, lane);
    FusedScatterLevel<8, 4>(s, lane);
    FusedScatterLevel<4, 2>(s, lane);
  } else if constexpr (kLevels == 2) {
    FusedScatterLevel<16, 4>(s, lane);
    FusedScatterLevel<8, 2>(s, lane);
    s[0] += XorLane(s[0], 4);
  } else {
    FusedScatterLevel<16, 2>(s, lane);
    s[0] += XorLane(s[0], 8);
    s[0] += XorLane(s[0], 4);
  }
  s[0] += XorLane(s[0], 2);
  s[0] += XorLane(s[0], 1);
  return s[0];
}

/// Two consecutive ints of a Q8 block's codes (get_int_b2/b4).
__device__ __forceinline__ void FusedCodes(const std::int8_t* qs, int i,
                                           int (&v)[2]) {
  __builtin_memcpy(v, qs + 4 * i, sizeof(v));
}

template<int kTokens, std::uint32_t kFusedHidden, std::uint32_t kFusedRank>
__launch_bounds__(kThreads) __global__
    void HcMixQ8FusedKernel(HcFusedMix a, HcFusedState* st) {
  constexpr std::uint32_t kFusedDim = kFusedStreams * kFusedHidden;
  constexpr std::uint32_t kFusedRankBlocks = kFusedRank / 32;
  constexpr std::uint32_t kFusedDimBlocks = kFusedDim / 32;
  constexpr std::uint32_t kFusedDownTiles = kFusedRank / kFusedWaves;
  constexpr std::uint32_t kFusedUnits = kFusedHidden / 32;
  constexpr std::uint32_t kFusedParts = kFusedHidden / kThreads;
  __shared__ float shared[32];
  __shared__ unsigned item;
  __shared__ unsigned last;
  __shared__ Q8_1Block lo_s[kTokens * kFusedRankBlocks];
  __shared__ float gate_s[kTokens][kFusedStreams][32];
  const auto* down = static_cast<const Q8_0Block*>(a.down);
  const auto* up = static_cast<const Q8_0Block*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // HcCombineKernel, grid (t, s), for rows of up to kHeld * kThreads.
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t streams = a.streams;
    const std::uint32_t t = u / kFusedStreams;
    const std::uint32_t s = u % kFusedStreams;
    const float* parts =
        a.inject + (static_cast<std::size_t>(t) * streams + s) * a.inject_parts;
    const std::size_t base =
        (static_cast<std::size_t>(t) * streams + s) * hidden;
    float* dst = a.res + base;
    const float* src = a.block_out + static_cast<std::size_t>(t) * hidden;
    const float* g = a.gamma + static_cast<std::size_t>(s) * hidden;
    constexpr std::uint32_t kHeld = 10;
    const InjectParts inject_sum(parts, a.inject_parts);
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = src[k];
      gv[c] = g[k];
    }
    const float w =
        2.0f * SigmoidF(inject_sum.Sum() / static_cast<float>(streams));
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(hidden) + a.eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      if (i < hidden) {
        const float v = r[c] * scale * gv[c];
        a.xn[base + i] = v;
        QuantizeQ8_1Lane(v, a.xn_q8, base + i);
      }
    }
    FusedDone(&st->done[0]);
  }

  // qfn_q8_hc_down_kernel<kTokens>: one row per wave, two iterations of
  // loads ahead, the MMVQ products and FMA chain.
  for (unsigned tile;
       (tile = FusedTake(&st->taken[1], &item)) < kFusedDownTiles;) {
    FusedWait(&st->done[0], kRows);
    constexpr int kPrefetch = 2;
    const unsigned row = tile * kFusedWaves + wave;
    const auto* input = static_cast<const Q8_1Block*>(a.xn_q8);
    const int part = (lane & 3) * 2;
    float sum[kTokens] = {};
    for (int first = lane / 4; first < static_cast<int>(kFusedDimBlocks);
         first += 8 * kPrefetch) {
      int v[kPrefetch][2], u[kPrefetch][kTokens][2];
      __half dw[kPrefetch], dx[kPrefetch][kTokens];
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
        const int kb = first + 8 * j;
        const Q8_0Block& wb = down[row * kFusedDimBlocks + kb];
        dw[j] = wb.d;
        FusedCodes(wb.qs, part, v[j]);
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          const Q8_1Block& x = input[t * kFusedDimBlocks + kb];
          dx[j][t] = __low2half(x.ds);
          FusedCodes(x.qs, part, u[j][t]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < kPrefetch; ++j) {
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot = __builtin_amdgcn_sudot4(true, v[j][0], true, u[j][t][0], 0,
                                            false);
          dot = __builtin_amdgcn_sudot4(true, v[j][1], true, u[j][t][1], dot,
                                        false);
          if constexpr (kTokens == 1) {
            const float scale =
                __fmul_rn(__half2float(dw[j]), __half2float(dx[j][t]));
            const float product = __fmul_rn(scale, static_cast<float>(dot));
            sum[t] = __fadd_rn(sum[t], product);
          } else {
            const float product =
                __fmul_rn(__half2float(dw[j]), static_cast<float>(dot));
            sum[t] = __fmaf_rn(__half2float(dx[j][t]), product, sum[t]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      sum[t] = WaveSum(sum[t]);
      if (lane == 0) {
        st->down[t * kFusedRank + row] = sum[t];
      }
    }
    FusedDone(&st->done[1]);
  }

  // SiluScaleQ8Kernel into LDS (and, for the first unit, the F32 and Q8_1
  // rows), then mul_mat_vec_q8 over the unit's 4 x 32 up rows and the
  // unit's HcMixEpilogueKernel<4> wave. Once the combine is done, a unit
  // loads its first weights, inject weights and norm while the down tiles
  // run (not before: the combine's few reads would queue behind them).
  constexpr int kAhead = kTokens <= 4 ? 16 : 8;
  bool lo_ready = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    // Four lanes per Q8 block; lanes 0-7 also take the row's last two.
    const int kb0 = lane / 4;
    const int kqs = (lane % 4) * 2;
    // The reference kernel's second pass covers blocks 8 and up, if any.
    static_assert(kFusedRankBlocks == 8 || kFusedRankBlocks == 10);
    const bool second = kFusedRankBlocks > 8 && lane < 8;
    const int kb1 = second ? kb0 + 8 : kb0;
    const unsigned s = wave / 2;
    const unsigned e0 = (wave % 2) * 16;
    const Q8_0Block* rows =
        up +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks;
    int v0[kAhead][2], v1[kAhead][2];
    __half w0[kAhead], w1[kAhead];
    const auto load = [&](int r0) {
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        const Q8_0Block* wr = rows + (r0 + r) * kFusedRankBlocks;
        FusedCodes(wr[kb0].qs, kqs, v0[r]);
        FusedCodes(wr[kb1].qs, kqs, v1[r]);
        w0[r] = wr[kb0].d;
        w1[r] = wr[kb1].d;
      }
    };
    FusedWait(&st->done[0], kRows);
    load(0);
    // The epilogue's operands: wave t's norm and inject weights.
    const std::uint32_t hidden = a.hidden;
    const std::uint32_t i = unit * 32 + lane;
    float v[kFusedStreams];
    float wv[kFusedStreams][kFusedStreams];
    if (wave < kTokens) {
      const float* x = a.xn + static_cast<std::size_t>(wave) * kFusedDim;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        v[q] = x[static_cast<std::size_t>(q) * hidden + i];
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          wv[o][q] = a.inject_w != nullptr
                         ? a.inject_w[o * kFusedDim +
                                      static_cast<std::size_t>(q) * hidden + i]
                         : 0.0f;
        }
      }
    }
    if (!lo_ready) {
      FusedWait(&st->done[1], kFusedDownTiles);
      // Whole 32-lane groups, which stay within a 320-wide row.
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(st->down[k] * a.scale);
        QuantizeQ8_1Lane(lo, lo_s, k);
        if (unit == 0) {
          a.lo[k] = lo;
          QuantizeQ8_1Lane(lo, a.lo_q8,
                           (k / kFusedRank) * a.lo_q8_cols + k % kFusedRank);
        }
      }
      __syncthreads();
      lo_ready = true;
    }
    int u0[kTokens][2], u1[kTokens][2];
    float d10[kTokens], d11[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      const Q8_1Block& x0 = lo_s[t * kFusedRankBlocks + kb0];
      const Q8_1Block& x1 = lo_s[t * kFusedRankBlocks + kb1];
      FusedCodes(x0.qs, kqs, u0[t]);
      FusedCodes(x1.qs, kqs, u1[t]);
      d10[t] = __low2float(x0.ds);
      d11[t] = __low2float(x1.ds);
    }
    const float zero = Materialize(0.0f);
#pragma unroll
    for (int r0 = 0; r0 < 16; r0 += kAhead) {
      if (r0 != 0) {
        load(r0);
      }
#pragma unroll
      for (int r = 0; r < kAhead; ++r) {
        float sum[kTokens];
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
          int dot =
              __builtin_amdgcn_sudot4(true, v0[r][0], true, u0[t][0], 0, false);
          dot = __builtin_amdgcn_sudot4(true, v0[r][1], true, u0[t][1], dot,
                                        false);
          sum[t] =
              __fmaf_rn(__fmul_rn(__half2float(w0[r]), static_cast<float>(dot)),
                        d10[t], zero);
          if (second) {
            dot = __builtin_amdgcn_sudot4(true, v1[r][0], true, u1[t][0], 0,
                                          false);
            dot = __builtin_amdgcn_sudot4(true, v1[r][1], true, u1[t][1], dot,
                                          false);
            sum[t] = __fmaf_rn(
                __fmul_rn(__half2float(w1[r]), static_cast<float>(dot)), d11[t],
                sum[t]);
          }
        }
        if constexpr (kTokens == 1) {
          const float value = WaveSum(sum[0]);
          if (lane == 0) {
            gate_s[0][s][e0 + r0 + r] = value;
          }
        } else {
          constexpr int kShift = 5 - FusedScatterLevels(kTokens);
          const float value = FusedScatterSum(sum, lane);
          const int t = lane >> kShift;
          if ((lane & ((1 << kShift) - 1)) == 0 && t < kTokens) {
            gate_s[t][s][e0 + r0 + r] = value;
          }
        }
      }
    }
    __syncthreads();
    if (wave < kTokens) {
      const std::uint32_t t = wave;
      float gv[kFusedStreams];
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        gv[q] = gate_s[t][q][lane];
      }
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        acc = Materialize(acc + v[q] * SigmoidF(gv[q]));
      }
      const float out = acc / static_cast<float>(kFusedStreams);
      a.mixed[static_cast<std::size_t>(t) * hidden + i] = out;
      if (a.mixed_q8 != nullptr) {
        QuantizeQ8_1Lane(out, a.mixed_q8,
                         static_cast<std::size_t>(t) * hidden + i);
      }
      if (a.inject_w != nullptr) {
#pragma unroll
        for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
            dot = Materialize(dot + wv[o][q] * v[q]);
          }
          dot = WaveSum(dot);
          if (lane == 0) {
            st->dots[(t * kFusedStreams + o) * kFusedUnits + unit] = dot;
          }
        }
      }
    }
    if (a.inject_w == nullptr) {
      continue;
    }
    // The part's last unit totals its eight waves in order, as the
    // epilogue block's thread per logit does.
    const unsigned p = unit / kFusedWaves;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last =
          __hip_atomic_fetch_add(&st->parts[p], 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT) == kFusedWaves - 1;
    }
    __syncthreads();
    if (last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (threadIdx.x < kRows) {
        const float* dots =
            st->dots + threadIdx.x * kFusedUnits + p * kFusedWaves;
        float total = Materialize(0.0f);
        for (std::uint32_t q = 0; q < kFusedWaves; ++q) {
          total = Materialize(total + dots[q]);
        }
        a.inject_out[threadIdx.x * kFusedParts + p] = total;
      }
      if (threadIdx.x == 0) {
        FusedClear(&st->parts[p]);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) {
      FusedClear(&counter);
    }
    for (unsigned& counter : st->done) {
      FusedClear(&counter);
    }
    FusedClear(&st->exited);
  }
}

}  // namespace

void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(EmbedKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     table, type, tokens, res, hidden, streams);
}

void ConvertQ6KToQ8(const void* src, void* dst, std::size_t n_elements,
                    hipStream_t stream) {
  constexpr std::uint32_t kWavesPerBlock = 8;
  const std::size_t n_blocks = n_elements / 32;
  const std::size_t grid = (n_blocks + kWavesPerBlock - 1) / kWavesPerBlock;
  hipLaunchKernelGGL(Q6KToQ8Kernel, dim3(static_cast<unsigned>(grid)),
                     dim3(kWavesPerBlock * 32), 0, stream, src, dst, n_blocks);
}

void RmsNormRows(const float* x, const float* gamma, float* out,
                 std::uint32_t n_rows, std::uint32_t dim, std::uint32_t groups,
                 float eps, hipStream_t stream) {
  // Every (row, group) pair is one block; the kernel recovers the group
  // from the block index to pick its gamma slice.
  const std::uint32_t group_dim = dim / groups;
  // Hidden (2560) and HC (10240) rows: every load in flight before the sum.
  if (group_dim == 10 * kThreads) {
    hipLaunchKernelGGL(RmsNormCachedKernel<10>, dim3(n_rows * groups),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps);
    return;
  }
  if (group_dim == 40 * kThreads) {
    hipLaunchKernelGGL(RmsNormCachedKernel<40>, dim3(n_rows * groups),
                       dim3(kThreads), 0, stream, x, gamma, out, group_dim,
                       groups, eps);
    return;
  }
  hipLaunchKernelGGL(RmsNormKernel, dim3(n_rows * groups), dim3(kThreads), 0,
                     stream, x, gamma, out, group_dim, groups, eps);
}

std::uint32_t HcInjectParts(std::uint32_t hidden) {
  return Blocks(hidden);
}

std::uint32_t HcInjectPartsVec4(std::uint32_t hidden) {
  return Blocks((hidden + 3) / 4);
}

void HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8) {
  if (hidden % 32 != 0) {
    mixed_q8 = nullptr;
  }
  if (streams == 4) {
    hipLaunchKernelGGL(HcMixEpilogueKernel<4>, dim3(n_tokens, Blocks(hidden)),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       inject, hidden, streams, mixed_q8);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueKernel<0>, dim3(n_tokens, Blocks(hidden)),
                     dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                     inject, hidden, streams, mixed_q8);
}

void HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream) {
  if (streams != 4 || hidden % 4 != 0) {
    HcMixEpilogue(xn, gate, inject_w, mixed, inject, n_tokens, hidden, streams,
                  stream);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<float>,
                     dim3(n_tokens, HcInjectPartsVec4(hidden)), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
}

void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream) {
  if (hidden % 32 == 0) {
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<>),
                       dim3(HcInjectPartsVec4(hidden), n_tokens),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       mixed_half, mixed_q8, inject, hidden);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<__half>,
                     dim3(n_tokens, HcInjectPartsVec4(hidden)), dim3(kThreads),
                     0, stream, xn, gate, inject_w, mixed, inject, hidden);
  if (mixed_half != nullptr) {
    NarrowActivations(
        mixed, mixed_half, false, static_cast<std::size_t>(n_tokens) * hidden,
        static_cast<std::size_t>(n_tokens) * hidden, "kernels.hip.cpp:4379",
        "hc-epilogue", "mixed", n_tokens, hidden, stream);
  }
  if (mixed_q8 != nullptr) {
    QuantizeQ8Tiled(mixed, mixed_q8, n_tokens, hidden, stream);
  }
}

void HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode) {
  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (!decode && n_tokens >= 16 && streams == 4 && hidden % 128 == 0 &&
      hidden <= 2560) {
    hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(n_tokens),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, eps);
    return;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     nullptr);
}

bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream) {
  if (gamma == nullptr || hidden % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8);
  return true;
}

std::size_t HcMixQ8FusedStateBytes() {
  return sizeof(HcFusedState);
}

template<int kTokens, std::uint32_t kHidden, std::uint32_t kRank>
static void LaunchHcMixQ8Fused(const HcFusedMix& mix, HcFusedState* state,
                               std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    // A block per down tile and mix unit, so every unit can load its
    // weights early; the first blocks take the combine rows before units.
    constexpr auto kernel = HcMixQ8FusedKernel<kTokens, kHidden, kRank>;
    hipLaunchKernelGGL(kernel, dim3(kRank / kFusedWaves + kHidden / 32),
                       dim3(kThreads), 0, stream, mix, state);
  } else if constexpr (kTokens < static_cast<int>(kFusedMaxTokens)) {
    LaunchHcMixQ8Fused<kTokens + 1, kHidden, kRank>(mix, state, n_tokens,
                                                    stream);
  }
}

bool HcMixQ8Fused(void* state, const HcFusedMix& mix, std::uint32_t n_tokens,
                  hipStream_t stream) {
  if (state == nullptr || n_tokens == 0 || n_tokens > kFusedMaxTokens ||
      !((mix.hidden == 2560 && mix.rank == 320) ||
        (mix.hidden == 2048 && mix.rank == 256)) ||
      mix.streams != kFusedStreams || mix.gamma == nullptr ||
      mix.lo_q8_cols < mix.rank || mix.lo_q8_cols % 32 != 0 ||
      (mix.inject_w != nullptr && mix.inject_out == nullptr)) {
    return false;
  }
  auto* st = static_cast<HcFusedState*>(state);
  if (mix.hidden == 2560) {
    LaunchHcMixQ8Fused<1, 2560, 320>(mix, st, n_tokens, stream);
  } else {
    LaunchHcMixQ8Fused<1, 2048, 256>(mix, st, n_tokens, stream);
  }
  return true;
}

bool HcCombineMoeF16(void* res, const __half* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     bool res_half, const float* inject_w, float* inject_out) {
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (gamma != nullptr && xn_q8 == nullptr)) {
    return false;
  }
  if (res_half) {
    const auto launch = [&](auto combine) {
      hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream,
                         static_cast<__half*>(res), expert_out, weights,
                         shared_out, gate, gate_stride, used, inject,
                         inject_parts, gamma, xn, xn_q8, hidden, eps, inject_w,
                         inject_out);
    };
    const bool two = hidden <= 2 * 4 * kThreads;
    if (gamma != nullptr) {
      if (two && used == 8)
        launch(HcCombineMoeF16Kernel<__half, true, 2, true>);
      else if (two)
        launch(HcCombineMoeF16Kernel<__half, true, 2>);
      else
        launch(HcCombineMoeF16Kernel<__half, true, 3>);
    } else {
      if (two)
        launch(HcCombineMoeF16Kernel<__half, false, 2>);
      else
        launch(HcCombineMoeF16Kernel<__half, false, 3>);
    }
    return true;
  }
  const auto launch = [&](auto combine) {
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream,
                       static_cast<float*>(res), expert_out, weights,
                       shared_out, gate, gate_stride, used, inject,
                       inject_parts, gamma, xn, xn_q8, hidden, eps, inject_w,
                       inject_out);
  };
  const bool two = hidden <= 2 * 4 * kThreads;
  if (gamma != nullptr) {
    if (two)
      launch(HcCombineMoeF16Kernel<float, true, 2>);
    else
      launch(HcCombineMoeF16Kernel<float, true, 3>);
  } else {
    if (two)
      launch(HcCombineMoeF16Kernel<float, false, 2>);
    else
      launch(HcCombineMoeF16Kernel<float, false, 3>);
  }
  return true;
}

namespace {
__global__ void ResToHalfKernel(const float* __restrict__ src,
                                __half* __restrict__ dst, std::size_t groups) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g < groups) {
    StoreResRow(dst + g * 4, LoadResRow(src + g * 4));
  }
}
__global__ void ResToFloatKernel(const __half* __restrict__ src,
                                 float* __restrict__ dst, std::size_t groups) {
  const std::size_t g =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g < groups) {
    StoreResRow(dst + g * 4, LoadResRow(src + g * 4));
  }
}

template<typename Src>
__device__ __forceinline__ float MeanStreamValue(Src value);
template<>
__device__ __forceinline__ float MeanStreamValue<float>(float value) {
  return value;
}
template<>
__device__ __forceinline__ float MeanStreamValue<__half>(__half value) {
  return __half2float(value);
}

template<typename Src>
__global__ void MeanStreamsKernel(const Src* __restrict__ src,
                                  float* __restrict__ dst, std::size_t elements,
                                  std::uint32_t hidden, std::uint32_t streams,
                                  std::size_t dst_stride) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) {
    return;
  }
  const std::size_t row = index / hidden;
  const std::uint32_t column = static_cast<std::uint32_t>(index % hidden);
  float sum = 0.0F;
  for (std::uint32_t stream = 0; stream < streams; ++stream) {
    sum +=
        MeanStreamValue<Src>(src[(row * streams + stream) * hidden + column]);
  }
  dst[row * dst_stride + column] = sum / static_cast<float>(streams);
}
}  // namespace

void ResidualToHalf(const float* src, __half* dst, std::size_t count,
                    hipStream_t stream) {
  const std::size_t groups = count / 4;
  hipLaunchKernelGGL(ResToHalfKernel, dim3((groups + kThreads - 1) / kThreads),
                     dim3(kThreads), 0, stream, src, dst, groups);
}

void ResidualToFloat(const __half* src, float* dst, std::size_t count,
                     hipStream_t stream) {
  const std::size_t groups = count / 4;
  hipLaunchKernelGGL(ResToFloatKernel, dim3((groups + kThreads - 1) / kThreads),
                     dim3(kThreads), 0, stream, src, dst, groups);
}

void MeanStreams(const void* src, float* dst, std::uint32_t rows,
                 std::uint32_t hidden, std::uint32_t streams,
                 std::size_t dst_stride, bool src_half, hipStream_t stream) {
  const std::size_t elements = static_cast<std::size_t>(rows) * hidden;
  if (elements == 0) {
    return;
  }
  const auto grid = dim3((elements + kThreads - 1) / kThreads);
  if (src_half) {
    hipLaunchKernelGGL(MeanStreamsKernel<__half>, grid, dim3(kThreads), 0,
                       stream, static_cast<const __half*>(src), dst, elements,
                       hidden, streams, dst_stride);
  } else {
    hipLaunchKernelGGL(MeanStreamsKernel<float>, grid, dim3(kThreads), 0,
                       stream, static_cast<const float*>(src), dst, elements,
                       hidden, streams, dst_stride);
  }
}

void HcCombineF16(void* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  bool res_half, const float* inject_w, float* inject_out) {
  // F16 prefill keeps the same reduction even for a one-token tail.
  if (streams == 4 && hidden % 128 == 0 && hidden <= 2560) {
    if (res_half) {
      hipLaunchKernelGGL((HcCombineVec4Kernel<__half, __half>), dim3(n_tokens),
                         dim3(kThreads), 0, stream, static_cast<__half*>(res),
                         block_out, inject, inject_parts, gamma, xn, xn_q8,
                         hidden, eps, inject_w, inject_out);
      return;
    }
    hipLaunchKernelGGL((HcCombineVec4Kernel<__half, float>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, static_cast<float*>(res),
                       block_out, inject, inject_parts, gamma, xn, xn_q8,
                       hidden, eps, inject_w, inject_out);
    return;
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, static_cast<float*>(res),
                     block_out, inject, inject_parts, gamma, xn, xn_q8, hidden,
                     streams, eps, nullptr);
}

void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SiluScaleKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count);
}

bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream) {
  if (k == 0 || k % 32 != 0 || k_padded < k || k_padded % 32 != 0) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(rows) * k;
  hipLaunchKernelGGL(SiluScaleQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count, k, k_padded, x_q8);
  return true;
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  hipLaunchKernelGGL(SwigluKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, gate, up, count);
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfKernel, dim3(Blocks((count + 3) / 4)),
                     dim3(kThreads), 0, stream, gate, up, out, count);
}

bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream) {
  if (k % 32 != 0) {
    return false;
  }
  const std::size_t chunks = n_rows * (k / 4);
  hipLaunchKernelGGL(SwigluQ8Kernel, dim3(Blocks(chunks)), dim3(kThreads), 0,
                     stream, gate, up, out_q8, n_rows, k);
  return true;
}

void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(SigmoidMulKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count);
}

namespace {
/// Fixed-capacity registry of device buffers: weights, executor scratch and
/// session state. Freed buffers are forgotten so a reused address cannot be
/// attributed to a stale owner.
constexpr std::size_t kMaxRecords = 8192;
AllocationRecord g_records[kMaxRecords];
std::size_t g_record_count = 0;
std::mutex g_records_mutex;
thread_local std::size_t g_guard_tokens = 0;

/// Freed ranges, kept as tombstones. A copy that lands on one is a use-after-
/// free: the guard has no other way to see a stale pointer, because the live
/// registry no longer covers the range.
constexpr std::size_t kMaxTombstones = 4096;
constexpr std::size_t kTombstoneNameMax = 48;
struct Tombstone {
  char name[kTombstoneNameMax];
  std::uintptr_t base;
  std::size_t bytes;
  const char* free_site;
};
Tombstone g_tombstones[kMaxTombstones];
std::size_t g_tombstone_count = 0;

/// Memcpy nodes recorded from captured graphs. A graph keeps the pointers it
/// captured, so freeing a buffer it names leaves a replay that faults long
/// after the free.
constexpr std::size_t kMaxGraphNodes = 16384;
struct GraphMemcpyNode {
  std::uint64_t key;
  std::uintptr_t dst;
  std::uintptr_t src;
  std::size_t bytes;
};
GraphMemcpyNode g_graph_nodes[kMaxGraphNodes];
std::size_t g_graph_node_count = 0;

/// Logs the graph-node cross-reference. On with GUFO_GRAPH_LOG=1, because a
/// busy free path can name the same graph many times.
bool g_graph_free_log = [] {
  const char* a = std::getenv("GUFO_GRAPH_LOG");
  const char* b = std::getenv("GUFO_GRAPH_FREE_LOG");
  const bool on_a = a != nullptr && a[0] == '1';
  const bool on_b = b != nullptr && b[0] == '1';
  return on_a || on_b;
}();

bool Overlaps(std::uintptr_t a, std::size_t ab, std::uintptr_t b,
              std::size_t bb) noexcept {
  return ab != 0 && bb != 0 && a < b + bb && b < a + ab;
}

void CopyName(char* out, std::string_view name) noexcept {
  const std::size_t n = std::min(name.size(), kTombstoneNameMax - 1);
  std::memcpy(out, name.data(), n);
  out[n] = '\0';
}

/// True when `base` is still a live pinned host allocation. Host address
/// ranges are recycled by ordinary allocations the registry never sees (a
/// restored snapshot payload, say), so a freed host range must not become a
/// tombstone: the next copy from a valid pageable buffer would read as a
/// use-after-free and abort the process.
bool IsPinnedHost(std::uintptr_t base) noexcept {
  hipPointerAttribute_t attributes{};
  if (hipPointerGetAttributes(
          &attributes, reinterpret_cast<const void*>(base)) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return attributes.type == hipMemoryTypeHost;
}

/// Caller holds g_records_mutex.
void NoteFreedRangeLocked(const AllocationRecord& record,
                          const char* free_site) {
  // Ring buffer: the guard is a diagnostic, and a long session would otherwise
  // grow it without bound.
  Tombstone& t = g_tombstones[g_tombstone_count % kMaxTombstones];
  ++g_tombstone_count;
  CopyName(t.name, record.name);
  t.base = IsPinnedHost(record.base) ? 0 : record.base;
  t.bytes = record.bytes;
  t.free_site = free_site != nullptr ? free_site : "";
  if (!g_graph_free_log)
    return;
  // Any live graph naming this range will replay the copy into freed memory.
  for (std::size_t i = 0; i < g_graph_node_count; ++i) {
    const auto& n = g_graph_nodes[i];
    const bool dst = Overlaps(n.dst, n.bytes, record.base, record.bytes);
    const bool src = Overlaps(n.src, n.bytes, record.base, record.bytes);
    if (!dst && !src)
      continue;
    std::fprintf(stderr,
                 "graph node still references freed buffer\n  owner : %s\n"
                 "  free  : %s\n  graph : key=0x%llx %s [0x%llx,+%zu)\n"
                 "  copy  : dst=[0x%llx,+%zu) src=[0x%llx,+%zu)\n",
                 t.name, t.free_site, static_cast<unsigned long long>(n.key),
                 dst ? "dst" : "src", static_cast<unsigned long long>(n.dst),
                 n.bytes, static_cast<unsigned long long>(n.dst), n.bytes,
                 static_cast<unsigned long long>(n.src), n.bytes);
  }
}
/// Number of live tombstone slots: the scan bound must follow the ring.
std::size_t TombstoneCount() noexcept {
  return g_tombstone_count < kMaxTombstones ? g_tombstone_count
                                            : kMaxTombstones;
}
}  // namespace

void RecordAllocation(std::string_view name, const void* base,
                      std::size_t bytes) {
  const std::lock_guard lock(g_records_mutex);
  if (g_record_count >= kMaxRecords || base == nullptr) {
    return;
  }
  const auto addr = reinterpret_cast<std::uintptr_t>(base);
  // The allocator recycles addresses, so a live record reclaims the range from
  // any tombstone that still covers it. Without this, reusing a freed address
  // would make every later copy into it look like a use-after-free. A zero base
  // marks a retired slot; hipMalloc never returns one.
  for (std::size_t i = 0; i < TombstoneCount(); ++i) {
    auto& t = g_tombstones[i];
    if (t.base != 0 && Overlaps(addr, bytes, t.base, t.bytes))
      t.base = 0;
  }
  g_records[g_record_count++] = {name, addr, bytes};
}

void ForgetAllocation(const void* base, const char* free_site) {
  const std::lock_guard lock(g_records_mutex);
  const auto addr = reinterpret_cast<std::uintptr_t>(base);
  for (std::size_t i = 0; i < g_record_count;) {
    if (g_records[i].base == addr) {
      NoteFreedRangeLocked(g_records[i], free_site);
      g_records[i] = g_records[--g_record_count];
    } else {
      ++i;
    }
  }
}

void RecordGraphMemcpyNodes(std::uint64_t key, hipGraph_t graph) {
  if (graph == nullptr)
    return;
  std::size_t node_count = 0;
  if (hipGraphGetNodes(graph, nullptr, &node_count) != hipSuccess ||
      node_count == 0) {
    return;
  }
  std::vector<hipGraphNode_t> nodes(node_count);
  if (hipGraphGetNodes(graph, nodes.data(), &node_count) != hipSuccess) {
    return;
  }
  const std::lock_guard lock(g_records_mutex);
  for (std::size_t i = 0; i < node_count; ++i) {
    hipGraphNodeType type{};
    if (hipGraphNodeGetType(nodes[i], &type) != hipSuccess ||
        type != hipGraphNodeTypeMemcpy) {
      continue;
    }
    hipMemcpy3DParms params{};
    if (hipGraphMemcpyNodeGetParams(nodes[i], &params) != hipSuccess)
      continue;
    if (g_graph_node_count >= kMaxGraphNodes)
      break;
    auto& n = g_graph_nodes[g_graph_node_count++];
    n.key = key;
    n.dst = reinterpret_cast<std::uintptr_t>(params.dstPtr.ptr);
    n.src = reinterpret_cast<std::uintptr_t>(params.srcPtr.ptr);
    // A graph memcpy node carries a 3D extent; the guard measures a linear
    // range, so the element count is the product.
    const std::size_t depth =
        params.extent.depth != 0 ? params.extent.depth : 1;
    n.bytes = static_cast<std::size_t>(params.extent.width) *
              static_cast<std::size_t>(params.extent.height) * depth;
  }
}

void ForgetGraphMemcpyNodes(std::uint64_t key) {
  const std::lock_guard lock(g_records_mutex);
  for (std::size_t i = 0; i < g_graph_node_count;) {
    if (g_graph_nodes[i].key == key) {
      g_graph_nodes[i] = g_graph_nodes[--g_graph_node_count];
    } else {
      ++i;
    }
  }
}

void SetGuardTokens(std::size_t tokens) {
  g_guard_tokens = tokens;
}

void CheckDeviceRange(const char* site, const char* role, const void* p,
                      std::size_t bytes) {
  if (p == nullptr) {
    // A null with a real extent is always a bug, and the driver reports it as
    // an aperture violation in copyBuffer with no pointer to blame. A buffer
    // that was freed and left nulled reads exactly like this.
    if (bytes == 0)
      return;
    std::fprintf(stderr,
                 "device copy with a null pointer\n  site   : %s\n  role   : "
                 "%s\n  bytes  : %zu\n  tokens : %zu\n",
                 site, role, bytes, g_guard_tokens);
    std::fflush(stderr);
    std::abort();
  }
  if (bytes == 0) {
    return;
  }
  // Half-open ranges: buffers are contiguous, so a copy that starts where the
  // previous buffer ends belongs to the next one, not the previous.
  const auto addr = reinterpret_cast<std::uintptr_t>(p);
  std::string_view owner;
  std::size_t offset = 0;
  std::size_t size = 0;
  {
    const std::lock_guard lock(g_records_mutex);
    // A tombstone hit is a use-after-free and outranks a bounds report: the
    // range is gone, so the owning live record cannot describe it.
    for (std::size_t i = 0; i < TombstoneCount(); ++i) {
      const auto& t = g_tombstones[i];
      if (t.base == 0 || !Overlaps(addr, bytes, t.base, t.bytes))
        continue;
      std::fprintf(
          stderr,
          "device copy touches freed buffer\n  site   : %s\n"
          "  role   : %s\n  owner  : %s\n  free   : %s\n"
          "  offset : %lld  bytes : %zu  owner size : %zu\n"
          "  tokens : %zu\n",
          site, role, t.name, t.free_site,
          static_cast<long long>(static_cast<std::int64_t>(addr - t.base)),
          bytes, t.bytes, g_guard_tokens);
      std::fflush(stderr);
      std::abort();
    }
    for (std::size_t i = 0; i < g_record_count; ++i) {
      const auto& r = g_records[i];
      if (addr < r.base || addr >= r.base + r.bytes) {
        continue;
      }
      if (owner.data() == nullptr || r.bytes < size) {
        owner = r.name;
        offset = static_cast<std::size_t>(addr - r.base);
        size = r.bytes;
      }
    }
  }
  if (owner.data() == nullptr || offset + bytes <= size) {
    return;
  }
  std::fprintf(stderr,
               "device copy out of bounds\n  site   : %s\n  role   : %s\n"
               "  owner  : %.*s\n  offset : %zu  bytes : %zu  owner size : "
               "%zu\n  tokens : %zu\n",
               site, role, static_cast<int>(owner.size()), owner.data(), offset,
               bytes, size, g_guard_tokens);
  std::fflush(stderr);
  std::abort();
}

hipError_t GuardedMemcpy(const char* site, void* dst, const void* src,
                         std::size_t bytes, hipMemcpyKind kind) {
  CheckDeviceRange(site, "dst", dst, bytes);
  CheckDeviceRange(site, "src", src, bytes);
  return hipMemcpy(dst, src, bytes, kind);
}

hipError_t GuardedMemcpyAsync(const char* site, void* dst, const void* src,
                              std::size_t bytes, hipMemcpyKind kind,
                              hipStream_t stream) {
  CheckDeviceRange(site, "dst", dst, bytes);
  CheckDeviceRange(site, "src", src, bytes);
  return hipMemcpyAsync(dst, src, bytes, kind, stream);
}

hipError_t GuardedMemcpy2D(const char* site, void* dst, std::size_t dpitch,
                           const void* src, std::size_t spitch,
                           std::size_t width, std::size_t height,
                           hipMemcpyKind kind) {
  if (height > 0) {
    CheckDeviceRange(site, "dst", dst, (height - 1) * dpitch + width);
    CheckDeviceRange(site, "src", src, (height - 1) * spitch + width);
  }
  return hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}

hipError_t GuardedMemset(const char* site, void* dst, int value,
                         std::size_t bytes) {
  CheckDeviceRange(site, "dst", dst, bytes);
  return hipMemset(dst, value, bytes);
}

hipError_t GuardedMemsetAsync(const char* site, void* dst, int value,
                              std::size_t bytes, hipStream_t stream) {
  CheckDeviceRange(site, "dst", dst, bytes);
  return hipMemsetAsync(dst, value, bytes, stream);
}

std::string_view AllocationOwner(const void* p, std::size_t* offset,
                                 std::size_t* bytes) {
  const std::lock_guard lock(g_records_mutex);
  const auto addr = reinterpret_cast<std::uintptr_t>(p);
  std::string_view best;
  std::size_t best_off = 0;
  std::size_t best_bytes = 0;
  for (std::size_t i = 0; i < g_record_count; ++i) {
    const auto& r = g_records[i];
    if (addr < r.base || addr > r.base + r.bytes) {
      continue;
    }
    // Prefer the tightest enclosing record, so a scratch buffer carved out of a
    // larger arena is not reported as the arena.
    if (best.data() == nullptr || r.bytes < best_bytes) {
      best = r.name;
      best_off = static_cast<std::size_t>(addr - r.base);
      best_bytes = r.bytes;
    }
  }
  if (offset != nullptr) {
    *offset = best_off;
  }
  if (bytes != nullptr) {
    *bytes = best_bytes;
  }
  return best;
}

bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream) {
  if (count == 0 || count % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(SigmoidMulQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count, x_q8);
  return true;
}

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       std::size_t capacity, const char* site,
                       const char* layer, const char* tensor,
                       std::size_t tokens, std::size_t width,
                       hipStream_t stream) {
  if (count > capacity) {
    std::fprintf(stderr,
                 "NarrowActivations: count %zu exceeds capacity %zu\n"
                 "  site   : %s\n  layer  : %s\n  tensor : %s\n"
                 "  tokens : %zu  width : %zu  tokens*width : %zu\n",
                 count, capacity, site, layer, tensor, tokens, width,
                 tokens * width);
    std::fflush(stderr);
    std::abort();
  }
  if (bf16) {
    hipLaunchKernelGGL(NarrowKernel<hip_bfloat16>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x,
                       static_cast<hip_bfloat16*>(out), count);
  } else {
    hipLaunchKernelGGL(NarrowKernel<__half>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x, static_cast<__half*>(out),
                       count);
  }
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The GEMM stages whole 128-token macro tiles, so the buffer is sized to
  // the batch rounded up to one (the padding tiles are never read as
  // results, only staged).
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return (padded / kQ8ActTileTokens) * (k / 32) * kQ8ActTileBytes;
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  const std::size_t blocks = batch * (k / 32);
  if (batch * k >= 4096) {
    const std::size_t per_block = kThreads / 8;
    hipLaunchKernelGGL(QuantizeQ8TiledVec4Kernel,
                       dim3((blocks + per_block - 1) / per_block),
                       dim3(kThreads), 0, stream, x, out, batch, k);
    return;
  }
  const std::size_t waves = kThreads / 32;
  hipLaunchKernelGGL(QuantizeQ8TiledKernel, dim3((blocks + waves - 1) / waves),
                     dim3(kThreads), 0, stream, x, out, batch, k);
}

bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, std::uint32_t rank, std::uint32_t k,
                   hipStream_t stream) {
  if (n_tokens == 0 || w == nullptr || x_tiled == nullptr || out == nullptr ||
      k % 32 != 0)
    return false;
  const dim3 grid((n_tokens + 127) / 128, rank / 64);
  if (rank == 320) {
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true, 5>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out,
                       n_tokens, rank, k);
    return true;
  }
  if (rank == 256) {
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true, 4>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out,
                       n_tokens, rank, k);
    return true;
  }
  return false;
}

bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  // Qwen's wave64 matrix kernel with four row groups improves the model's
  // large output projections while preserving every K32 accumulator update.
  if (batch >= 1024 && m == 2560 && k == 6144) {
    W8A8GemmWave64(w, x_tiled, out, batch, m, k, stream);
    return true;
  }
  // A 128-token macro tile is the throughput configuration; short chunks
  // would leave most of it idle and take the 64-token variant. A narrow
  // projection (the 320-row mixer down over K = 10240) gets 64-row tiles so
  // it still fills the device.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kNarrowBM, kBN, 4, 2, 4>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, batch,
                       m, k);
  } else if (batch >= 96) {
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    if (grid.y % 4 == 0) {
      hipLaunchKernelGGL(
          (W8A8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2, false, 4>), grid,
          dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
    } else {
      hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2>), grid,
                         dim3(kThreads), 0, stream, w, x_tiled, out, batch, m,
                         k);
    }
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  }
  return true;
}

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}

void RoutedCompactClearing(const std::int32_t* ids, std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, bool clear_counts,
                   hipStream_t stream) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(RoutedPadBoundsKernel, dim3(1), dim3(1024), 0, stream,
                     counts, pad_bounds, cursors, rows_token, rows_slot,
                     n_experts, clear_counts);
  hipLaunchKernelGGL(RoutedScatterKernel, dim3(Blocks(slots)), dim3(kThreads),
                     0, stream, ids, pad_bounds, cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(slots), k, n_experts);
}

void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  RoutedCompactClearing(ids, const_cast<std::uint32_t*>(counts), pad_bounds,
                        cursors, rows_token, rows_slot, n_tokens, k, n_experts,
                        false, stream);
}

void RoutedBuildTiles(const std::uint32_t* counts, std::int32_t* tiles,
                      std::uint32_t n_experts, const RoutedTileLayout& layout,
                      hipStream_t stream) {
  hipLaunchKernelGGL(RoutedBuildTilesKernel, dim3(1), dim3(1024), 0, stream,
                     counts, tiles, n_experts, layout);
}

template<int BN>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ3_K:
      if constexpr (BN > 128) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ3_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ6_K:
      if constexpr (BN > 128) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ6_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ4_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ5_1:
      if constexpr (BN > 64) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ8_0:
      if constexpr (BN > 192) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ5_K:
      if constexpr (BN > 192) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kIQ4_NL:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_NL, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr);
      return true;
    case WeightType::kNVFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kNVFP4, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr);
      return true;
    case WeightType::kIQ4_XS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_XS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr);
      return true;
    case WeightType::kIQ3_S: {
      const std::uint32_t* grid_table = Iq3sGridDevice();
      if (grid_table == nullptr)
        return false;
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ3_S, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr, grid_table);
      return true;
    }
    case WeightType::kIQ2_XXS: {
      const std::uint32_t* grid_table = Iq2xxsGridDevice();
      if (grid_table == nullptr)
        return false;
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ2_XXS, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr, grid_table);
      return true;
    }
    case WeightType::kIQ2_S: {
      const std::uint32_t* grid_table = Iq2sGridDevice();
      if (grid_table == nullptr)
        return false;
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ2_S, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr, grid_table);
      return true;
    }
    default:
      return false;
  }
}

bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  const std::size_t block_elems =
      (type == WeightType::kQ4_K || type == WeightType::kQ5_K ||
       type == WeightType::kQ6_K || type == WeightType::kIQ3_S ||
       type == WeightType::kIQ4_XS || type == WeightType::kIQ2_XXS ||
       type == WeightType::kIQ2_S)
          ? 256
          : 64;
  if (m == 0 || k == 0 || k % block_elems != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 48:
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 64:
      return LaunchRoutedF16<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 192:
      return LaunchRoutedF16<192>(w, type, x, tiles, n_tiles, pad_bounds,
                                  rows_in, rows_out, swiglu_gate, out, out_half,
                                  m, k, stream);
    case 128:
      return LaunchRoutedF16<128>(w, type, x, tiles, n_tiles, pad_bounds,
                                  rows_in, rows_out, swiglu_gate, out, out_half,
                                  m, k, stream);
    default:
      return false;
  }
}

/// NVFP4 (repacked) routed GEMM with the per-expert output scale folded into
/// the epilogue and F16 output rows. The scaled values of Inkling stay far
/// inside the F16 range.
bool RoutedNvfp4GemmF16(const void* w, const __half* x,
                        const std::int32_t* tiles, std::uint32_t n_tiles,
                        std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out_half,
                        std::size_t m, std::size_t k, const float* expert_scale,
                        hipStream_t stream) {
  if (m == 0 || k == 0 || k % 64 != 0 || n_tiles == 0 || out_half == nullptr)
    return false;
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
#define INKLING_NV_LAUNCH(BN)                                                  \
  hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kNVFP4, kBM, BN, kBK>),  \
                     grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, \
                     rows_in, rows_out, nullptr, nullptr, out_half, m, k,      \
                     nullptr, nullptr, 1.0F, expert_scale)
  switch (tile_rows) {
    case 48:
      INKLING_NV_LAUNCH(48);
      return true;
    case 128:
      INKLING_NV_LAUNCH(128);
      return true;
    case 192:
      INKLING_NV_LAUNCH(192);
      return true;
    default:
      return false;
  }
#undef INKLING_NV_LAUNCH
}

bool RoutedQ8RepGemm(const void* w, const __half* x, const std::int32_t* tiles,
                     std::uint32_t n_tiles, std::uint32_t tile_rows,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     float* out, std::size_t m, std::size_t k,
                     hipStream_t stream) {
  if (m == 0 || k == 0 || k % 64 != 0 || n_tiles == 0 || out == nullptr)
    return false;
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
#define INKLING_Q8R_LAUNCH(BN)                                                 \
  hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8Rep, kBM, BN, kBK>),  \
                     grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, \
                     rows_in, rows_out, nullptr, out, nullptr, m, k, nullptr,  \
                     nullptr, 1.0F, nullptr)
  switch (tile_rows) {
    case 128:
      INKLING_Q8R_LAUNCH(128);
      return true;
    case 192:
      INKLING_Q8R_LAUNCH(192);
      return true;
    case 256:
      INKLING_Q8R_LAUNCH(256);
      return true;
    default:
      return false;
  }
#undef INKLING_Q8R_LAUNCH
}

bool RoutedNvfp4SituGemmF16(const void* w_gate_up, const __half* x,
                            const std::int32_t* tiles, std::uint32_t n_tiles,
                            std::uint32_t tile_rows,
                            const std::int32_t* pad_bounds,
                            const std::int32_t* rows_in,
                            const std::int32_t* rows_out, __half* out_half,
                            std::size_t ff, std::size_t k,
                            const float* expert_scale, const float* situ,
                            hipStream_t stream) {
  if (ff == 0 || k == 0 || k % 64 != 0 || n_tiles == 0 || out_half == nullptr ||
      situ == nullptr)
    return false;
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const std::size_t row_bytes = ((k / 2 + k / 16 + 15) / 16) * 16;
  const void* w_up =
      static_cast<const std::uint8_t*>(w_gate_up) + ff * row_bytes;
  const dim3 grid(static_cast<unsigned int>((ff + 63) / 64), n_tiles);
#define INKLING_SITU_LAUNCH(BN)                                              \
  hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kNVFP4, kBM, BN, kBK,  \
                                          true, false, true>),               \
                     grid, dim3(kThreads), 0, stream, w_gate_up, x, tiles,   \
                     pad_bounds, rows_in, rows_out, situ, nullptr, out_half, \
                     ff, k, w_up, nullptr, 1.0F, expert_scale, 2 * ff)
  switch (tile_rows) {
    case 48:
      INKLING_SITU_LAUNCH(48);
      return true;
    case 128:
      INKLING_SITU_LAUNCH(128);
      return true;
    case 192:
      INKLING_SITU_LAUNCH(192);
      return true;
    default:
      return false;
  }
#undef INKLING_SITU_LAUNCH
}

/// Paired Q4_K gate/up GEMM with the SiTU activation (situ = device pair
/// {beta, linear_beta}) and F16 output rows; tile_rows 48 or 128.
bool RoutedQ4KSituGemmF16(const void* gate, const void* up, const __half* x,
                          const std::int32_t* tiles, std::uint32_t n_tiles,
                          std::uint32_t tile_rows,
                          const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out_half,
                          std::size_t ff, std::size_t k, const float* situ,
                          hipStream_t stream) {
  if (ff == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 ||
      out_half == nullptr || situ == nullptr) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((ff + 63) / 64), n_tiles);
#define RAON_SITU_LAUNCH(BN)                                                   \
  hipLaunchKernelGGL(                                                          \
      (RoutedF16GEMMKernel<WeightType::kQ4_K, 128, BN, 2, true, false, true>), \
      grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,    \
      rows_out, situ, nullptr, out_half, ff, k, up, nullptr, 1.0F, nullptr, 0)
  switch (tile_rows) {
    case 48:
      RAON_SITU_LAUNCH(48);
      return true;
    case 128:
      RAON_SITU_LAUNCH(128);
      return true;
    default:
      return false;
  }
#undef RAON_SITU_LAUNCH
}

// Additive experiment: RoutedF16GEMMKernel<kQ8_0, 128, 128, 2> directly,
// bypassing LaunchRoutedF16's `if constexpr (BN > 64) return false` guard
// for Q8_0. That guard reflects a limit measured on Flash-Next's shapes;
// Laguna's token/expert mix differs (~80 tokens/expert at typical prefill
// widths), so it is worth testing here without touching the existing
// dispatch or its callers. Report back to LEARNINGS.md either way: if this
// helps Laguna, Flash-Next may also benefit from a wider Q8_0 tile.
bool RoutedF16GemmQ8Wide(const void* w, const __half* x,
                         const std::int32_t* tiles, std::uint32_t n_tiles,
                         const std::int32_t* pad_bounds,
                         const std::int32_t* rows_in,
                         const std::int32_t* rows_out, const float* swiglu_gate,
                         float* out, __half* out_half, std::size_t m,
                         std::size_t k, hipStream_t stream) {
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 2;
  if (m == 0 || k == 0 || k % 64 != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, kBN, kBK>),
                     grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds,
                     rows_in, rows_out, swiglu_gate, out, out_half, m, k,
                     nullptr);
  return true;
}

template<int BN, bool kClamp = false>
bool LaunchRoutedGatedF16(const void* gate, const void* up, WeightType type,
                          const __half* x, const std::int32_t* tiles,
                          std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream,
                          float out_scale) {
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ3_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ3_K, 128, BN, 2, true, kClamp>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, nullptr, out_scale);
      return true;
    case WeightType::kQ4_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_K, 128, BN, 2, true, kClamp>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, nullptr, out_scale);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ5_K, 128, BN, 2, true, kClamp>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, nullptr, out_scale);
      return true;
    case WeightType::kIQ4_XS:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kIQ4_XS, 128, BN, 2, true, kClamp>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up, nullptr, out_scale);
      return true;
    case WeightType::kIQ2_XXS:
      if constexpr (BN >= 128) {
        const std::uint32_t* grid_table = Iq2xxsGridDevice();
        if (grid_table == nullptr || up == nullptr)
          return false;
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kIQ2_XXS, 128, BN, 2, true>), grid,
            dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
            rows_out, nullptr, nullptr, out, m, k, up, grid_table);
        return true;
      }
      return false;
    case WeightType::kIQ3_S:
      if constexpr (BN >= 128) {
        const std::uint32_t* grid_table = Iq3sGridDevice();
        if (grid_table == nullptr || up == nullptr)
          return false;
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kIQ3_S, 128, BN, 2, true>), grid,
            dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
            rows_out, nullptr, nullptr, out, m, k, up, grid_table, out_scale);
        return true;
      }
      return false;
    default:
      return false;
  }
}

bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, std::uint32_t tile_rows,
                        const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream,
                        float out_scale, bool swiglu_clamp) {
  if (tile_rows == 256) {
    return swiglu_clamp ? LaunchRoutedGatedF16<256, true>(
                              gate, up, type, x, tiles, n_tiles, pad_bounds,
                              rows_in, rows_out, out, m, k, stream, out_scale)
                        : LaunchRoutedGatedF16<256, false>(
                              gate, up, type, x, tiles, n_tiles, pad_bounds,
                              rows_in, rows_out, out, m, k, stream, out_scale);
  }
  if (tile_rows == 128) {
    return swiglu_clamp ? LaunchRoutedGatedF16<128, true>(
                              gate, up, type, x, tiles, n_tiles, pad_bounds,
                              rows_in, rows_out, out, m, k, stream, out_scale)
                        : LaunchRoutedGatedF16<128, false>(
                              gate, up, type, x, tiles, n_tiles, pad_bounds,
                              rows_in, rows_out, out, m, k, stream, out_scale);
  }
  return tile_rows == 64 &&
         (swiglu_clamp ? LaunchRoutedGatedF16<64, true>(
                             gate, up, type, x, tiles, n_tiles, pad_bounds,
                             rows_in, rows_out, out, m, k, stream, out_scale)
                       : LaunchRoutedGatedF16<64, false>(
                             gate, up, type, x, tiles, n_tiles, pad_bounds,
                             rows_in, rows_out, out, m, k, stream, out_scale));
}

constexpr unsigned kSsmProjectionTileTokens = 32;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y * kSsmProjectionTileTokens + blockIdx.z;
  if (c >= channels || t >= n_tokens) {
    return;
  }
  const float4 taps = *reinterpret_cast<const float4*>(w + c * 4);
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int src = static_cast<int>(t) - 3 + j;
    v[j] = src < 0 ? history[static_cast<std::size_t>(src + 3) * channels + c]
                   : qkv[static_cast<std::size_t>(src) * stride + c];
  }
  out[static_cast<std::size_t>(t) * channels + c] =
      SsmConv4Value(taps, v[0], v[1], v[2], v[3]);
}

// Convolution of the channels [c_begin, channels) whose projection rows came
// from elsewhere (the NPU): every token, from the raw rows and the history.
__global__ void SsmConvRangeKernel(const float* qkv, const float* w,
                                   const float* history, float* out,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels, std::uint32_t stride,
                                   std::uint32_t c_begin) {
  const std::uint32_t c = c_begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t t0 = blockIdx.y * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * 4);
  float window[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int src = static_cast<int>(t0) - 3 + i;
    window[i] = src < 0
                    ? history[static_cast<std::size_t>(src + 3) * channels + c]
                    : qkv[static_cast<std::size_t>(src) * stride + c];
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const float v = qkv[static_cast<std::size_t>(t) * stride + c];
    out[static_cast<std::size_t>(t) * channels + c] =
        SsmConv4Value(taps, window[0], window[1], window[2], v);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
  }
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const qwen::vision::DeviceRope* rope;
  /// Query and gate tiles of the first heads are computed elsewhere (the NPU).
  std::uint32_t skip_gate_heads;
  /// YaRN inverse-frequency table (null) and attention-score scale (1) for the
  /// inline rotary; null/1 reproduces plain theta math byte-for-byte.
  const float* yarn = nullptr;
  float mscale = 1.0f;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. F16 weights skip decoding
/// and use the same ordered K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kSplitK16 = kHalfWeights,
         bool kBf16 = false, bool kStrided = false>
__launch_bounds__(256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    const __half* xn = nullptr, __half* mixed_half = nullptr,
    void* mixed_q8 = nullptr, const float* conv_w = nullptr,
    float* conv_out = nullptr, AttentionProjectionOutput attention = {},
    std::uint32_t checkpoint_tokens = 0, std::size_t input_stride = 0) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(!(kBf16 && kHalfWeights));
  // 16-bit weight rows staged as they are: F16, or BF16 with BF16
  // activations.
  constexpr bool kRawWeights = kHalfWeights || kBf16;
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * (BM + BN) * 4;
  static_assert(kLdsChunks * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + (BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Group row tiles for the narrow HC up projection. The tile grid's row
  // count is divisible by kRowGroup; every dot product keeps its K order.
  const unsigned row_group = blockIdx.y / kRowGroup;
  const unsigned within = (blockIdx.y % kRowGroup) * gridDim.x + blockIdx.x;
  const int r_block = (row_group * kRowGroup + within % kRowGroup) * BM;
  if constexpr (kAttention) {
    const unsigned head_tile = static_cast<unsigned>(r_block) / 256;
    if (head_tile < 48 && head_tile / 2 < attention.skip_gate_heads) {
      return;
    }
  }
  const int t_block = (within / kRowGroup) * BN;
  // BF16 replaces a library GEMM whose 32-token tile g starts its K loop
  // (g % 4) * 4 blocks in and wraps. A block takes the four tiles of one
  // rotation class, one per token wave, so every dot product keeps the
  // library's order.
  const int bf16_class = kBf16 ? static_cast<int>(blockIdx.x % 4) : 0;
  const int k_rotation = kBf16 ? (bf16_class * 4) % num_kb : 0;
  const auto token_of = [&](int local) {
    if constexpr (kBf16) {
      static_assert(BN == 128 && WN == 4 && kRowGroup == 1);
      return (static_cast<int>(blockIdx.x / 4) * 512) + (bf16_class * 32) +
             ((local / 32) * 128) + (local % 32);
    } else {
      return t_block + local;
    }
  };
  const auto rotate = [&](int kb) {
    const int r = kb + k_rotation;
    return r >= num_kb ? r - num_kb : r;
  };

  // Weight fetch unit p of a thread: row (p * 256 + tid) / BK, K block
  // (p * 256 + tid) % BK of the stage; rows past m read the last row with
  // a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * (kRawWeights ? 64 : 34);
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = token_of(idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) *
                          (input_stride != 0 ? input_stride : k))
                   : nullptr;
  }
  uint4 a_codes[kAPer][2];
  uint4 a_half[kRawWeights ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  uint4 b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const bool live = a_live[p] && kb < num_kb;
      if constexpr (kRawWeights) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(rotate(kb)) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      } else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src =
            reinterpret_cast<const uint4*>(b_ptr[p] + (rotate(kb) * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kRawWeights) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v;
          __builtin_memcpy(&v, &h[4 * c], 16);
          s_a[kk][row][swizzle(row, c)] = v;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[kSplitK16 ? kWaveRowTiles : 1][kSplitK16 ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  // Keep full tiles free of per-K bounds branches. The wide SSM paths can
  // omit whole 16-token subtiles in their final partial tile while retaining
  // the original WMMA order for every live output. One launch preserves
  // weight reuse between neighboring token tiles.
  const auto accumulate = [&]<bool partial>() {
    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      commit_stage();
      __syncthreads();
      if (kb0 + BK < num_kb) {
        fetch_stage(kb0 + BK);
      }
      // Keeps the next stage's loads ahead of the matrix work: scheduled
      // freely, the compiler sinks them below it and the commit waits on
      // the full memory latency.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        v16h a_lo[kWaveRowTiles];
        v16h a_hi[kWaveRowTiles];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_a[kb][row][swizzle(row, q)];
          }
          __builtin_memcpy(&a_lo[i], &c[0], 32);
          __builtin_memcpy(&a_hi[i], &c[2], 32);
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
          if constexpr (partial) {
            if (token_of(((wave_tok * kWaveTokTiles) + j) * 16) >= batch)
              continue;
          }
          const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_b[kb][t][swizzle(t, q)];
          }
          v16h b_lo;
          v16h b_hi;
          __builtin_memcpy(&b_lo, &c[0], 32);
          __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            if constexpr (kBf16) {
              // One K16 chain in K order, as the library GEMM it replaces.
              acc[i][j] = WmmaBf16(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = WmmaBf16(a_hi[i], b_hi, acc[i][j]);
            } else if constexpr (kSplitK16) {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
            } else {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
            }
          }
        }
      }
      __syncthreads();
    }
  };
  if constexpr (kSsmConv || kStrided) {
    if (t_block + BN <= batch)
      accumulate.template operator()<false>();
    else
      accumulate.template operator()<true>();
  } else {
    accumulate.template operator()<false>();
  }

  if constexpr (kSplitK16) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv);
    constexpr unsigned stride = 36, dim = 256, width = 6144, kvwidth = 512;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query = projection_head < 48 && (projection_head % 2) == 0;
    const bool key = projection_head >= 48 && projection_head < 50;
    const bool gate = projection_head < 48 && (projection_head % 2) == 1;
    const unsigned head =
        projection_head < 48 ? projection_head / 2 : projection_head % 2;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            const float freq =
                attention.yarn
                    ? attention.yarn[lane_id]
                    : powf(attention.theta,
                           -2.0F * static_cast<float>(lane_id) / 64.0F);
            float sn = 0.0F, cs = 0.0F;
            sincosf(qwen::vision::RopePosition(
                        attention.rope, *attention.position + tok, lane_id) *
                        freq,
                    &sn, &cs);
            if (attention.mscale != 1.0F) {
              sn *= attention.mscale;
              cs *= attention.mscale;
            }
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
    static_assert(BM == 256 && BN == 128 && BK == 1 && WM == 4 && WN == 2);
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        __syncthreads();
        // A half-wave writes all 64 hidden values of one token. The stream
        // planes are padded to avoid the gate transpose's LDS bank conflicts.
        const unsigned token_in_tile = tid / (kHiddenTile / 4);
        const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
        const std::size_t token =
            t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
        const std::size_t h = r_block / 4 + h_local;
        if (token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            const float4 v = Load4(xn + token * m + stream * hidden + h);
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
          if (y != nullptr)
            *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h) =
                __floats2half2_rn(value.x, value.y);
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h + 2) =
                __floats2half2_rn(value.z, value.w);
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, XorLane(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // scratch[token][row], with 32 output rows per token.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                       half_id] = acc[i][j + group][l];
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                       (2 * l) + half_id] = acc[i + 1][j + group][l];
        }
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 = static_cast<std::size_t>(
          token_of(((wave_tok * kWaveTokTiles) + j) * 16));
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
        const int tok_l = (lane_id >> 1) + group * 16;
        const int row_l = (lane_id & 1) * 16;
        const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
        const auto* src = reinterpret_cast<const float4*>(
            tile_scratch + (tok_l * kOutputStride) + row_l);
        if constexpr (kSsmConv) {
          static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 &&
                        WN == 1);
          static_assert(!kHcMix);
          const std::uint32_t channels = m == 16384 || m == 10240 ? 10240U : 8192U;
          if (tok < batch) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const unsigned row = r0 + row_l + v * 4;
              if (row >= m)
                continue;
              const float4 current = src[v];
              if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                  tok + 3 >= batch ||
                  (tok < checkpoint_tokens && tok + 3 >= checkpoint_tokens)) {
                *reinterpret_cast<float4*>(y + tok * m + row) = current;
              }
              if (row < channels && tok_l >= 3) {
                const float4 x0 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                const float4 x1 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                const float4 x2 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
                const float4 w0 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                const float4 w1 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                const float4 w2 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                const float4 w3 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
                const float4 value{
                    SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                    SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                    SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                    SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                    value;
              }
            }
          }
        } else {
          if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
            auto* dst = reinterpret_cast<float4*>(
                y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dst[q] = src[q];
            }
          } else if (tok < batch) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
              if (r < m) {
                y[(tok * m) + r] =
                    tile_scratch[(tok_l * kOutputStride) + row_l + q];
              }
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool half_weights,
                      std::uint32_t skip_gate_heads, const float* yarn,
                      float mscale) {
  if (n_tokens == 0 || weights == nullptr || input == nullptr ||
      q_gamma == nullptr || k_gamma == nullptr || query == nullptr ||
      gate == nullptr || keys == nullptr || values == nullptr ||
      position == nullptr)
    return false;
  const AttentionProjectionOutput output{
      q_gamma, k_gamma, query,           gate, keys,  values, position, theta,
      eps,     rope,    skip_gate_heads, yarn, mscale};
  if (half_weights) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, false,
                                           true, true, false>),
                       dim3((n_tokens + 127) / 128, 52), dim3(kThreads), 0,
                       stream, weights, input, nullptr, n_tokens, 13312, 2560,
                       nullptr, nullptr, nullptr, nullptr, nullptr, output);
    return true;
  }
  // One 256-row tile per query, gate, key or value head (52). Four row
  // tiles per token tile in launch order share each activation tile's read
  // (8.8 to 7.9 ms at 4,096 tokens). One K block per LDS stage halves the
  // stage to 24 KB, so three blocks share a WGP instead of two (7.8 to
  // 7.3 ms); the K order is unchanged.
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 1, 8, 1, 4, false, false, true>),
      dim3((n_tokens + 127) / 128, 52), dim3(kThreads), 0, stream, weights,
      input, nullptr, n_tokens, 13312, 2560, nullptr, nullptr, nullptr, nullptr,
      nullptr, output);
  return true;
}

bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank, hipStream_t stream,
                  bool half_weights) {
  if (n_tokens == 0 || hidden % 64 != 0 || rank % 64 != 0 || up == nullptr ||
      low_rank == nullptr || xn == nullptr ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr) ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  const dim3 grid((n_tokens + 127) / 128, 4 * hidden / 256);
  if (half_weights) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true, false,
                                           false, true, false>),
                       grid, dim3(kThreads), 0, stream, up, low_rank, mixed,
                       n_tokens, 4 * hidden, rank, xn, mixed_half, mixed_q8);
  } else {
    // A whole column of row tiles per token tile when it divides evenly.
    if (grid.y % 32 == 0) {
      hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 32, true>),
                         grid, dim3(kThreads), 0, stream, up, low_rank, mixed,
                         n_tokens, 4 * hidden, rank, xn, mixed_half, mixed_q8);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true>), grid,
                         dim3(kThreads), 0, stream, up, low_rank, mixed,
                         n_tokens, 4 * hidden, rank, xn, mixed_half, mixed_q8);
    }
  }
  if (inject_w != nullptr) {
    const dim3 inject_grid(HcInjectPartsVec4(hidden), n_tokens);
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<false>), inject_grid,
                       dim3(kThreads), 0, stream, xn, nullptr, inject_w,
                       nullptr, nullptr, nullptr, inject, hidden);
  }
  return true;
}

bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  const dim3 grid((batch + 63) / 64, (m + 63) / 64);
  if (grid.y == 9) {
    // The router's nine row tiles run back to back per token tile and share
    // its activations; every dot product keeps its K order.
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<64, 64, 2, 2, 4, 9, false, false, false, true>),
        grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true>), grid,
      dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  return true;
}

namespace {

constexpr int kQ5_1BlockBytes = 24;

__device__ float HalfBits(const std::uint8_t* p) {
  return __half2float(__ushort_as_half(
      static_cast<unsigned short>(p[0] | (static_cast<unsigned>(p[1]) << 8))));
}

// ggml get_scale_min_k4.
__device__ void Q4ScaleMin(int j, const std::uint8_t* q, int& sc, int& m) {
  if (j < 4) {
    sc = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// One thread per weight, one 256-thread block per Q5_K super-block.
__global__ void DequantQ5KHalfKernel(const std::uint8_t* __restrict__ w,
                                     __half* __restrict__ out) {
  const std::uint8_t* b =
      w + static_cast<std::size_t>(blockIdx.x) * kQ5KBlockBytes;
  const int i = static_cast<int>(threadIdx.x);
  const int gg = i / 64;
  const int wv = i % 64;
  const int lane = wv % 32;
  const bool lo = wv < 32;
  const std::uint8_t* scales = b + 4;
  const std::uint8_t* qh = b + 16;
  const std::uint8_t* qs = b + 48;
  const int qb = qs[gg * 32 + lane];
  const int bit = 2 * gg + (lo ? 0 : 1);
  const int quant =
      (lo ? (qb & 0x0F) : (qb >> 4)) + (((qh[lane] >> bit) & 1) ? 16 : 0);
  int sc = 0;
  int m = 0;
  Q4ScaleMin(bit, scales, sc, m);
  const float value =
      __fsub_rn(__fmul_rn(__fmul_rn(HalfBits(b), static_cast<float>(sc)),
                          static_cast<float>(quant)),
                __fmul_rn(HalfBits(b + 2), static_cast<float>(m)));
  out[static_cast<std::size_t>(blockIdx.x) * 256 + i] = __float2half_rn(value);
}

// One thread per weight, one 256-thread block per Q4_K super-block.
__global__ void DequantQ4KHalfKernel(const std::uint8_t* __restrict__ w,
                                     __half* __restrict__ out) {
  constexpr int kBlockBytes = 144;
  const std::uint8_t* b =
      w + static_cast<std::size_t>(blockIdx.x) * kBlockBytes;
  const int i = static_cast<int>(threadIdx.x);
  const int group = i / 32;
  const int lane = i % 32;
  const int packed = b[16 + (group / 2) * 32 + lane];
  const int quant = (group & 1) != 0 ? (packed >> 4) : (packed & 0x0F);
  int sc = 0;
  int m = 0;
  Q4ScaleMin(group, b + 4, sc, m);
  const float value =
      __fsub_rn(__fmul_rn(__fmul_rn(HalfBits(b), static_cast<float>(sc)),
                          static_cast<float>(quant)),
                __fmul_rn(HalfBits(b + 2), static_cast<float>(m)));
  out[static_cast<std::size_t>(blockIdx.x) * 256 + i] = __float2half_rn(value);
}

__constant__ float kIq4NlHalfValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// One thread per weight, eight 32-weight IQ4_NL blocks per 256-thread block.
__global__ void DequantIq4NlHalfKernel(const std::uint8_t* __restrict__ w,
                                       __half* __restrict__ out,
                                       std::size_t count) {
  const std::size_t e =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= count) {
    return;
  }
  const std::uint8_t* b = w + (e / 32) * 18;
  const int j = static_cast<int>(e % 32);
  const int packed = b[2 + (j % 16)];
  const int code = j < 16 ? (packed & 0x0F) : (packed >> 4);
  out[e] = __float2half_rn(__fmul_rn(HalfBits(b), kIq4NlHalfValues[code]));
}

// One thread per weight, one 256-thread block per IQ4_XS super-block.
__global__ void DequantIq4XsHalfKernel(const std::uint8_t* __restrict__ w,
                                       __half* __restrict__ out) {
  const std::uint8_t* b = w + static_cast<std::size_t>(blockIdx.x) * 136;
  const int i = static_cast<int>(threadIdx.x);
  const int ib = i / 32;
  const int within = i % 32;
  const int packed = b[8 + ib * 16 + within % 16];
  const int code = within < 16 ? (packed & 0x0F) : (packed >> 4);
  const int scales_h = b[2] | (b[3] << 8);
  const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                 (((scales_h >> (2 * ib)) & 0x03) << 4);
  const float value =
      __fmul_rn(__fmul_rn(HalfBits(b), static_cast<float>(ls - 32)),
                kIq4NlHalfValues[code]);
  out[static_cast<std::size_t>(blockIdx.x) * 256 + i] = __float2half_rn(value);
}

// One thread per weight, one 256-thread block per IQ3_S super-block. `grid`
// is the 512-entry IQ3_S codebook in device memory.
__global__ void DequantIq3sHalfKernel(const std::uint8_t* __restrict__ w,
                                      const std::uint32_t* __restrict__ grid,
                                      __half* __restrict__ out) {
  const std::uint8_t* b = w + static_cast<std::size_t>(blockIdx.x) * 110;
  const int i = static_cast<int>(threadIdx.x);
  const int ib32 = i / 32;
  const int within = i % 32;
  const int l = within / 8;
  const int j = within % 8;
  const int half = j / 4;
  const std::uint8_t* qs = b + 2;
  const std::uint8_t* qh = b + 66;
  const std::uint8_t* signs = b + 74;
  const std::uint8_t* scales = b + 106;
  const int shift = 8 - 2 * l - half;
  const unsigned index = qs[ib32 * 8 + 2 * l + half] |
                         ((static_cast<unsigned>(qh[ib32]) << shift) & 256U);
  const float magnitude =
      static_cast<float>((grid[index] >> (8 * (j % 4))) & 0xFFU);
  const int scale =
      ib32 % 2 == 0 ? (scales[ib32 / 2] & 0x0F) : (scales[ib32 / 2] >> 4);
  const float db = __fmul_rn(HalfBits(b), static_cast<float>(1 + 2 * scale));
  const float value = __fmul_rn(db, magnitude);
  const bool negate = (signs[ib32 * 4 + l] & (1 << j)) != 0;
  out[static_cast<std::size_t>(blockIdx.x) * 256 + i] =
      __float2half_rn(negate ? -value : value);
}

/// The IQ3_S codebook, uploaded once.
const std::uint32_t* Iq3sGridDevice() {
  static std::once_flag once;
  static std::uint32_t* grid = nullptr;
  std::call_once(once, [] {
    constexpr std::size_t kBytes = 512 * sizeof(std::uint32_t);
    void* p = nullptr;
    if (hipMalloc(&p, kBytes) == hipSuccess &&
        GuardedMemcpy(GUFO_SITE, p, gufo::quant::Iq3sGrid(), kBytes,
                      hipMemcpyHostToDevice) == hipSuccess) {
      RecordAllocation("iq3s-grid", p, kBytes);
      grid = static_cast<std::uint32_t*>(p);
    }
  });
  return grid;
}

/// The IQ2_XXS / IQ2_S codebooks (two words per entry), uploaded once.
static const std::uint32_t* UploadGrid(const std::uint32_t* host,
                                       std::size_t words, const char* label,
                                       std::uint32_t** slot,
                                       std::once_flag* once) {
  std::call_once(*once, [&] {
    const std::size_t bytes = words * sizeof(std::uint32_t);
    void* p = nullptr;
    if (hipMalloc(&p, bytes) == hipSuccess &&
        GuardedMemcpy(GUFO_SITE, p, host, bytes, hipMemcpyHostToDevice) ==
            hipSuccess) {
      RecordAllocation(label, p, bytes);
      *slot = static_cast<std::uint32_t*>(p);
    }
  });
  return *slot;
}

const std::uint32_t* Iq2xxsGridDevice() {
  static std::once_flag once;
  static std::uint32_t* grid = nullptr;
  return UploadGrid(gufo::Iq2xxsGridWords(), 512, "iq2xxs-grid", &grid,
                    &once);
}

const std::uint32_t* Iq2sGridDevice() {
  static std::once_flag once;
  static std::uint32_t* grid = nullptr;
  return UploadGrid(gufo::Iq2sGridWords(), 2048, "iq2s-grid", &grid,
                    &once);
}

// One thread per weight, eight 32-weight Q5_1 blocks per 256-thread block.
__global__ void DequantQ5_1HalfKernel(const std::uint8_t* __restrict__ w,
                                      __half* __restrict__ out,
                                      std::size_t count) {
  const std::size_t e =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= count) {
    return;
  }
  const std::uint8_t* b = w + (e / 32) * kQ5_1BlockBytes;
  const int j = static_cast<int>(e % 32);
  const std::uint32_t qh = static_cast<std::uint32_t>(b[4]) |
                           (static_cast<std::uint32_t>(b[5]) << 8) |
                           (static_cast<std::uint32_t>(b[6]) << 16) |
                           (static_cast<std::uint32_t>(b[7]) << 24);
  const int nibble = j < 16 ? (b[8 + j] & 0x0F) : (b[8 + j - 16] >> 4);
  const int quant = nibble | static_cast<int>(((qh >> j) & 1U) << 4);
  const float value = __fadd_rn(
      __fmul_rn(static_cast<float>(quant), HalfBits(b)), HalfBits(b + 2));
  out[e] = __float2half_rn(value);
}

}  // namespace

bool DequantizeHalf(const void* w, core::GgmlType type, __half* out,
                    std::size_t count, hipStream_t stream) {
  constexpr std::size_t kThreadsPerBlock = 256;
  const auto* bytes = static_cast<const std::uint8_t*>(w);
  if (type == core::GgmlType::kQ5_K && count % 256 == 0 && count > 0) {
    hipLaunchKernelGGL(DequantQ5KHalfKernel, dim3(count / 256),
                       dim3(kThreadsPerBlock), 0, stream, bytes, out);
    return true;
  }
  if (type == core::GgmlType::kQ4_K && count % 256 == 0 && count > 0) {
    hipLaunchKernelGGL(DequantQ4KHalfKernel, dim3(count / 256),
                       dim3(kThreadsPerBlock), 0, stream, bytes, out);
    return true;
  }
  if (type == core::GgmlType::kIQ4_NL && count % 32 == 0 && count > 0) {
    hipLaunchKernelGGL(DequantIq4NlHalfKernel,
                       dim3((count + kThreadsPerBlock - 1) / kThreadsPerBlock),
                       dim3(kThreadsPerBlock), 0, stream, bytes, out, count);
    return true;
  }
  if (type == core::GgmlType::kIQ4_XS && count % 256 == 0 && count > 0) {
    hipLaunchKernelGGL(DequantIq4XsHalfKernel, dim3(count / 256),
                       dim3(kThreadsPerBlock), 0, stream, bytes, out);
    return true;
  }
  if (type == core::GgmlType::kIQ3_S && count % 256 == 0 && count > 0) {
    const std::uint32_t* grid = Iq3sGridDevice();
    if (grid == nullptr) {
      return false;
    }
    hipLaunchKernelGGL(DequantIq3sHalfKernel, dim3(count / 256),
                       dim3(kThreadsPerBlock), 0, stream, bytes, grid, out);
    return true;
  }
  if (type == core::GgmlType::kQ5_1 && count % 32 == 0 && count > 0) {
    hipLaunchKernelGGL(DequantQ5_1HalfKernel,
                       dim3((count + kThreadsPerBlock - 1) / kThreadsPerBlock),
                       dim3(kThreadsPerBlock), 0, stream, bytes, out, count);
    return true;
  }
  return false;
}

namespace {

template<bool kHalf>
bool LaunchDenseF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, std::size_t input_stride) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  if (input_stride != 0 && input_stride != k) {
    if (batch < 1024 || m != 2560 || k != 6144 || input_stride < k ||
        input_stride % 8 != 0)
      return false;
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 5, false, false,
                                           false, false, false, false, true>),
                       dim3((batch + 127) / 128, (m + 255) / 256),
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, input_stride);
    return true;
  }
  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((DenseF16GEMMKernel<kNarrowBM, kBN, 2, 2, 4, 1, false,
                                           false, false, kHalf, false>),
                       grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, input_stride);
  } else if (batch >= 96) {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    constexpr int kWideBM = 256;
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kWideBM - 1) / kWideBM));
    if (m == 10240 && k == 320 && batch >= 1024) {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 8, false,
                                             false, false, kHalf, false>),
                         grid, dim3(kThreads), 0, stream, w, x, out, batch, m,
                         k, nullptr, nullptr, nullptr, nullptr, nullptr,
                         AttentionProjectionOutput{}, 0, input_stride);
    } else if (batch >= 1024 && m == 2560 && k == 6144) {
      // The output projection's activation is 50 MB at 4,096 tokens. In
      // grid order the resident blocks each walk a different token tile of
      // it; walking five row tiles of a token tile first shares each
      // activation tile between them (5.7 to 3.4 ms). Only the launch order
      // changes.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 5, false,
                                             false, false, kHalf, false>),
                         grid, dim3(kThreads), 0, stream, w, x, out, batch, m,
                         k, nullptr, nullptr, nullptr, nullptr, nullptr,
                         AttentionProjectionOutput{}, 0, input_stride);
    } else if (batch >= 1024 && (m == 16384 || m == 13312) && k == 2560) {
      // Eight row groups reuse each weight fragment across all token tiles
      // and keep fewer weight fragments live. K accumulation is unchanged.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 1, false,
                                             false, false, kHalf, false>),
                         grid, dim3(kThreads), 0, stream, w, x, out, batch, m,
                         k, nullptr, nullptr, nullptr, nullptr, nullptr,
                         AttentionProjectionOutput{}, 0, input_stride);
    } else if (batch >= 1024 && (m == 1024 || m == 2048)) {
      // Narrow 2048/1024-row projections: eight row waves share each
      // activation fragment.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 1, false,
                                             false, false, kHalf, false>),
                         grid, dim3(kThreads), 0, stream, w, x, out, batch, m,
                         k, nullptr, nullptr, nullptr, nullptr, nullptr,
                         AttentionProjectionOutput{}, 0, input_stride);
    } else if (batch >= 1024 && m == 2560) {
      // Shared-expert down: pairs of row tiles per token tile (-11 %).
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 2, false,
                                             false, false, kHalf, false>),
                         grid, dim3(kThreads), 0, stream, w, x, out, batch, m,
                         k, nullptr, nullptr, nullptr, nullptr, nullptr,
                         AttentionProjectionOutput{}, 0, input_stride);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 1, false,
                                             false, false, kHalf, false>),
                         grid, dim3(kThreads), 0, stream, w, x, out, batch, m,
                         k, nullptr, nullptr, nullptr, nullptr, nullptr,
                         AttentionProjectionOutput{}, 0, input_stride);
    }
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((DenseF16GEMMKernel<kBM, kBN, 4, 4, 2, 1, false, false,
                                           false, kHalf, false>),
                       grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, input_stride);
  }
  return true;
}

}  // namespace

bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t ldx) {
  return LaunchDenseF16Gemm<false>(w, x, out, batch, m, k, stream, ldx);
}

// ---- NPU staging: block-float (v8bfp16ebs8) tiles for the XDNA2 GEMM -------
// The NPU kernel (M = 4096 tokens, K = 2560, N = 1024) reads A and B as streams
// of 9-byte groups: one shared exponent byte then eight signed 8-bit mantissas,
// value = q * 2^(e - 127) / 64. Group order follows the kernel's L1 tiles
// (128 x 64): A tiles row-major over (M, K) with 2x1 super blocks of 8x8
// row-major blocks, B tiles column-major over (K, N) with 1x2 super blocks of
// 8x8 column-major blocks, C tiles (512 x 128) row-major with 2x2 super blocks.

template<bool kResidual = false>
__device__ inline void NpuEncodeGroup(const float* v, std::uint8_t* out) {
  unsigned max_exp = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    max_exp = max(max_exp, (__float_as_uint(v[i]) >> 23) & 0xFFu);
  }
  // 2^(133 - max_exp), the exact reciprocal of the group's mantissa unit.
  const float inv = __uint_as_float(max_exp >= 7 ? (260u - max_exp) << 23 : 0u);
  if constexpr (kResidual) {
    // The part of the group the high encoding cannot hold, encoded alone.
    const float unit =
        __uint_as_float(max_exp >= 7 ? (max_exp - 6u) << 23 : 0u);
    float r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float q = fminf(127.0F, fmaxf(-128.0F, rintf(v[i] * inv)));
      r[i] = v[i] - q * unit;
    }
    NpuEncodeGroup<false>(r, out);
    return;
  }
  out[0] = static_cast<std::uint8_t>(max_exp);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float q = fminf(127.0F, fmaxf(-128.0F, rintf(v[i] * inv)));
    out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
  }
}

/// One block per A tile: coalesced 16-byte loads into LDS, then four groups
/// per thread. Columns at or past k_valid encode as zero (K padding).
template<bool kResidual>
__global__ void __launch_bounds__(256)
    NpuEncodeActivationsKernel(const __half* __restrict__ x,
                               std::uint8_t* __restrict__ out,
                               std::uint32_t k_slice, std::uint32_t k_offset,
                               std::uint32_t k_valid, std::size_t ldx,
                               std::uint32_t valid_rows) {
  __shared__ __align__(16) __half tile[kNpuTileM * kNpuTileK];
  __shared__ __align__(16) std::uint8_t staged[kNpuTileM * kNpuTileK / 8 * 9];
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_row = blockIdx.x / tiles_k;
  const std::uint32_t tile_col = blockIdx.x % tiles_k;
  const std::uint32_t t = threadIdx.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t row = (t >> 3) + 32 * j;
    const std::uint32_t vec = t & 7;
    const std::uint32_t col = tile_col * kNpuTileK + vec * 8;
    uint4 raw = make_uint4(0, 0, 0, 0);
    const std::size_t abs_row = std::size_t{tile_row} * kNpuTileM + row;
    if (abs_row < valid_rows && k_offset + col + 8 <= k_valid) {
      raw = *reinterpret_cast<const uint4*>(&x[abs_row * ldx + k_offset + col]);
    }
    *reinterpret_cast<uint4*>(&tile[row * kNpuTileK + vec * 8]) = raw;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t gi = t + 256 * j;
    const std::uint32_t rib = gi & 7;
    const std::uint32_t block = (gi >> 3) & 1;
    const std::uint32_t sc = (gi >> 4) & 7;
    const std::uint32_t sr = gi >> 7;
    const std::uint32_t row = sr * 16 + block * 8 + rib;
    const uint4 raw =
        *reinterpret_cast<const uint4*>(&tile[row * kNpuTileK + sc * 8]);
    const __half* h = reinterpret_cast<const __half*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __half2float(h[i]);
    }
    NpuEncodeGroup<kResidual>(v, staged + gi * 9);
  }
  __syncthreads();
  const uint4* src = reinterpret_cast<const uint4*>(staged);
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<std::size_t>(blockIdx.x) *
                                         (kNpuTileM * kNpuTileK / 8 * 9));
  for (std::uint32_t i = t; i < kNpuTileM * kNpuTileK / 8 * 9 / 16; i += 256) {
    dst[i] = src[i];
  }
}

/// B groups from Q8_0 weight rows: row n of the slice is output column n,
/// eight consecutive K values of a Q8_0 block form one group.
__global__ void NpuEncodeWeightsQ8Kernel(
    const Q8_0Block* __restrict__ w, std::uint8_t* __restrict__ out,
    std::uint32_t row0, std::uint32_t cols, std::uint32_t k_slice,
    std::uint32_t k_offset, std::uint32_t k_valid, std::uint32_t k_total) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileK * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kNpuTileK + sr * 8;
  const std::uint32_t nn = tile_col * kNpuTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    const Q8_0Block& b =
        w[static_cast<std::size_t>(row0 + nn) * (k_total / 32) + kk / 32];
    const float scale = __half2float(b.d);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = scale * static_cast<float>(b.qs[(kk % 32) + i]);
    }
  }
  NpuEncodeGroup(v, out + g * 9);
}

/// B groups from the K-quant and IQ rows of a Qwen 27B-style GGUF tensor
/// (`type` is a core::GgmlType): the same layout as the Q8_0 kernel above, with
/// each group of eight K values decoded from one 16-element sub-block.
__global__ void NpuEncodeWeightsQuantKernel(
    const std::uint8_t* __restrict__ w, std::uint32_t type,
    std::size_t row_bytes, std::uint8_t* __restrict__ out, std::uint32_t row0,
    std::uint32_t cols, std::uint32_t k_slice, std::uint32_t k_offset,
    std::uint32_t k_valid) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileK * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kNpuTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kNpuTileK + sr * 8;
  const std::uint32_t nn = tile_col * kNpuTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    gufo::hip::QuantSub16 sub;
    gufo::hip::DecodeQuantSub16(
        static_cast<gufo::core::GgmlType>(type),
        w + static_cast<std::size_t>(row0 + nn) * row_bytes, kk / 16, sub);
    const std::uint32_t base = kk % 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = (sub.scale * static_cast<float>(sub.q[base + i])) - sub.offset;
    }
  }
  NpuEncodeGroup(v, out + g * 9);
}

__global__ void EmbedQuantKernel(const std::uint8_t* __restrict__ w,
                                 std::uint32_t type, std::size_t row_bytes,
                                 const std::int32_t* __restrict__ tokens,
                                 float* __restrict__ res, std::uint32_t hidden,
                                 std::uint32_t streams) {
  const std::size_t t = blockIdx.x;
  const std::uint8_t* row = w + row_bytes * static_cast<std::size_t>(tokens[t]);
  for (std::uint32_t s16 = threadIdx.x; s16 < hidden / 16; s16 += blockDim.x) {
    gufo::hip::QuantSub16 sub;
    gufo::hip::DecodeQuantSub16(static_cast<gufo::core::GgmlType>(type), row,
                                s16, sub);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float v = (sub.scale * static_cast<float>(sub.q[i])) - sub.offset;
      for (std::uint32_t st = 0; st < streams; ++st) {
        res[(t * streams + st) * hidden + s16 * 16 + i] = v;
      }
    }
  }
}

__global__ void DequantRowsHalfKernel(const std::uint8_t* __restrict__ w,
                                      std::uint32_t type, std::size_t row_bytes,
                                      std::size_t rows, std::uint32_t k,
                                      __half* __restrict__ out) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t subs = k / 16;
  if (g >= rows * subs) {
    return;
  }
  const std::size_t r = g / subs;
  const std::uint32_t s = static_cast<std::uint32_t>(g % subs);
  gufo::hip::QuantSub16 sub;
  gufo::hip::DecodeQuantSub16(static_cast<gufo::core::GgmlType>(type),
                              w + r * row_bytes, s, sub);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    out[r * k + s * 16 + i] =
        __float2half((sub.scale * static_cast<float>(sub.q[i])) - sub.offset);
  }
}

/// One Q8_0 block of the output per thread: the 32 weights of a row of a
/// K-quant or IQ tensor, rescaled to int8 with a half scale.
__global__ void RequantToQ8_0Kernel(const std::uint8_t* __restrict__ src,
                                    std::uint32_t type,
                                    std::size_t src_row_bytes,
                                    std::uint8_t* __restrict__ dst,
                                    std::size_t rows, std::uint32_t k) {
  const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t blocks_per_row = k / 32;
  if (index >= rows * blocks_per_row) {
    return;
  }
  const std::size_t row = index / blocks_per_row;
  const std::uint32_t block =
      static_cast<std::uint32_t>(index % blocks_per_row);
  float v[32];
  float amax = 0.0F;
#pragma unroll
  for (int half_index = 0; half_index < 2; ++half_index) {
    gufo::hip::QuantSub16 sub;
    gufo::hip::DecodeQuantSub16(static_cast<gufo::core::GgmlType>(type),
                                src + row * src_row_bytes,
                                block * 2 + half_index, sub);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float value =
          (sub.scale * static_cast<float>(sub.q[i])) - sub.offset;
      v[half_index * 16 + i] = value;
      amax = fmaxf(amax, fabsf(value));
    }
  }
  const __half scale = __float2half(amax / 127.0F);
  const float inverse = amax > 0.0F ? 1.0F / __half2float(scale) : 0.0F;
  std::uint8_t* out = dst + index * 34;
  out[0] = reinterpret_cast<const std::uint8_t*>(&scale)[0];
  out[1] = reinterpret_cast<const std::uint8_t*>(&scale)[1];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    out[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
        fminf(127.0F, fmaxf(-127.0F, rintf(v[i] * inverse)))));
  }
}

/// Decodes a C tile stream into rows of `out` (pitch out_pitch, first column
/// col0). With accumulate the values add to what is there.
__global__ void NpuDecodeOutputKernel(const std::uint8_t* __restrict__ in,
                                      float* __restrict__ out,
                                      std::uint32_t tokens, std::uint32_t cols,
                                      std::size_t out_pitch, std::uint32_t col0,
                                      bool accumulate,
                                      std::uint32_t valid_cols) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total_groups =
      std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  // Blocks that lie fully inside the stream stage their 256 groups (2304
  // bytes) with coalesced 16-byte loads instead of nine byte loads each.
  __shared__ __align__(16) std::uint8_t staged[256 * 9];
  const bool full_block =
      (std::size_t{blockIdx.x} + 1) * blockDim.x <= total_groups;
  if (full_block) {
    const uint4* src = reinterpret_cast<const uint4*>(
        in + std::size_t{blockIdx.x} * blockDim.x * 9);
    if (threadIdx.x < 144) {
      reinterpret_cast<uint4*>(staged)[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
  } else if (g >= total_groups) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_n = cols / kNpuTileN;
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
  const std::uint32_t rib = gi & 7;
  const std::uint32_t bc = (gi >> 3) & 1;
  const std::uint32_t br = (gi >> 4) & 1;
  const std::uint32_t sc = (gi >> 5) & 7;
  const std::uint32_t sr = gi >> 8;
  const std::size_t row =
      std::size_t{tile_row} * kNpuTileRowsC + (sr * 2 + br) * 8 + rib;
  const std::uint32_t col = tile_col * kNpuTileN + (sc * 2 + bc) * 8;
  if (row >= tokens || (valid_cols != 0 && col >= valid_cols)) {
    return;
  }
  const std::uint8_t* p = full_block ? staged + threadIdx.x * 9 : in + g * 9;
  const float mult = ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F;
  float* dst = out + row * out_pitch + col0 + col;
  if (((out_pitch | col0) & 3) != 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v =
          static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
      dst[i] = accumulate ? dst[i] + v : v;
    }
    return;
  }
  float4 r[2];
  if (accumulate) {
    r[0] = *reinterpret_cast<const float4*>(dst);
    r[1] = *reinterpret_cast<const float4*>(dst + 4);
  } else {
    r[0] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    r[1] = r[0];
  }
  float* rf = reinterpret_cast<float*>(r);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v =
        static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
    rf[i] = accumulate ? rf[i] + v : v;
  }
  *reinterpret_cast<float4*>(dst) = r[0];
  *reinterpret_cast<float4*>(dst + 4) = r[1];
}

/// NpuDecodeOutputKernel writing F16 rows (no accumulate).
__global__ void NpuDecodeOutputHalfKernel(
    const std::uint8_t* __restrict__ in, __half* __restrict__ out,
    std::uint32_t tokens, std::uint32_t cols, std::size_t out_pitch,
    std::uint32_t col0, std::uint32_t valid_cols) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total_groups =
      std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  // Blocks that lie fully inside the stream stage their 256 groups (2304
  // bytes) with coalesced 16-byte loads instead of nine byte loads each.
  __shared__ __align__(16) std::uint8_t staged[256 * 9];
  const bool full_block =
      (std::size_t{blockIdx.x} + 1) * blockDim.x <= total_groups;
  if (full_block) {
    const uint4* src = reinterpret_cast<const uint4*>(
        in + std::size_t{blockIdx.x} * blockDim.x * 9);
    if (threadIdx.x < 144) {
      reinterpret_cast<uint4*>(staged)[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
  } else if (g >= total_groups) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_n = cols / kNpuTileN;
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
  const std::uint32_t rib = gi & 7;
  const std::uint32_t bc = (gi >> 3) & 1;
  const std::uint32_t br = (gi >> 4) & 1;
  const std::uint32_t sc = (gi >> 5) & 7;
  const std::uint32_t sr = gi >> 8;
  const std::size_t row =
      std::size_t{tile_row} * kNpuTileRowsC + (sr * 2 + br) * 8 + rib;
  const std::uint32_t col = tile_col * kNpuTileN + (sc * 2 + bc) * 8;
  if (row >= tokens || (valid_cols != 0 && col >= valid_cols)) {
    return;
  }
  const std::uint8_t* p = full_block ? staged + threadIdx.x * 9 : in + g * 9;
  const float mult = ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F;
  __half r[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    r[i] = __float2half(static_cast<float>(static_cast<std::int8_t>(p[1 + i])) *
                        mult);
  }
  *reinterpret_cast<uint4*>(out + row * out_pitch + col0 + col) =
      *reinterpret_cast<const uint4*>(r);
}

/// silu(gate) * up straight from two C tile streams, F16 rows of valid_cols
/// (tokens x valid_cols): the shared expert's activation without the F32 rows
/// in between.
__global__ void NpuSwigluKernel(const std::uint8_t* __restrict__ gate_in,
                                const std::uint8_t* __restrict__ up_in,
                                const std::uint8_t* __restrict__ gate_lo,
                                const std::uint8_t* __restrict__ up_lo,
                                __half* __restrict__ out, std::uint32_t tokens,
                                std::uint32_t cols, std::uint32_t valid_cols,
                                std::size_t out_pitch, std::uint32_t out_col0) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (g >= std::size_t{NpuPaddedRows(tokens)} * cols / 8) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kNpuTileRowsC * kNpuTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_n = cols / kNpuTileN;
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
  const std::uint32_t rib = gi & 7;
  const std::uint32_t bc = (gi >> 3) & 1;
  const std::uint32_t br = (gi >> 4) & 1;
  const std::uint32_t sc = (gi >> 5) & 7;
  const std::uint32_t sr = gi >> 8;
  const std::size_t row =
      std::size_t{tile_row} * kNpuTileRowsC + (sr * 2 + br) * 8 + rib;
  const std::uint32_t col = tile_col * kNpuTileN + (sc * 2 + bc) * 8;
  if (row >= tokens || col >= valid_cols) {
    return;
  }
  const std::uint8_t* pg = gate_in + g * 9;
  const std::uint8_t* pu = up_in + g * 9;
  const float mg = ldexpf(1.0F, static_cast<int>(pg[0]) - 127) / 64.0F;
  const float mu = ldexpf(1.0F, static_cast<int>(pu[0]) - 127) / 64.0F;
  const std::uint8_t* pgl = gate_lo != nullptr ? gate_lo + g * 9 : pg;
  const std::uint8_t* pul = up_lo != nullptr ? up_lo + g * 9 : pu;
  const float mgl = ldexpf(1.0F, static_cast<int>(pgl[0]) - 127) / 64.0F;
  const float mul = ldexpf(1.0F, static_cast<int>(pul[0]) - 127) / 64.0F;
  __half2 packed[4];
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float g0 = static_cast<float>(static_cast<std::int8_t>(pg[1 + i])) * mg;
    float g1 = static_cast<float>(static_cast<std::int8_t>(pg[2 + i])) * mg;
    float u0 = static_cast<float>(static_cast<std::int8_t>(pu[1 + i])) * mu;
    float u1 = static_cast<float>(static_cast<std::int8_t>(pu[2 + i])) * mu;
    if (gate_lo != nullptr) {
      g0 += static_cast<float>(static_cast<std::int8_t>(pgl[1 + i])) * mgl;
      g1 += static_cast<float>(static_cast<std::int8_t>(pgl[2 + i])) * mgl;
      u0 += static_cast<float>(static_cast<std::int8_t>(pul[1 + i])) * mul;
      u1 += static_cast<float>(static_cast<std::int8_t>(pul[2 + i])) * mul;
    }
    packed[i / 2] = __floats2half2_rn(SiluF(g0) * u0, SiluF(g1) * u1);
  }
  *reinterpret_cast<uint4*>(
      out + row * (out_pitch != 0 ? out_pitch : valid_cols) + out_col0 + col) =
      *reinterpret_cast<const uint4*>(packed);
}

void NpuSwiglu(const void* gate, const void* up, const void* gate_lo,
               const void* up_lo, __half* out, std::uint32_t tokens,
               std::uint32_t cols, std::uint32_t valid_cols, hipStream_t stream,
               std::size_t out_pitch, std::uint32_t out_col0) {
  const std::size_t groups = std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  hipLaunchKernelGGL(NpuSwigluKernel, dim3(Blocks(groups)), dim3(kThreads), 0,
                     stream, static_cast<const std::uint8_t*>(gate),
                     static_cast<const std::uint8_t*>(up),
                     static_cast<const std::uint8_t*>(gate_lo),
                     static_cast<const std::uint8_t*>(up_lo), out, tokens, cols,
                     valid_cols, out_pitch, out_col0);
}

void NpuEncodeActivations(const __half* x, std::size_t ldx,
                          std::uint32_t tokens, std::uint32_t k_slice,
                          std::uint32_t k_offset, std::uint32_t k_valid,
                          void* dst, hipStream_t stream, bool residual) {
  const dim3 grid(((tokens + kNpuTileM - 1) / kNpuTileM) *
                  (k_slice / kNpuTileK));
  if (residual) {
    hipLaunchKernelGGL(NpuEncodeActivationsKernel<true>, grid, dim3(256), 0,
                       stream, x, static_cast<std::uint8_t*>(dst), k_slice,
                       k_offset, k_valid, ldx, tokens);
    return;
  }
  hipLaunchKernelGGL(NpuEncodeActivationsKernel<false>, grid, dim3(256), 0,
                     stream, x, static_cast<std::uint8_t*>(dst), k_slice,
                     k_offset, k_valid, ldx, tokens);
}

void NpuEncodeWeights(const void* q8, std::uint32_t k_total, std::uint32_t row0,
                      std::uint32_t cols, std::uint32_t k_slice,
                      std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                      hipStream_t stream) {
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(
      NpuEncodeWeightsQ8Kernel, dim3(Blocks(groups)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(q8), static_cast<std::uint8_t*>(dst), row0,
      cols, k_slice, k_offset, k_valid, k_total);
}

void NpuEncodeWeightsQuant(const void* weights, std::uint32_t type,
                           std::uint32_t k_total, std::uint32_t row0,
                           std::uint32_t cols, std::uint32_t k_slice,
                           std::uint32_t k_offset, std::uint32_t k_valid,
                           void* dst, hipStream_t stream) {
  const std::size_t row_bytes = gufo::core::QuantizedRowBytes(
      static_cast<gufo::core::GgmlType>(type), k_total);
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(
      NpuEncodeWeightsQuantKernel, dim3(Blocks(groups)), dim3(kThreads), 0,
      stream, static_cast<const std::uint8_t*>(weights), type, row_bytes,
      static_cast<std::uint8_t*>(dst), row0, cols, k_slice, k_offset, k_valid);
}

void EmbedTokensQuant(const void* table, std::uint32_t type,
                      const std::int32_t* tokens, float* res,
                      std::uint32_t n_tokens, std::uint32_t hidden,
                      std::uint32_t streams, hipStream_t stream) {
  const std::size_t row_bytes = gufo::core::QuantizedRowBytes(
      static_cast<gufo::core::GgmlType>(type), hidden);
  hipLaunchKernelGGL(EmbedQuantKernel, dim3(n_tokens), dim3(128), 0, stream,
                     static_cast<const std::uint8_t*>(table), type, row_bytes,
                     tokens, res, hidden, streams);
}

void DequantRowsToHalf(const void* weights, std::uint32_t type, std::uint32_t k,
                       std::size_t rows, __half* out, hipStream_t stream) {
  const std::size_t row_bytes = gufo::core::QuantizedRowBytes(
      static_cast<gufo::core::GgmlType>(type), k);
  const std::size_t groups = rows * (k / 16);
  hipLaunchKernelGGL(
      DequantRowsHalfKernel, dim3(Blocks(groups)), dim3(kThreads), 0, stream,
      static_cast<const std::uint8_t*>(weights), type, row_bytes, rows, k, out);
}

void RequantToQ8_0(const void* src, std::uint32_t type, std::uint32_t k,
                   std::size_t rows, void* dst, hipStream_t stream) {
  const std::size_t row_bytes = gufo::core::QuantizedRowBytes(
      static_cast<gufo::core::GgmlType>(type), k);
  const std::size_t blocks = rows * (k / 32);
  hipLaunchKernelGGL(RequantToQ8_0Kernel, dim3(Blocks(blocks)), dim3(kThreads),
                     0, stream, static_cast<const std::uint8_t*>(src), type,
                     row_bytes, static_cast<std::uint8_t*>(dst), rows, k);
}

void NpuDecodeOutput(const void* src, float* out, std::uint32_t tokens,
                     std::uint32_t cols, std::size_t out_pitch,
                     std::uint32_t col0, bool accumulate, hipStream_t stream,
                     std::uint32_t valid_cols) {
  const std::size_t groups = std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  hipLaunchKernelGGL(NpuDecodeOutputKernel, dim3(Blocks(groups)),
                     dim3(kThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src), out, tokens, cols,
                     out_pitch, col0, accumulate, valid_cols);
}

void NpuDecodeOutputHalf(const void* src, __half* out, std::uint32_t tokens,
                         std::uint32_t cols, std::size_t out_pitch,
                         std::uint32_t col0, hipStream_t stream,
                         std::uint32_t valid_cols) {
  const std::size_t groups = std::size_t{NpuPaddedRows(tokens)} * cols / 8;
  hipLaunchKernelGGL(NpuDecodeOutputHalfKernel, dim3(Blocks(groups)),
                     dim3(kThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src), out, tokens, cols,
                     out_pitch, col0, valid_cols);
}

void NpuDecodeStreamRows(const std::uint8_t* const* streams,
                         std::uint32_t stream_stride,
                         std::uint32_t stream_tokens, float* out,
                         std::uint32_t row0, std::uint32_t rows,
                         std::uint32_t cols, std::size_t out_pitch,
                         std::uint32_t col0, hipStream_t stream) {
  if (streams == nullptr || stream_stride == 0 || stream_tokens == 0 ||
      rows == 0 || cols == 0) {
    return;
  }
  hipLaunchKernelGGL(NpuDecodeStreamRowsKernel, dim3(Blocks(cols), rows),
                     dim3(kThreads), 0, stream, streams, stream_stride,
                     stream_tokens, out, row0, rows, cols, out_pitch, col0);
}

void SsmConv4Streams(const std::uint8_t* const* streams,
                     std::uint32_t stream_stride, std::uint32_t stream_tokens,
                     const float* w, float* conv_state, void* out,
                     std::uint32_t n_tokens, std::uint32_t channels,
                     hipStream_t stream, bool half_out) {
  if (streams == nullptr || stream_stride == 0 || stream_tokens == 0 ||
      n_tokens == 0 || channels == 0) {
    return;
  }
  if (n_tokens % kStreamConvTokens == 0 && channels % 8 == 0 &&
      stream_tokens % kStreamConvTokens == 0) {
    const dim3 grid(Blocks(channels / 8), n_tokens / kStreamConvTokens);
    if (half_out) {
      hipLaunchKernelGGL(SsmConv4StreamsV2Kernel<true>, grid, dim3(kThreads), 0,
                         stream, streams, stream_stride, stream_tokens, w,
                         conv_state, out, n_tokens, channels);
    } else {
      hipLaunchKernelGGL(SsmConv4StreamsV2Kernel<false>, grid, dim3(kThreads),
                         0, stream, streams, stream_stride, stream_tokens, w,
                         conv_state, out, n_tokens, channels);
    }
    return;
  }
  hipLaunchKernelGGL(
      SsmConv4StreamsKernel,
      dim3(Blocks(channels),
           (n_tokens + kSsmConvTokensPerThread - 1) / kSsmConvTokensPerThread),
      dim3(kThreads), 0, stream, streams, stream_stride, stream_tokens, w,
      conv_state, static_cast<float*>(out), n_tokens, channels);
}

/// One thread re-encodes one Q8_0 block as Q5_1 with ggml's reference
/// quantizer: 32 levels over the block's own [min, max].
__global__ void RequantQ8ToQ5_1Kernel(const Q8_0Block* __restrict__ src,
                                      Q5_1Block* __restrict__ dst,
                                      std::size_t blocks) {
  const std::size_t b = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const Q8_0Block in = src[b];
  const float scale = __half2float(in.d);
  float x[32];
  float lo = INFINITY;
  float hi = -INFINITY;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    x[j] = scale * static_cast<float>(in.qs[j]);
    lo = fminf(lo, x[j]);
    hi = fmaxf(hi, x[j]);
  }
  const float d = (hi - lo) / 31.0F;
  const float inv = d != 0.0F ? 1.0F / d : 0.0F;
  Q5_1Block out;
  out.d = __float2half(d);
  out.m = __float2half(lo);
  out.qh = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const auto q0 = static_cast<std::uint32_t>((x[j] - lo) * inv + 0.5F);
    const auto q1 = static_cast<std::uint32_t>((x[j + 16] - lo) * inv + 0.5F);
    out.qs[j] = static_cast<std::uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
    out.qh |= ((q0 & 0x10U) >> 4U) << j;
    out.qh |= ((q1 & 0x10U) >> 4U) << (j + 16);
  }
  dst[b] = out;
}

bool RequantQ8_0ToQ5_1(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream) {
  if (blocks == 0) {
    return false;
  }
  hipLaunchKernelGGL(
      RequantQ8ToQ5_1Kernel, dim3(Blocks(blocks)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(src), static_cast<Q5_1Block*>(dst), blocks);
  return hipGetLastError() == hipSuccess;
}

/// One thread re-encodes one Q8_0 block as Q4_1. The scale is searched: for
/// each candidate step the levels are rounded, then the step and minimum are
/// refitted by least squares and the lowest squared error wins, which is
/// markedly closer to the source than the plain [min, max] mapping.
__global__ void RequantQ8ToQ4_1Kernel(const Q8_0Block* __restrict__ src,
                                      Q4_1Block* __restrict__ dst,
                                      std::size_t blocks) {
  constexpr int kCandidates = 24;
  const std::size_t b = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const Q8_0Block in = src[b];
  const float scale = __half2float(in.d);
  float x[32];
  float lo = INFINITY;
  float hi = -INFINITY;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    x[j] = scale * static_cast<float>(in.qs[j]);
    lo = fminf(lo, x[j]);
    hi = fmaxf(hi, x[j]);
  }
  float best_d = (hi - lo) / 15.0F;
  float best_m = lo;
  if (hi > lo) {
    float best_err = INFINITY;
    for (int c = 0; c < kCandidates; ++c) {
      const float iscale =
          (15.0F + 0.1F * static_cast<float>(c - 8)) / (hi - lo);
      float sl = 0.0F, sl2 = 0.0F, sx = 0.0F, slx = 0.0F;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float l =
            fminf(15.0F, fmaxf(0.0F, floorf((x[j] - lo) * iscale + 0.5F)));
        sl += l;
        sl2 += l * l;
        sx += x[j];
        slx += l * x[j];
      }
      const float det = 32.0F * sl2 - sl * sl;
      if (det <= 0.0F) {
        continue;
      }
      float d = (32.0F * slx - sl * sx) / det;
      float m = (sx - d * sl) / 32.0F;
      d = __half2float(__float2half(d));
      m = __half2float(__float2half(m));
      float err = 0.0F;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const float l =
            fminf(15.0F, fmaxf(0.0F, floorf((x[j] - lo) * iscale + 0.5F)));
        const float r = x[j] - (d * l + m);
        err += r * r;
      }
      if (err < best_err) {
        best_err = err;
        best_d = d;
        best_m = m;
      }
    }
  }
  const float inv = best_d != 0.0F ? 1.0F / best_d : 0.0F;
  Q4_1Block out;
  out.d = __float2half(best_d);
  out.m = __float2half(best_m);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const auto q0 = static_cast<std::uint32_t>(
        fminf(15.0F, fmaxf(0.0F, floorf((x[j] - best_m) * inv + 0.5F))));
    const auto q1 = static_cast<std::uint32_t>(
        fminf(15.0F, fmaxf(0.0F, floorf((x[j + 16] - best_m) * inv + 0.5F))));
    out.qs[j] = static_cast<std::uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
  }
  dst[b] = out;
}

bool RequantQ8_0ToQ4_1(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream) {
  if (blocks == 0) {
    return false;
  }
  hipLaunchKernelGGL(
      RequantQ8ToQ4_1Kernel, dim3(Blocks(blocks)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(src), static_cast<Q4_1Block*>(dst), blocks);
  return hipGetLastError() == hipSuccess;
}

__global__ void DetileQ8_0Kernel(const std::uint8_t* tiled, std::uint8_t* dst,
                                 std::uint32_t rows, std::uint32_t kblocks) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * kblocks;
  if (index >= total) {
    return;
  }
  const std::uint32_t row = static_cast<std::uint32_t>(index / kblocks);
  const std::uint32_t kb = static_cast<std::uint32_t>(index % kblocks);
  const std::uint64_t group_bytes = 136ULL * kblocks;
  const std::uint8_t* group = tiled + (row / 4) * group_bytes;
  const std::uint32_t lane = kb * 4 + (row % 4);
  const std::uint16_t scale =
      *reinterpret_cast<const std::uint16_t*>(group + lane * 2ULL);
  const uint4* codes =
      reinterpret_cast<const uint4*>(group + 8ULL * kblocks + lane * 32ULL);
  const uint4 lo = codes[0];
  const uint4 hi = codes[1];
  auto* out = reinterpret_cast<std::uint16_t*>(dst + index * 34ULL);
  out[0] = scale;
  const std::uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w,
                                  hi.x, hi.y, hi.z, hi.w};
  for (int i = 0; i < 8; ++i) {
    out[1 + 2 * i] = static_cast<std::uint16_t>(words[i] & 0xFFFFU);
    out[2 + 2 * i] = static_cast<std::uint16_t>(words[i] >> 16U);
  }
}

bool DetileQ8_0(const void* tiled, void* dst, std::uint32_t rows,
                std::uint32_t cols, hipStream_t stream) {
  constexpr std::uint32_t kThreadsPerBlock = 256;
  if (rows == 0 || rows % 4 != 0 || cols == 0 || cols % 64 != 0) {
    return false;
  }
  const std::uint32_t kblocks = cols / 32;
  const std::uint64_t total = static_cast<std::uint64_t>(rows) * kblocks;
  hipLaunchKernelGGL(DetileQ8_0Kernel,
                     dim3(static_cast<std::uint32_t>(
                         (total + kThreadsPerBlock - 1) / kThreadsPerBlock)),
                     dim3(kThreadsPerBlock), 0, stream,
                     static_cast<const std::uint8_t*>(tiled),
                     static_cast<std::uint8_t*>(dst), rows, kblocks);
  return hipGetLastError() == hipSuccess;
}

bool DenseHalfWeightGemmWide(const __half* w, const __half* x, float* out,
                             std::size_t batch, std::size_t m, std::size_t k,
                             hipStream_t stream) {
  if (batch < 1024 || m == 0 || k == 0 || k % 32 != 0 || m > 16384) {
    return DenseHalfWeightGemm(w, x, out, batch, m, k, stream, 0);
  }
  constexpr int kWideBM = 256;
  constexpr int kBN = 128;
  const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                  static_cast<unsigned int>((m + kWideBM - 1) / kWideBM));
  // Eight row waves per weight fragment, with row tiles grouped per token
  // tile: 16 to 39 TFLOPS on the 5120 x 2560 and 2560 x 5120 projections.
  if (m == 2560) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 2, false,
                                           false, false, true, false>),
                       grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, 0);
  } else {
    hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 1, false,
                                           false, false, true, false>),
                       grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, 0);
  }
  return true;
}

bool DenseHalfWeightGemm(const __half* w, const __half* x, float* out,
                         std::size_t batch, std::size_t m, std::size_t k,
                         hipStream_t stream, std::size_t ldx) {
  return LaunchDenseF16Gemm<true>(w, x, out, batch, m, k, stream, ldx);
}

bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  // Four blocks, one per K rotation class, cover each 512 tokens.
  hipLaunchKernelGGL((DenseF16GEMMKernel<64, 128, 2, 2, 4, 1, false, false,
                                         false, false, false, true>),
                     dim3(((batch + 511) / 512) * 4, (m + 63) / 64),
                     dim3(kThreads), 0, stream, w,
                     static_cast<const __half*>(x), out, batch, m, k);
  return true;
}

bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, std::uint32_t checkpoint_tokens,
                     bool half_weights, std::uint32_t gpu_rows) {
  if (gpu_rows == 0) {
    gpu_rows = m;
  }
  const bool shape_ok =
      (k == 2560 && channels == 10240 && (m == 16384 || m == channels)) ||
      (k == 2048 && channels == 8192 && (m == 12288 || m == channels));
  if (n_tokens == 0 || !shape_ok || kernel != kSsmConvTaps || gpu_rows > m ||
      gpu_rows == 0 || gpu_rows % 256 != 0) {
    return false;
  }
  // Channels past gpu_rows come from the NPU; SsmConvTail convolves them.
  const std::uint32_t conv_channels = std::min(gpu_rows, channels);
  // Row-tile pairs per token tile in launch order (-0.9 %).
  if (half_weights) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 4, false, true,
                                           false, true, false>),
                       dim3((n_tokens + 127) / 128, gpu_rows / 256),
                       dim3(kThreads), 0, stream, w, x, qkvz, n_tokens, m, k,
                       nullptr, nullptr, nullptr, conv_w, convolved,
                       AttentionProjectionOutput{}, checkpoint_tokens);
  } else {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 4, false, true>),
                       dim3((n_tokens + 127) / 128, gpu_rows / 256),
                       dim3(kThreads), 0, stream, w, x, qkvz, n_tokens, m, k,
                       nullptr, nullptr, nullptr, conv_w, convolved,
                       AttentionProjectionOutput{}, checkpoint_tokens);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(conv_channels),
           (n_tokens + kSsmProjectionTileTokens - 1) / kSsmProjectionTileTokens,
           3),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

void SsmConvTail(const float* qkvz, const float* conv_w, const float* history,
                 float* convolved, std::uint32_t n_tokens,
                 std::uint32_t channels, std::uint32_t stride,
                 std::uint32_t c_begin, hipStream_t stream) {
  hipLaunchKernelGGL(
      SsmConvRangeKernel,
      dim3(Blocks(channels - c_begin),
           (n_tokens + kSsmConvTokensPerThread - 1) / kSsmConvTokensPerThread),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, stride, c_begin);
}

template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  if constexpr (type == WeightType::kF32 || type == WeightType::kF16 ||
                type == WeightType::kBF16) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmKernel<type, 8, true>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kQ6_K:
      return SmallGemmForType<WeightType::kQ6_K>(w, x, out, n_tokens, m, k,
                                                 stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(PleGateKernel, dim3(n_tokens, streams), dim3(kThreads), 0,
                     stream, key_n, query_n, value, gated, hidden, streams);
}

void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream) {
  const std::uint32_t hist = (kernel - 1) * dilation;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  hipLaunchKernelGGL(PleConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, in, w, history, out, n_tokens, channels, kernel,
                     dilation, hist);
  if (snapshots.rows[0] != nullptr && n_tokens > 1) {
    const std::size_t saved = static_cast<std::size_t>(n_tokens - 1) * channels;
    hipLaunchKernelGGL(RollingSnapshotKernel, dim3(Blocks(saved * hist)),
                       dim3(kThreads), 0, stream, in, channels, history,
                       snapshots, n_tokens - 1, channels, hist);
  }
  // Device copies stay kernels: a copy engine transfer is not reliably
  // ordered behind the kernels on this stream.
  const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
  hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                     dim3(kThreads), 0, stream, in, channels, history,
                     history_scratch, n_tokens, channels, hist);
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                     stream, history_scratch, history, hist_count);
}

void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(PleInjectKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, res, gated, conv, count);
}

void RestoreGdnState(float* state, RollbackRows snapshots, std::uint32_t keep,
                     std::uint32_t k_heads, std::uint32_t v_heads,
                     hipStream_t stream) {
  const auto count = std::size_t{v_heads} * kGdnDim * kGdnDim;
  RestoreGdnStateKernel<<<(count + 255) / 256, 256, 0, stream>>>(
      state, snapshots, keep, k_heads, v_heads);
}

bool RestoreGdnLayers(const GdnRestoreLayers& layers, std::uint32_t keep,
                      std::uint32_t k_heads, std::uint32_t v_heads,
                      std::uint32_t conv_elems, hipStream_t stream) {
  if (layers.count == 0)
    return true;
  if (conv_elems % 4 != 0 || layers.count > GdnRestoreLayers::kMax)
    return false;
  for (int l = 0; l < layers.count; ++l) {
    for (const void* p : {static_cast<const void*>(layers.state[l]),
                          static_cast<const void*>(layers.rows[l].rows[0]),
                          static_cast<const void*>(layers.conv[l]),
                          static_cast<const void*>(layers.conv_src[l])}) {
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0)
        return false;
    }
  }
  const std::size_t items =
      std::size_t{v_heads} * kGdnDim * kGdnDim / 4 + conv_elems / 4;
  RestoreGdnLayersKernel<<<dim3((items + 255) / 256, layers.count), 256, 0,
                           stream>>>(layers, keep, k_heads, v_heads,
                                     conv_elems);
  return true;
}

void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream) {
  hipLaunchKernelGGL(HistoryShiftKernel,
                     dim3(Blocks(std::size_t{history_rows} * channels)),
                     dim3(kThreads), 0, stream, in, stride, history,
                     destination, tokens, channels, history_rows);
}

// ---------------------------------------------------------------------------
// Chunked (WY form) gated delta rule for the whole-projection prefill: the
// state-independent products of every 64-token chunk (K K^T, Q K^T and the
// inverse of the unit lower-triangular system) are computed for all chunks
// in parallel, then one sequential kernel per head group runs matrix
// products per chunk. S <- g S (I - b k k^T) + b v k^T, o = S q. The F16
// operands give about 6e-4 relative error against the exact recurrence.
constexpr int kGd = 128;
constexpr int kGkh = 16;
constexpr int kGhMax = 48;
constexpr int kGc = 64;

constexpr std::size_t GdnChunkScratchBytes(std::size_t n_tokens) {
  const std::size_t chunks = n_tokens / kGc;
  return chunks * (std::size_t{kGkh} * 3 * kGc * kGd * 2 +  // K, Q, K^T
                   std::size_t{kGkh} * 2 * kGc * kGc * 2 +  // KK, QK
                   std::size_t{kGhMax} * 2 * kGc * kGc * 2 +   // X, M
                   std::size_t{kGhMax} * 2 * kGc * 4);         // G, w
}

std::size_t GdnChunkScratchBytesFor(std::size_t n_tokens) {
  return GdnChunkScratchBytes(n_tokens);
}

template<int kGh>
__global__ __launch_bounds__(256) void GdnChunkNormKernel(
    const __half* __restrict__ conv, float eps, __half* __restrict__ khat,
    __half* __restrict__ khat_t, __half* __restrict__ qhat,
    __half* __restrict__ kkmat, __half* __restrict__ qkmat) {
  constexpr int kGch = 2 * kGkh * kGd + kGh * kGd;
  __shared__ __attribute__((aligned(16))) __half tile[kGc][kGd + 8];
  __shared__ __attribute__((aligned(16))) __half qtile[kGc][kGd + 8];
  __shared__ float s_scale[kGc][2];
  const int kh = blockIdx.x;
  const int chunk = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const size_t base = (static_cast<size_t>(chunk) * kGkh + kh);
  // Raw K and Q rows of the chunk into LDS.
  for (int idx = tid; idx < kGc * (kGd / 8); idx += 256) {
    const int c = idx / (kGd / 8), i8 = (idx % (kGd / 8)) * 8;
    const std::size_t row = static_cast<std::size_t>(chunk) * kGc + c;
    *reinterpret_cast<uint4*>(&tile[c][i8]) = *reinterpret_cast<const uint4*>(
        conv + row * kGch + (kGkh + kh) * kGd + i8);
    *reinterpret_cast<uint4*>(&qtile[c][i8]) =
        *reinterpret_cast<const uint4*>(conv + row * kGch + kh * kGd + i8);
  }
  __syncthreads();
  // inv_k and q_scale per token (the GdnPrepKq arithmetic): wave w takes
  // tokens w, w + 8, ...
  for (int c = wave; c < kGc; c += 8) {
    float ks = 0.f, qs = 0.f;
    for (int i = lane; i < kGd; i += 32) {
      const float k = __half2float(tile[c][i]);
      const float q = __half2float(qtile[c][i]);
      ks += k * k;
      qs += q * q;
    }
    for (int o = 16; o > 0; o >>= 1) {
      ks += __shfl_xor(ks, o);
      qs += __shfl_xor(qs, o);
    }
    if (lane == 0) {
      s_scale[c][0] = rsqrtf(ks + eps);
      s_scale[c][1] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(kGd));
    }
  }
  __syncthreads();
  for (int idx = tid; idx < kGc * (kGd / 8); idx += 256) {
    const int c = idx / (kGd / 8), i8 = (idx % (kGd / 8)) * 8;
    const float sk = s_scale[c][0], sq = s_scale[c][1];
    __half ko[8], qo[8];
    for (int e = 0; e < 8; ++e) {
      ko[e] = __float2half_rn(__half2float(tile[c][i8 + e]) * sk);
      qo[e] = __float2half_rn(__half2float(qtile[c][i8 + e]) * sq);
    }
    *reinterpret_cast<uint4*>(&tile[c][i8]) =
        *reinterpret_cast<const uint4*>(ko);
    *reinterpret_cast<uint4*>(&qtile[c][i8]) =
        *reinterpret_cast<const uint4*>(qo);
    *reinterpret_cast<uint4*>(khat + base * kGc * kGd + c * kGd + i8) =
        *reinterpret_cast<const uint4*>(ko);
    *reinterpret_cast<uint4*>(qhat + base * kGc * kGd + c * kGd + i8) =
        *reinterpret_cast<const uint4*>(qo);
  }
  __syncthreads();
  // K^T rows for the state update.
  for (int idx = tid; idx < kGd * (kGc / 8); idx += 256) {
    const int i = idx % kGd, c8 = (idx / kGd) * 8;
    __half out[8];
    for (int e = 0; e < 8; ++e)
      out[e] = tile[c8 + e][i];
    *reinterpret_cast<uint4*>(khat_t + base * kGc * kGd + i * kGc + c8) =
        *reinterpret_cast<const uint4*>(out);
  }
  // Raw products KK = K K^T and QK = Q K^T (F16), 16 tiles over 8 waves.
  for (int tl = wave; tl < 16; tl += 8) {
    const int ta = tl / 4, tb = tl % 4;
    v8f kk = {}, qk = {};
#pragma unroll
    for (int it = 0; it < kGd / 16; ++it) {
      v16h fa =
          *reinterpret_cast<const v16h*>(&tile[ta * 16 + (lane & 15)][it * 16]);
      v16h fq = *reinterpret_cast<const v16h*>(
          &qtile[ta * 16 + (lane & 15)][it * 16]);
      v16h fb =
          *reinterpret_cast<const v16h*>(&tile[tb * 16 + (lane & 15)][it * 16]);
      kk = Wmma(fa, fb, kk);
      qk = Wmma(fq, fb, qk);
    }
    for (int r = 0; r < 8; ++r) {
      const int a = ta * 16 + 2 * r + (lane >> 4);
      const int b = tb * 16 + (lane & 15);
      kkmat[(base * kGc + a) * kGc + b] = __float2half_rn(kk[r]);
      qkmat[(base * kGc + a) * kGc + b] = __float2half_rn(qk[r]);
    }
  }
}

// P1
template<int kGh>
__global__ __launch_bounds__(256) void GdnChunkPrepKernel(
    const __half* __restrict__ kkmat, const __half* __restrict__ qkmat,
    const float* __restrict__ ab, __half* __restrict__ xmat,
    __half* __restrict__ mmat, float* __restrict__ gvec,
    float* __restrict__ wvec) {
  constexpr int kGch = 2 * kGkh * kGd + kGh * kGd;
  __shared__ float s_a[kGc][kGc + 1];
  __shared__ float s_y[kGc][kGc + 1];
  __shared__ float s_lg[kGc];
  __shared__ float s_beta[kGc];
  const int h = blockIdx.x;
  const int chunk = blockIdx.y;
  const int kh = h % kGkh;
  const int tid = threadIdx.x;
  const size_t kq_base = (static_cast<size_t>(chunk) * kGkh + kh) * kGc * kGc;
  const size_t out_base = (static_cast<size_t>(chunk) * kGh + h);

  if (tid < kGc) {
    const int t = chunk * kGc + tid;
    const float* p = ab + (static_cast<size_t>(t) * kGh + h) * 2;
    s_lg[tid] = logf(fmaxf(p[0], 1e-30f));
    s_beta[tid] = p[1];
  }
  __syncthreads();
  if (tid < 32) {  // inclusive scan of the 64 log decays by one wave
    float v0 = s_lg[tid], v1 = s_lg[tid + 32];
    for (int o = 1; o < 32; o <<= 1) {
      const float n0 = __shfl_up(v0, o), n1 = __shfl_up(v1, o);
      if (tid >= o) {
        v0 += n0;
        v1 += n1;
      }
    }
    const float tail = __shfl(v0, 31);
    s_lg[tid] = v0;
    s_lg[tid + 32] = v1 + tail;
  }
  __syncthreads();
  if (tid < kGc) {
    gvec[out_base * kGc + tid] = expf(s_lg[tid]);
    wvec[out_base * kGc + tid] = expf(s_lg[kGc - 1] - s_lg[tid]);
  }
  // Decay-weighted A (strictly lower) and M (lower) from the raw products,
  // eight consecutive columns per thread.
  for (int idx = tid; idx < kGc * (kGc / 8); idx += 256) {
    const int a = idx / (kGc / 8), b8 = (idx % (kGc / 8)) * 8;
    const uint4 kk4 =
        *reinterpret_cast<const uint4*>(kkmat + kq_base + a * kGc + b8);
    const uint4 qk4 =
        *reinterpret_cast<const uint4*>(qkmat + kq_base + a * kGc + b8);
    const __half* kk = reinterpret_cast<const __half*>(&kk4);
    const __half* qk = reinterpret_cast<const __half*>(&qk4);
    __half mo[8];
    for (int e = 0; e < 8; ++e) {
      const int b = b8 + e;
      const float dij = b <= a ? expf(s_lg[a] - s_lg[b]) : 0.f;
      s_a[a][b] = b < a ? s_beta[a] * __half2float(kk[e]) * dij : 0.f;
      mo[e] = __float2half_rn(__half2float(qk[e]) * dij);
    }
    *reinterpret_cast<uint4*>(mmat + (out_base * kGc + a) * kGc + b8) =
        *reinterpret_cast<const uint4*>(mo);
  }
  __syncthreads();
  // Y = (I + A)^-1 by 16x16 blocks. L = I + A lives in s_a (identity added),
  // Y in s_y (zero above the diagonal blocks).
  for (int idx = tid; idx < kGc * kGc; idx += 256) {
    const int i = idx / kGc, c = idx % kGc;
    if (i == c)
      s_a[i][c] += 1.f;
    s_y[i][c] = 0.f;
  }
  __syncthreads();
  if (tid < kGc) {  // diagonal blocks: thread = column within block
    const int b = tid / 16, cc = tid % 16, o = b * 16;
    float y[16];
    for (int i = 0; i < 16; ++i) {
      float acc = i == cc ? 1.f : 0.f;
      if (i > cc) {
        float sum = 0.f;
        for (int m = cc; m < i; ++m)
          sum += s_a[o + i][o + m] * y[m];
        acc = -sum;
      } else if (i < cc) {
        acc = 0.f;
      }
      y[i] = acc;
      s_y[o + i][o + cc] = acc;
    }
  }
  __syncthreads();
  __shared__ float s_z[3][16][16];
  for (int d = 1; d < 4; ++d) {
    const int pairs = 4 - d;
    // Z_ij = sum_{m=j}^{i-1} L_im Y_mj, one element per thread and pair.
    for (int e = tid; e < pairs * 256; e += 256) {
      const int pr = e / 256, r = (e / 16) % 16, c = e % 16;
      const int j = pr, i = pr + d;
      float sum = 0.f;
      for (int m = j; m < i; ++m)
        for (int k = 0; k < 16; ++k)
          sum += s_a[i * 16 + r][m * 16 + k] * s_y[m * 16 + k][j * 16 + c];
      s_z[pr][r][c] = sum;
    }
    __syncthreads();
    for (int e = tid; e < pairs * 256; e += 256) {
      const int pr = e / 256, r = (e / 16) % 16, c = e % 16;
      const int j = pr, i = pr + d;
      float sum = 0.f;
      for (int k = 0; k < 16; ++k)
        sum += s_y[i * 16 + r][i * 16 + k] * s_z[pr][k][c];
      s_y[i * 16 + r][j * 16 + c] = -sum;
    }
    __syncthreads();
  }
  for (int idx = tid; idx < kGc * kGc; idx += 256) {
    const int i = idx / kGc, c = idx % kGc;
    xmat[(out_base * kGc + i) * kGc + c] =
        __float2half_rn(s_y[i][c] * s_beta[c]);
  }
}

// P2
template<int JG, int kGh>
__global__ __launch_bounds__(256) void GdnChunkScanKernel(
    const __half* __restrict__ conv, const __half* __restrict__ khat,
    const __half* __restrict__ khat_t, const __half* __restrict__ qhat,
    const __half* __restrict__ xmat, const __half* __restrict__ mmat,
    const float* __restrict__ gvec, const float* __restrict__ wvec,
    float* __restrict__ state, __half* __restrict__ raw, int n_chunks) {
  constexpr int kGch = 2 * kGkh * kGd + kGh * kGd;
  static_assert(JG == 32 || JG == 64 || JG == 128);
  constexpr int kJT = JG / 16;   // row tiles
  constexpr int kJTH = kJT / 2;  // row tiles per wave in steps 1-4
  constexpr int kCT = kGc / 16;  // token tiles (4)
  constexpr int kIT = kGd / 16;  // key tiles (8)
  // Region A: S (F16 [j][i]) during step 1, then U^T [j][c].
  // Region B: rhs^T during step 3, then the F16 output stage.
  constexpr int kASt = kGd + 8, kBSt = kGc + 8, kOSt = JG + 8;
  constexpr int kABytes =
      JG * kASt * 2 > JG * kBSt * 2 ? JG * kASt * 2 : JG * kBSt * 2;
  constexpr int kBBytes =
      JG * kBSt * 2 > kGc * kOSt * 2 ? JG * kBSt * 2 : kGc * kOSt * 2;
  __shared__ __attribute__((aligned(16))) std::uint8_t s_region_a[kABytes];
  __shared__ __attribute__((aligned(16))) std::uint8_t s_region_b[kBBytes];
  __shared__ float s_w[kGc];
  auto* s_s = reinterpret_cast<__half*>(s_region_a);   // [JG][kASt]
  auto* s_ut = reinterpret_cast<__half*>(s_region_a);  // [JG][kBSt]
  auto* s_rt = reinterpret_cast<__half*>(s_region_b);  // [JG][kBSt]
  auto* s_os = reinterpret_cast<__half*>(s_region_b);  // [kGc][kOSt]
  const int h = blockIdx.x;
  const int j0 = blockIdx.y * JG;
  const int kh = h % kGkh;
  const int tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const int l16 = lane & 15, hf = lane >> 4;
  const int ct = wave & 3;               // token tile of steps 1-4
  const int jbase = (wave >> 2) * kJTH;  // first row tile of steps 1-4
  const int c_tok = ct * 16 + l16;       // this lane's token within the chunk

  v8f sacc[kJT];
  for (int jt = 0; jt < kJT; ++jt) {
    for (int r = 0; r < 8; ++r) {
      const int j = jt * 16 + 2 * r + hf;
      sacc[jt][r] = state[(static_cast<size_t>(h) * kGd + j0 + j) * kGd +
                          wave * 16 + l16];
    }
  }

  for (int chunk = 0; chunk < n_chunks; ++chunk) {
    const size_t kq_base = (static_cast<size_t>(chunk) * kGkh + kh) * kGc * kGd;
    const size_t xm_base = (static_cast<size_t>(chunk) * kGh + h) * kGc * kGc;
    const size_t g_base = (static_cast<size_t>(chunk) * kGh + h) * kGc;
    const size_t trow = static_cast<size_t>(chunk) * kGc + c_tok;
    // Operands independent of the state, requested before anything waits.
    v16h fx[kCT], fm[kCT];
#pragma unroll
    for (int cs = 0; cs < kCT; ++cs) {
      if (cs <= ct) {
        fx[cs] = *reinterpret_cast<const v16h*>(xmat + xm_base + c_tok * kGc +
                                                cs * 16);
        fm[cs] = *reinterpret_cast<const v16h*>(mmat + xm_base + c_tok * kGc +
                                                cs * 16);
      }
    }
    __half vv[kJTH][8];
#pragma unroll
    for (int tj = 0; tj < kJTH; ++tj)
      for (int r = 0; r < 8; ++r)
        vv[tj][r] = conv[trow * kGch + 2 * kGkh * kGd + h * kGd + j0 +
                         (jbase + tj) * 16 + 2 * r + hf];
    const float g = gvec[g_base + c_tok];
    if (tid < kGc)
      s_w[tid] = wvec[g_base + tid];
    for (int jt = 0; jt < kJT; ++jt) {
      for (int r = 0; r < 8; ++r) {
        s_s[(jt * 16 + 2 * r + hf) * kASt + wave * 16 + l16] =
            __float2half_rn(sacc[jt][r]);
      }
    }
    __syncthreads();
    if (chunk > 0) {
      for (int idx = tid; idx < kGc * (JG / 8); idx += 256) {
        const int c = idx / (JG / 8), j8 = (idx % (JG / 8)) * 8;
        *reinterpret_cast<uint4*>(
            raw + (static_cast<size_t>(chunk - 1) * kGc + c) * kGh * kGd +
            h * kGd + j0 + j8) =
            *reinterpret_cast<const uint4*>(&s_os[c * kOSt + j8]);
      }
    }

    // Step 1: P = S K^T, Q' = S Q^T for this wave's token tile and row tiles.
    v8f pt[kJTH], qa[kJTH];
    for (int tj = 0; tj < kJTH; ++tj) {
      pt[tj] = v8f{};
      qa[tj] = v8f{};
    }
#pragma unroll
    for (int it = 0; it < kIT; ++it) {
      v16h fk = *reinterpret_cast<const v16h*>(khat + kq_base + c_tok * kGd +
                                               it * 16);
      v16h fq = *reinterpret_cast<const v16h*>(qhat + kq_base + c_tok * kGd +
                                               it * 16);
#pragma unroll
      for (int tj = 0; tj < kJTH; ++tj) {
        v16h fs = *reinterpret_cast<const v16h*>(
            &s_s[((jbase + tj) * 16 + l16) * kASt + it * 16]);
        pt[tj] = Wmma(fs, fk, pt[tj]);
        qa[tj] = Wmma(fs, fq, qa[tj]);
      }
    }
    __syncthreads();  // S is dead from here: region A is reused by U^T.
    for (int tj = 0; tj < kJTH; ++tj) {
      for (int r = 0; r < 8; ++r) {
        const int j = (jbase + tj) * 16 + 2 * r + hf;
        qa[tj][r] *= g;
        s_rt[j * kBSt + c_tok] =
            __float2half_rn(__half2float(vv[tj][r]) - g * pt[tj][r]);
      }
    }
    __syncthreads();
    // Step 3: U^T = rhs^T X^T.
    v8f u[kJTH];
    for (int tj = 0; tj < kJTH; ++tj)
      u[tj] = v8f{};
#pragma unroll
    for (int cs = 0; cs < kCT; ++cs) {
      if (cs <= ct) {
#pragma unroll
        for (int tj = 0; tj < kJTH; ++tj) {
          v16h fa = *reinterpret_cast<const v16h*>(
              &s_rt[((jbase + tj) * 16 + l16) * kBSt + cs * 16]);
          u[tj] = Wmma(fa, fx[cs], u[tj]);
        }
      }
    }
    for (int tj = 0; tj < kJTH; ++tj) {
      for (int r = 0; r < 8; ++r) {
        s_ut[((jbase + tj) * 16 + 2 * r + hf) * kBSt + c_tok] =
            __float2half_rn(u[tj][r]);
      }
    }
    __syncthreads();
    // Step 4: O^T = G Q' + U^T M^T. The output stage overwrites rhs^T (dead).
#pragma unroll
    for (int cs = 0; cs < kCT; ++cs) {
      if (cs <= ct) {
#pragma unroll
        for (int tj = 0; tj < kJTH; ++tj) {
          v16h fa = *reinterpret_cast<const v16h*>(
              &s_ut[((jbase + tj) * 16 + l16) * kBSt + cs * 16]);
          qa[tj] = Wmma(fa, fm[cs], qa[tj]);
        }
      }
    }
    for (int tj = 0; tj < kJTH; ++tj) {
      for (int r = 0; r < 8; ++r) {
        s_os[c_tok * kOSt + (jbase + tj) * 16 + 2 * r + hf] =
            __float2half_rn(qa[tj][r]);
      }
    }
    // Step 5: S = Gc S + (w U)^T K, wave w owns key tile w and every row tile.
    const float gc = gvec[g_base + kGc - 1];
    v16h fkt[kGc / 16];
#pragma unroll
    for (int cs = 0; cs < kGc / 16; ++cs) {
      fkt[cs] = *reinterpret_cast<const v16h*>(
          khat_t + kq_base + (wave * 16 + l16) * kGc + cs * 16);
#pragma unroll
      for (int e = 0; e < 16; ++e)
        fkt[cs][e] = static_cast<_Float16>(static_cast<float>(fkt[cs][e]) *
                                           s_w[cs * 16 + e]);
    }
#pragma unroll
    for (int jt = 0; jt < kJT; ++jt) {
      for (int r = 0; r < 8; ++r)
        sacc[jt][r] *= gc;
#pragma unroll
      for (int cs = 0; cs < kGc / 16; ++cs) {
        v16h fa = *reinterpret_cast<const v16h*>(
            &s_ut[(jt * 16 + l16) * kBSt + cs * 16]);
        sacc[jt] = Wmma(fa, fkt[cs], sacc[jt]);
      }
    }
    __syncthreads();
  }
  for (int idx = tid; idx < kGc * (JG / 8); idx += 256) {
    const int c = idx / (JG / 8), j8 = (idx % (JG / 8)) * 8;
    *reinterpret_cast<uint4*>(
        raw + (static_cast<size_t>(n_chunks - 1) * kGc + c) * kGh * kGd +
        h * kGd + j0 + j8) =
        *reinterpret_cast<const uint4*>(&s_os[c * kOSt + j8]);
  }
  for (int jt = 0; jt < kJT; ++jt) {
    for (int r = 0; r < 8; ++r) {
      const int j = jt * 16 + 2 * r + hf;
      state[(static_cast<size_t>(h) * kGd + j0 + j) * kGd + wave * 16 + l16] =
          sacc[jt][r];
    }
  }
}

struct GdnFusedState {
  unsigned done[3];  ///< convolution, norm and recurrence blocks finished
  unsigned exited;   ///< epilogue blocks finished
};

/// A decode pass's Gated DeltaNet (one to eight rows) in one launch:
/// SsmConv4Kernel<true, false>, GdnPrepKernel, GdnKernel and
/// GdnEpilogueKernel as consecutive block ranges of one grid, each range
/// waiting for the one before it. Blocks are dispatched in index order, so a
/// waiting range never holds wave slots a range it waits for still needs.
/// Every value comes from the same body as the separate kernels (the
/// recurrence maps two of GdnKernel's 128-thread blocks to one block).
template<bool kRawHalf>
__launch_bounds__(kThreads) __global__ void GdnDecodeFusedKernel(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_out, float* qn, float* kn, float* raw, float* state, float* out,
    void* out_q8, __half* out_half, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, std::uint32_t k_heads,
    std::uint32_t v_heads, float eps, void* out_q8_1,
    std::uint32_t out_half_stride, GdnFusedState* st) {
  constexpr std::uint32_t kWaves = kThreads / 32;
  constexpr std::uint32_t kBlocksPerHead = kGdnDim * kGdnLanes / kThreads;
  constexpr std::uint32_t kRowsPerBlock = kThreads / kGdnLanes;
  const std::uint32_t channels = (2 * k_heads + v_heads) * kGdnDim;
  const std::uint32_t conv_blocks = (channels + kThreads - 1) / kThreads;
  const std::uint32_t prep_blocks = (n_tokens * k_heads + kWaves - 1) / kWaves;
  const std::uint32_t gdn_blocks = v_heads * kBlocksPerHead;
  const std::uint32_t epilogue_blocks =
      (n_tokens * v_heads + kWaves - 1) / kWaves;
  std::uint32_t block = blockIdx.x;

  if (block < conv_blocks) {
    SsmConv4Body<true, false>(block, 0, qkv, qkv_stride, conv_w, conv_state,
                              conv_out, n_tokens, channels, conv_snapshots,
                              nullptr, 0);
    FusedDone(&st->done[0]);
    return;
  }
  block -= conv_blocks;
  if (block < prep_blocks) {
    FusedWait(&st->done[0], conv_blocks);
    GdnPrepBody<false>(block, conv_out, qn, kn, n_tokens * k_heads, k_heads,
                       channels, eps, nullptr, 0);
    FusedDone(&st->done[1]);
    return;
  }
  block -= prep_blocks;
  if (block < gdn_blocks) {
    FusedWait(&st->done[1], prep_blocks);
    GdnBody<false>(block / kBlocksPerHead,
                   block % kBlocksPerHead * kRowsPerBlock, conv_out, qn, kn,
                   alpha_beta, a, dt, state, raw, state_snapshots, n_tokens,
                   k_heads, v_heads, nullptr, 0, GdnCheckpoint{});
    FusedDone(&st->done[2]);
    return;
  }
  block -= gdn_blocks;
  FusedWait(&st->done[2], gdn_blocks);
  GdnEpilogueBody<false, kRawHalf>(block, raw, z, z_stride, norm_w, out, out_q8,
                                   out_half, n_tokens * v_heads, v_heads, eps,
                                   nullptr, 0, out_q8_1, out_half_stride);
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == epilogue_blocks - 1) {
    FusedClear(&st->done[0]);
    FusedClear(&st->done[1]);
    FusedClear(&st->done[2]);
    FusedClear(&st->exited);
  }
}

namespace {

__global__ __launch_bounds__(256) void WarmRangesKernel(WarmRanges ranges,
                                                        unsigned* sink) {
  unsigned acc = 0;
  for (int r = 0; r < ranges.count; ++r) {
    const auto* p = static_cast<const uint4*>(ranges.data[r]);
    const std::size_t n = ranges.bytes[r] / sizeof(uint4);
    for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
         i < n; i += std::size_t{gridDim.x} * blockDim.x) {
      const uint4 v = p[i];
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0x9e3779b9u && sink != nullptr)
    *sink = acc;
}

}  // namespace

void WarmRangesLaunch(const WarmRanges& ranges, std::uint32_t blocks,
                      hipStream_t stream) {
  if (ranges.count == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(WarmRangesKernel, dim3(blocks), dim3(256), 0, stream,
                     ranges, nullptr);
}

std::size_t GdnFusedStateBytes() {
  return sizeof(GdnFusedState);
}

void GatedDeltaNet(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, float* state,
    float* out, void* out_q8, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, std::uint32_t k_heads,
    std::uint32_t v_heads, std::uint32_t d, std::uint32_t kernel,
    bool row_split, bool convolved, float eps, hipStream_t stream,
    __half* out_half, GdnCheckpoint checkpoint, std::uint32_t out_half_stride,
    void* out_q8_1, void (*before_epilogue)(void*), void* before_epilogue_arg,
    const std::uint8_t* const* z_streams, std::uint32_t z_stream_stride,
    std::uint32_t z_tokens, std::uint32_t z_gpu_cols, bool conv_half,
    void* chunk_scratch, std::size_t chunk_scratch_bytes, void* fused_state) {
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  const bool saved_history = !convolved && kernel == kSsmConvTaps &&
                             n_tokens <= kSsmConvTokensPerThread;
  if (checkpoint.history != nullptr)
    HistoryPrefix(qkv, qkv_stride, conv_state, checkpoint.history,
                  checkpoint.tokens, channels, kernel - 1, stream);
  const bool fused =
      fused_state != nullptr && !convolved && saved_history &&
      checkpoint.history == nullptr && checkpoint.state == nullptr &&
      before_epilogue == nullptr && z_streams == nullptr && d == kGdnDim &&
      n_tokens >= 1 && !(row_split && state_snapshots.rows[0] == nullptr) &&
      !(conv_half && n_tokens % kGc == 0);
  if (fused) {
    const unsigned waves_per_block = kThreads / 32;
    const std::uint32_t blocks =
        (channels + kThreads - 1) / kThreads +
        (n_tokens * k_heads + waves_per_block - 1) / waves_per_block +
        v_heads * (kGdnDim * kGdnLanes / kThreads) +
        (n_tokens * v_heads + waves_per_block - 1) / waves_per_block;
    hipLaunchKernelGGL(
        (GdnDecodeFusedKernel<false>), dim3(blocks), dim3(kThreads), 0, stream,
        qkv, qkv_stride, z, z_stride, alpha_beta, conv_w, a, dt, norm_w,
        conv_state, conv_scratch, qn, kn, raw, state, out, out_q8, out_half,
        state_snapshots, conv_snapshots, n_tokens, k_heads, v_heads, eps,
        out_q8 == nullptr && out_half == nullptr ? out_q8_1 : nullptr,
        out_half_stride, static_cast<GdnFusedState*>(fused_state));
    return;
  }
  if (!convolved) {
    if (saved_history) {
      hipLaunchKernelGGL((SsmConv4Kernel<true, false>), dim3(Blocks(channels)),
                         dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w,
                         conv_state, conv_scratch, n_tokens, channels,
                         conv_snapshots, nullptr, 0);
    } else if (kernel == kSsmConvTaps) {
      hipLaunchKernelGGL(
          (SsmConv4Kernel<false, false>),
          dim3(Blocks(channels), (n_tokens + kSsmConvTokensPerThread - 1) /
                                     kSsmConvTokensPerThread),
          dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w, conv_state,
          conv_scratch, n_tokens, channels, RollbackRows{}, nullptr, 0);
    } else {
      hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_w, conv_state,
                         conv_scratch, n_tokens, channels, kernel);
    }
  }
  if (!saved_history) {
    if (conv_snapshots.rows[0] != nullptr && n_tokens > 1) {
      const std::size_t saved =
          static_cast<std::size_t>(n_tokens - 1) * channels;
      hipLaunchKernelGGL(RollingSnapshotKernel,
                         dim3(Blocks(saved * (kernel - 1))), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_state, conv_snapshots,
                         n_tokens - 1, channels, kernel - 1);
    }
    // The rolling state is the last kernel-1 projections: [history ; qkv].
    const std::uint32_t hist = kernel - 1;
    const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
    hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                       dim3(kThreads), 0, stream, qkv, qkv_stride, conv_state,
                       conv_scratch + count, n_tokens, channels, hist);
    hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                       stream, conv_scratch + count, conv_state, hist_count);
  }
  const unsigned waves = kThreads / 32;
  const bool chunked =
      conv_half && row_split && d == kGdnDim && k_heads == kGkh &&
      (v_heads == 48 || v_heads == 32) && n_tokens % kGc == 0 &&
      state_snapshots.rows[0] == nullptr && checkpoint.state == nullptr &&
      chunk_scratch != nullptr &&
      chunk_scratch_bytes >= GdnChunkScratchBytes(n_tokens);
  if (chunked) {
    const std::size_t chunks = n_tokens / kGc;
    auto* base = static_cast<std::uint8_t*>(chunk_scratch);
    const auto take = [&](std::size_t bytes) {
      auto* p = base;
      base += bytes;
      return p;
    };
    auto* khat = reinterpret_cast<__half*>(
        take(chunks * kGkh * kGc * kGd * sizeof(__half)));
    auto* khat_t = reinterpret_cast<__half*>(
        take(chunks * kGkh * kGc * kGd * sizeof(__half)));
    auto* qhat = reinterpret_cast<__half*>(
        take(chunks * kGkh * kGc * kGd * sizeof(__half)));
    auto* kkmat = reinterpret_cast<__half*>(
        take(chunks * kGkh * kGc * kGc * sizeof(__half)));
    auto* qkmat = reinterpret_cast<__half*>(
        take(chunks * kGkh * kGc * kGc * sizeof(__half)));
    auto* xmat = reinterpret_cast<__half*>(
        take(chunks * v_heads * kGc * kGc * sizeof(__half)));
    auto* mmat = reinterpret_cast<__half*>(
        take(chunks * v_heads * kGc * kGc * sizeof(__half)));
    auto* gvec =
        reinterpret_cast<float*>(take(chunks * v_heads * kGc * sizeof(float)));
    auto* wvec =
        reinterpret_cast<float*>(take(chunks * v_heads * kGc * sizeof(float)));
    hipLaunchKernelGGL(
        GdnPrepAbKernel,
        dim3(Blocks(static_cast<std::size_t>(n_tokens) * v_heads)),
        dim3(kThreads), 0, stream, alpha_beta, a, dt, kn,
        static_cast<std::size_t>(n_tokens) * v_heads, v_heads);
    const auto launch_chunked = [&](auto heads) {
      constexpr int kV = decltype(heads)::value;
      hipLaunchKernelGGL(GdnChunkNormKernel<kV>, dim3(kGkh, chunks), dim3(256), 0,
                         stream, reinterpret_cast<const __half*>(conv_scratch),
                         eps, khat, khat_t, qhat, kkmat, qkmat);
      hipLaunchKernelGGL(GdnChunkPrepKernel<kV>, dim3(kV, chunks), dim3(256), 0,
                         stream, kkmat, qkmat, kn, xmat, mmat, gvec, wvec);
      hipLaunchKernelGGL((GdnChunkScanKernel<64, kV>), dim3(kV, kGd / 64),
                         dim3(256), 0, stream,
                         reinterpret_cast<const __half*>(conv_scratch), khat,
                         khat_t, qhat, xmat, mmat, gvec, wvec, state,
                         reinterpret_cast<__half*>(raw), static_cast<int>(chunks));
    };
    if (v_heads == 48) {
      launch_chunked(std::integral_constant<int, 48>{});
    } else {
      launch_chunked(std::integral_constant<int, 32>{});
    }
  } else if (row_split && d == kGdnDim && state_snapshots.rows[0] == nullptr) {
    if (conv_half) {
      hipLaunchKernelGGL(GdnPrepKqKernel<true>, dim3(k_heads, n_tokens),
                         dim3(32), 0, stream, conv_scratch, qn, n_tokens,
                         k_heads, channels, eps);
    } else {
      hipLaunchKernelGGL(GdnPrepKqKernel<false>, dim3(k_heads, n_tokens),
                         dim3(32), 0, stream, conv_scratch, qn, n_tokens,
                         k_heads, channels, eps);
    }
    hipLaunchKernelGGL(
        GdnPrepAbKernel,
        dim3(Blocks(static_cast<std::size_t>(n_tokens) * v_heads)),
        dim3(kThreads), 0, stream, alpha_beta, a, dt, kn,
        static_cast<std::size_t>(n_tokens) * v_heads, v_heads);
    if (conv_half) {
      hipLaunchKernelGGL((GdnRowSplitKernelT<kGdnRows, kGdnWaves, true>),
                         dim3(kGdnDim / kGdnRowSplitRowsPerBlock, v_heads),
                         dim3(kGdnWaves * 32), 0, stream, conv_scratch, qn, kn,
                         state, raw, n_tokens, k_heads, v_heads, checkpoint);
    } else {
      hipLaunchKernelGGL((GdnRowSplitKernelT<kGdnRows, kGdnWaves, false>),
                         dim3(kGdnDim / kGdnRowSplitRowsPerBlock, v_heads),
                         dim3(kGdnWaves * 32), 0, stream, conv_scratch, qn, kn,
                         state, raw, n_tokens, k_heads, v_heads, checkpoint);
    }
  } else {
    hipLaunchKernelGGL(GdnPrepKernel<false>,
                       dim3((n_tokens * k_heads + waves - 1) / waves),
                       dim3(kThreads), 0, stream, conv_scratch, qn, kn,
                       n_tokens * k_heads, k_heads, channels, eps, nullptr, 0);
    hipLaunchKernelGGL(
        GdnKernel<false>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock),
        dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, conv_scratch, qn, kn,
        alpha_beta, a, dt, state, raw, state_snapshots, n_tokens, k_heads,
        v_heads, nullptr, 0, checkpoint);
  }
  // The caller finishes the z rows (still arriving from the NPU) here: the
  // epilogue is the first reader.
  if (before_epilogue != nullptr) {
    before_epilogue(before_epilogue_arg);
  }
  const auto epilogue = chunked ? GdnEpilogueKernel<false, true>
                                : GdnEpilogueKernel<false, false>;
  hipLaunchKernelGGL(
      epilogue, dim3((n_tokens * v_heads + waves - 1) / waves), dim3(kThreads),
      0, stream, raw, z, z_stride, norm_w, out, out_q8, out_half,
      n_tokens * v_heads, v_heads, eps, nullptr, 0,
      out_q8 == nullptr && out_half == nullptr && d == kGdnDim ? out_q8_1
                                                               : nullptr,
      out_half_stride, z_streams, z_stream_stride, z_tokens, z_gpu_cols);
}

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream) {
  if (items == nullptr || count == 0 || count > 8 || max_tokens == 0 ||
      max_tokens > kSsmConvTokensPerThread)
    return false;
  const auto channels = (2 * k_heads + v_heads) * kGdnDim;
  constexpr auto waves = kThreads / 32;
  hipLaunchKernelGGL((SsmConv4Kernel<true, true>),
                     dim3(Blocks(channels), 1, count), dim3(kThreads), 0,
                     stream, nullptr, qkv_stride, conv_w, nullptr, nullptr,
                     max_tokens, channels, RollbackRows{}, items, active);
  hipLaunchKernelGGL(GdnPrepKernel<true>,
                     dim3((max_tokens * k_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
                     max_tokens * k_heads, k_heads, channels, eps, items,
                     active);
  hipLaunchKernelGGL(
      GdnKernel<true>, dim3(v_heads, kGdnDim / kGdnRowsPerBlock, count),
      dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr, nullptr, nullptr,
      nullptr, a, dt, nullptr, nullptr, RollbackRows{}, max_tokens, k_heads,
      v_heads, items, active, GdnCheckpoint{});
  hipLaunchKernelGGL((GdnEpilogueKernel<true, false>),
                     dim3((max_tokens * v_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, z_stride,
                     norm_w, nullptr, nullptr, nullptr, max_tokens * v_heads,
                     v_heads, eps, items, active, nullptr);
  return hipGetLastError() == hipSuccess;
}

void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool prefill,
                      const float* yarn, float mscale) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (!prefill && n_tokens < 32) {
    hipLaunchKernelGGL(
        (PrepareAttentionKernel<1>), dim3(n_tokens, heads + kv_heads),
        dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
        k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta, eps,
        rope, 0U, nullptr, 0U, 0U, 0U, 0U, yarn, mscale);
  } else {
    hipLaunchKernelGGL(
        (PrepareAttentionKernel<4>), dim3(n_tokens, (heads + kv_heads + 3) / 4),
        dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
        k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta, eps,
        rope, 0U, nullptr, 0U, 0U, 0U, 0U, yarn, mscale);
  }
  return true;
}

void PrepareQueryHeadsStreams(
    const std::uint8_t* const* streams, std::uint32_t stream_stride,
    std::uint32_t stream_tokens, const float* q_gamma, float* q, float* gate,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t d, std::uint32_t rotary_dim, const std::uint32_t* start_pos,
    float theta, float eps, hipStream_t stream,
    const qwen::vision::DeviceRope* rope, std::uint32_t q_heads,
    std::uint32_t first_token, const float* yarn, float mscale) {
  hipLaunchKernelGGL((PrepareAttentionKernel<4, true>),
                     dim3(n_tokens, (q_heads + 3) / 4), dim3(kThreads), 0,
                     stream, nullptr, 0, q_gamma, nullptr, q, gate, nullptr,
                     nullptr, heads, kv_heads, d, rotary_dim, start_pos, theta,
                     eps, rope, q_heads, streams, stream_stride, stream_tokens,
                     first_token, 0U, yarn, mscale);
}

bool PrepareKvHeads(const float* packed, std::uint32_t stride,
                    const float* k_gamma, __half* k_cache, __half* v_cache,
                    std::uint32_t n_tokens, std::uint32_t heads,
                    std::uint32_t kv_heads, std::uint32_t d,
                    std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                    float theta, float eps, hipStream_t stream,
                    const qwen::vision::DeviceRope* rope, const float* yarn,
                    float mscale) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || kv_heads == 0 || heads % 4 != 0) {
    return false;
  }
  hipLaunchKernelGGL(
      (PrepareAttentionKernel<4>), dim3(n_tokens, (kv_heads + 3) / 4),
      dim3(kThreads), 0, stream, packed, stride, nullptr, k_gamma, nullptr,
      nullptr, k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos,
      theta, eps, rope, 0U, nullptr, 0U, 0U, 0U, heads / 4, yarn, mscale);
  return true;
}

void PrepareQueryHeads(const float* packed, std::uint32_t stride,
                       const float* q_gamma, float* q, float* gate,
                       std::uint32_t n_tokens, std::uint32_t heads,
                       std::uint32_t kv_heads, std::uint32_t d,
                       std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                       float theta, float eps, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope,
                       std::uint32_t q_heads, const float* yarn, float mscale) {
  hipLaunchKernelGGL((PrepareAttentionKernel<4>),
                     dim3(n_tokens, (q_heads + 3) / 4), dim3(kThreads), 0,
                     stream, packed, stride, q_gamma, nullptr, q, gate, nullptr,
                     nullptr, heads, kv_heads, d, rotary_dim, start_pos, theta,
                     eps, rope, q_heads, nullptr, 0U, 0U, 0U, 0U, yarn, mscale);
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope, const float* yarn,
          float mscale) {
  hipLaunchKernelGGL(RopeKernel, dim3(n_tokens), dim3(kThreads), 0, stream, x,
                     heads, d, rotary_dim, start_pos, theta, rope, yarn,
                     mscale);
}

void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream) {
  hipLaunchKernelGGL(StoreKvKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, cache, row_dim, start_pos);
}

void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream) {
  hipLaunchKernelGGL(StoreRowsKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, dst, row_dim, start_pos, capacity);
}

void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope, const float* yarn,
                       float mscale) {
  if (grid_blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(PoolBlocksKernel, dim3(grid_blocks), dim3(kThreads), 0,
                     stream, raw_keys, gamma, blocks, first_block, start_pos,
                     n_tokens, ratio, dim, rotary_dim, theta, eps, capacity,
                     rope, yarn, mscale);
}

// Debug aid (GUFO_SELECT_CHECK=1): compares the shipped masks and scores with
// an F32-scored rerun and reports the differences on stderr.
__global__ void SelectCompareKernel(
    const std::uint32_t* mask_a, const std::uint32_t* mask_b,
    const float* scores_a, const float* scores_b,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t mask_words,
    std::uint32_t max_blocks, unsigned long long* stats) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t complete = (*start_pos + first_token + t + 1) / ratio;
  if (complete <= budget)
    return;
  unsigned diff_bits = 0;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x)
    diff_bits += __popc(mask_a[std::size_t{t} * mask_words + w] ^
                        mask_b[std::size_t{t} * mask_words + w]);
  float worst = 0.0F;
  __shared__ unsigned positives;
  if (threadIdx.x == 0)
    positives = 0;
  __syncthreads();
  unsigned local_positives = 0;
  for (std::uint32_t b = threadIdx.x; b < complete; b += blockDim.x) {
    const float exact = scores_b[std::size_t{t} * max_blocks + b];
    const float got = scores_a[std::size_t{t} * max_blocks + b];
    if (exact > 0.0F) {
      worst = fmaxf(worst, fabsf(got - exact) / exact);
      ++local_positives;
    }
  }
  atomicAdd(&positives, local_positives);
  __syncthreads();
  if (threadIdx.x == 0 && positives < budget)
    atomicAdd(&stats[7], 1ULL);
  atomicAdd(&stats[0], static_cast<unsigned long long>(diff_bits));
  if (diff_bits != 0 && threadIdx.x == 0) {
    atomicAdd(&stats[1], 1ULL);
    stats[4] = t;
    stats[5] = complete;
    stats[6] = diff_bits;
  }
  atomicMax(&stats[2], static_cast<unsigned long long>(__float_as_uint(worst)));
  if (threadIdx.x == 0)
    atomicAdd(&stats[3], 1ULL);
}

void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks) {
  if (heads != kSelectHeads || dim != kSelectDim) {
    return;
  }
  // Graph grids are sized by max_blocks so a captured decode graph replays
  // at any position; blocks past the live range return at once. An eager
  // launch passes its live range, sparing the empty workgroups.
  const std::uint32_t grid_blocks =
      live_blocks != 0 ? std::min(live_blocks, max_blocks) : max_blocks;
  static const std::uint32_t wmma_parts = [] {
    // Matrix-core scoring is the default (F16 query, reconciled in F32);
    // GUFO_SELECT_WMMA=0 restores the F32 scorer and 2 adds the low half of
    // the query for a tighter pre-selection.
    const char* mode = std::getenv("GUFO_SELECT_WMMA");
    if (mode != nullptr && mode[0] == '0')
      return 0U;
    return mode != nullptr && mode[0] == '2' ? 2U : 1U;
  }();
  const bool wmma_scores = wmma_parts != 0;
  if (n_tokens >= 32 && wmma_scores) {
    const dim3 wmma((n_tokens + kSelWmmaTokens - 1) / kSelWmmaTokens,
                    (grid_blocks + kSelWmmaBlocks - 1) / kSelWmmaBlocks);
    hipLaunchKernelGGL(SelectScoreWmmaKernel, wmma, dim3(kThreads), 0, stream,
                       q, blocks, scores, n_tokens, start_pos, first_token,
                       ratio, budget, max_blocks, wmma_parts);
  } else if (n_tokens >= 32) {
    const dim3 tiled((n_tokens + kSelectTile - 1) / kSelectTile,
                     (grid_blocks + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(SelectScoreTiledKernel<kSelectTile>, tiled,
                       dim3(kThreads), 0, stream, q, blocks, scores, n_tokens,
                       start_pos, first_token, ratio, budget, max_blocks);
  } else {
    const dim3 grid(n_tokens, (grid_blocks + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(SelectScoreKernel, grid, dim3(kThreads), 0, stream, q,
                       blocks, scores, n_tokens, start_pos, first_token, ratio,
                       budget, max_blocks);
  }
  if (n_tokens >= 32 && wmma_scores) {
    // Two passes: find each row's cut-off on the matrix-core scores, then
    // re-score in F32 whatever lies within the scorer's error of it and mark.
    // Error of the F16 query scorer (one part) or the hi+lo one (two parts),
    // with generous headroom: re-scoring a few extra blocks per row costs
    // almost nothing next to scoring them all.
    const float margin_rel = wmma_parts == 1 ? 3e-3F : 1e-4F;
    const float margin_abs = wmma_parts == 1 ? 1e-3F : 1e-5F;
    static float* limits = nullptr;
    static std::size_t limit_capacity = 0;
    if (std::size_t{n_tokens} * 2 > limit_capacity) {
      (void)hipFree(limits);
      limit_capacity = std::size_t{n_tokens} * 2;
      if (hipMalloc(&limits, limit_capacity * sizeof(float)) != hipSuccess)
        throw std::runtime_error("selector limit allocation failed");
    }
    hipLaunchKernelGGL(HIP_KERNEL_NAME(SelectMarkKernel<true, false>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, mask, scores,
                       start_pos, first_token, ratio, budget, mask_words,
                       max_blocks, q, blocks, limits, margin_rel, margin_abs);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(SelectMarkKernel<false, true>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, mask, scores,
                       start_pos, first_token, ratio, budget, mask_words,
                       max_blocks, q, blocks, limits, margin_rel, margin_abs);
  } else {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(SelectMarkKernel<false, false>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, mask, scores,
                       start_pos, first_token, ratio, budget, mask_words,
                       max_blocks, q, blocks, scores, 0.0F, 0.0F);
  }
  static const bool check = std::getenv("GUFO_SELECT_CHECK") != nullptr;
  if (check && n_tokens >= 32 && wmma_scores) {
    static float* exact_scores = nullptr;
    static std::uint32_t* exact_mask = nullptr;
    static unsigned long long* stats = nullptr;
    constexpr int kStats = 8;
    static std::size_t score_capacity = 0;
    static std::size_t mask_capacity = 0;
    const std::size_t score_count = std::size_t{n_tokens} * max_blocks;
    const std::size_t mask_count = std::size_t{n_tokens} * mask_words;
    if (score_count > score_capacity) {
      (void)hipFree(exact_scores);
      (void)hipMalloc(&exact_scores, score_count * sizeof(float));
      score_capacity = score_count;
    }
    if (mask_count > mask_capacity) {
      (void)hipFree(exact_mask);
      (void)hipMalloc(&exact_mask, mask_count * sizeof(std::uint32_t));
      mask_capacity = mask_count;
    }
    if (stats == nullptr)
      (void)hipMalloc(&stats, kStats * sizeof(unsigned long long));
    (void)hipMemsetAsync(stats, 0, kStats * sizeof(unsigned long long), stream);
    const dim3 tiled((n_tokens + kSelectTile - 1) / kSelectTile,
                     (grid_blocks + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(SelectScoreTiledKernel<kSelectTile>, tiled,
                       dim3(kThreads), 0, stream, q, blocks, exact_scores,
                       n_tokens, start_pos, first_token, ratio, budget,
                       max_blocks);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(SelectMarkKernel<false, false>),
                       dim3(n_tokens), dim3(kThreads), 0, stream, exact_mask,
                       exact_scores, start_pos, first_token, ratio, budget,
                       mask_words, max_blocks, q, blocks, exact_scores, 0.0F,
                       0.0F);
    hipLaunchKernelGGL(SelectCompareKernel, dim3(n_tokens), dim3(kThreads), 0,
                       stream, mask, exact_mask, scores, exact_scores,
                       start_pos, first_token, ratio, budget, mask_words,
                       max_blocks, stats);
    unsigned long long host[kStats] = {};
    (void)hipMemcpyAsync(host, stats, sizeof(host), hipMemcpyDeviceToHost,
                         stream);
    (void)hipStreamSynchronize(stream);
    float worst = 0.0F;
    const auto worst_bits = static_cast<std::uint32_t>(host[2]);
    std::memcpy(&worst, &worst_bits, sizeof(worst));
    std::fprintf(stderr,
                 "[select-check] rows=%llu rows_with_diff=%llu bits_diff=%llu "
                 "max_rel_score_err=%g\n",
                 host[3], host[1], host[0], static_cast<double>(worst));
    std::fprintf(stderr,
                 "[select-check]   rows with fewer positive scores than the "
                 "budget: %llu\n",
                 host[7]);
    if (host[1] != 0)
      std::fprintf(stderr,
                   "[select-check]   diff row t=%llu complete=%llu bits=%llu "
                   "start=%u first=%u n=%u\n",
                   host[4], host[5], host[6], 0U, first_token, n_tokens);
  }
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, const std::uint32_t* sel_list,
               std::uint32_t list_stride) {
  if (d != 256) {
    return;  // the kernel is written for the model's 256-wide heads
  }
  if ((heads / kv_heads) % 4 != 0) {
    return;  // grouping two or four heads per block needs GQA a multiple of 4
  }
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  // Query heads sharing a KV head share each block's K/V loads. Two per
  // block keep enough blocks in flight for one or two rows; four suit wider
  // verification batches (measured at d32K/d128K).
  const auto launch = [&](auto kernel, std::uint32_t group) {
    hipLaunchKernelGGL(kernel, dim3(heads / group, n_tokens, z), dim3(kThreads),
                       0, stream, q, k_cache, v_cache, mask, mask_words, out,
                       partials, start_pos, heads, kv_heads, d, ratio, sel_list,
                       list_stride);
  };
  if (n_tokens <= 2) {
    launch(AttentionKernel<2>, 2);
  } else {
    launch(AttentionKernel<4>, 4);
  }
  if (z > 1) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_tokens),
                       dim3(kThreads), 0, stream, partials, out, heads, d, z);
  }
}

void CompactSelection(const std::uint32_t* mask, std::uint32_t mask_words,
                      std::uint32_t* list, std::uint32_t stride,
                      std::uint32_t n_tokens, const std::uint32_t* start_pos,
                      std::uint32_t ratio, hipStream_t stream) {
  hipLaunchKernelGGL(CompactSelectionKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, mask, mask_words, list, stride, start_pos, ratio);
}

std::uint32_t WmmaCausalAttentionContextLimit(std::uint32_t heads,
                                              std::uint32_t kv_heads,
                                              std::uint32_t d,
                                              std::uint32_t ratio) {
  if (heads != kWmmaQueryHeads || kv_heads != kWmmaKvHeads ||
      d != kWmmaHeadDim || ratio != kWmmaRatio)
    return 0;
  return (std::uint32_t{1} << kWmmaMemberShift) * kWmmaRatio;
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only) {
  const bool small_heads = heads == kWmmaSmallQueryHeads;
  if ((heads != kWmmaQueryHeads && !small_heads) || kv_heads != kWmmaKvHeads ||
      d != kWmmaHeadDim || ratio != kWmmaRatio || n_tokens == 0) {
    return false;
  }

  if (mask != nullptr) {
    // The kernel reads the union mask over the LIVE visible extent;
    // mask_words is only the row stride and may be wider (the session
    // capacity), never narrower.
    const std::uint64_t live_blocks =
        (std::uint64_t{start_pos} + n_tokens + kWmmaRatio - 1) / kWmmaRatio;
    const std::uint64_t live_words = (live_blocks + 31) / 32;
    if (live_blocks > (std::uint64_t{1} << kWmmaMemberShift) ||
        live_words > mask_words)
      return false;
  }
#if GUFO_ATTN_PROBE
  static int* const dbg = [] {
    const char* e = std::getenv("GUFO_ATTN_DBG");
    if (e == nullptr || e[0] != '1') {
      return static_cast<int*>(nullptr);
    }
    int* p = nullptr;
    if (hipMalloc(&p, 32 * sizeof(int)) != hipSuccess) {
      return static_cast<int*>(nullptr);
    }
    return p;
  }();
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  (void)hipStreamIsCapturing(stream, &capture);
  const bool dbg_live = dbg != nullptr && capture == hipStreamCaptureStatusNone;
  if (dbg_live) {
    (void)hipMemsetAsync(dbg, 0, 32 * sizeof(int), stream);
  }
#endif
  if (mask != nullptr) {
    constexpr std::uint32_t kPackedQueries = 4;
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kPackedQueries : 0;
    const dim3 grid(
        (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
        kWmmaKvHeads);
    const auto launch_sparse = [&](auto query_heads, auto wide_split) {
      constexpr std::uint32_t kLaunchHeads = decltype(query_heads)::value;
      constexpr bool kTwoBank = decltype(wide_split)::value;
      // At deep sparse windows, staging the current V before fetching the
      // next one shortens their overlapping register lifetimes.
      if (start_pos >= 65536) {
        hipLaunchKernelGGL(
            (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, true,
                                       kLaunchHeads, kTwoBank>),
            grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
            mask_words, out, start_pos, n_tokens, first_group
  #if GUFO_ATTN_PROBE
            ,
            dbg
  #endif
        );
      } else {
        hipLaunchKernelGGL(
            (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, false,
                                       kLaunchHeads, kTwoBank>),
            grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
            mask_words, out, start_pos, n_tokens, first_group
  #if GUFO_ATTN_PROBE
            ,
            dbg
  #endif
        );
      }
    };
    static const bool two_bank = [] {
      const char* v = std::getenv("GUFO_TWO_BANK");
      return v != nullptr && v[0] == '1';
    }();
    const auto launch_split = [&](auto query_heads) {
      if (two_bank) {
        launch_sparse(query_heads, std::true_type{});
      } else {
        launch_sparse(query_heads, std::false_type{});
      }
    };
    if (small_heads) {
      launch_split(
          std::integral_constant<std::uint32_t, kWmmaSmallQueryHeads>{});
    } else {
      launch_split(std::integral_constant<std::uint32_t, kWmmaQueryHeads>{});
    }
#if GUFO_ATTN_PROBE
    if (dbg_live) {
      int h[32] = {};
      (void)hipMemcpyAsync(h, dbg, sizeof(h), hipMemcpyDeviceToHost, stream);
      (void)hipStreamSynchronize(stream);
      if (h[0] != 0 || h[1] != 0 || h[2] != 0 || h[4] != 0 || h[6] != 0 ||
          h[13] != 0) {
        std::fprintf(stderr,
                     "[attn dbg] q=%d k=%d(kpos=%d) v=%d(vpos=%d) s=%d "
                     "vsm=%d out=%d off=%d val=%08x den=%08x oacc=%08x "
                     "gate=%d(%08x) sp=%u n=%u mask=1\n",
                     h[0], h[1], h[12], h[2], h[3], h[4], h[5], h[6], h[7],
                     h[8], h[9], h[10], h[13], h[14], start_pos, n_tokens);
      }
    }
#endif
    return true;
  }
  const std::uint32_t first_group =
      last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
  if (small_heads) {
    constexpr std::uint32_t kSmallGqa = kWmmaSmallQueryHeads / kWmmaKvHeads;
    const dim3 small_grid(
        (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
        kWmmaKvHeads * (kSmallGqa / kWmmaHeads));
    hipLaunchKernelGGL(
        (WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys, false, false,
                                   kWmmaSmallQueryHeads>),
        small_grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
        mask_words, out, start_pos, n_tokens, first_group);
    return true;
  }
  const dim3 grid(
      (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
      kWmmaKvHeads * (kWmmaGqa / kWmmaHeads));
  hipLaunchKernelGGL(
      (WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys, false>), grid,
      dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask, mask_words,
      out, start_pos, n_tokens, first_group);
  return true;
}

__global__ void FillF32Kernel(float* p, float v, std::size_t n) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    p[i] = v;
  }
}

void FillF32(float* p, float v, std::size_t n, hipStream_t stream) {
  if (n == 0) {
    return;
  }
  hipLaunchKernelGGL(FillF32Kernel, dim3(Blocks(n)), dim3(kThreads), 0, stream,
                     p, v, n);
}

__global__ void StaleScanKernel(const float* __restrict__ p, float magic,
                                std::size_t n, unsigned* __restrict__ out) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n && p[i] == magic) {
    atomicAdd(out, 1u);
    const unsigned k = atomicAdd(out + 1, 1u);
    if (k < 16u) {
      out[2 + k] = static_cast<unsigned>(i);
      out[34 + k] = __float_as_uint(p[i]);
    }
  }
}

bool StaleScan(const float* p, float magic, std::size_t n, unsigned host[50],
               hipStream_t stream) {
  if (n == 0) {
    return true;
  }
  unsigned* dev = nullptr;
  if (hipMalloc(&dev, 50 * sizeof(unsigned)) != hipSuccess) {
    return false;
  }
  (void)hipMemsetAsync(dev, 0, 50 * sizeof(unsigned), stream);
  hipLaunchKernelGGL(StaleScanKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, p, magic, n, dev);
  const bool ok = hipMemcpyAsync(host, dev, 50 * sizeof(unsigned),
                                 hipMemcpyDeviceToHost, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess;
  (void)hipFree(dev);
  return ok;
}

__global__ void ExpertCountsKernel(const std::int32_t* ids,
                                   std::uint32_t* counts, std::size_t slots) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < slots && ids[i] >= 0) {
    atomicAdd(counts + ids[i], 1u);
  }
}

/// Counters of RouterFusedKernel, zero between launches.
struct RouterFusedState {
  unsigned done;    ///< projection blocks finished
  unsigned exited;  ///< selection blocks finished
};

/// A decode pass's router in one launch: SmallGemmKernel's rows (eight per
/// block) and then RouterTopKKernel's block per token, which waits for every
/// logit row. Each wave and block keeps its kernel's arithmetic.
template<WeightType type, unsigned tokens, bool kWhole>
__launch_bounds__(kThreads) __global__
    void RouterFusedKernel(const void* w, const float* x, float* logits,
                           std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                           float* weights, std::uint32_t n_experts,
                           std::uint32_t top_k, RouterFusedState* st) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t gemm_blocks = (m + kRows - 1) / kRows;
  if (blockIdx.x < gemm_blocks) {
    SmallGemmBody<type, tokens, false, kWhole>(blockIdx.x, 0, w, x, logits, m,
                                               k);
    FusedDone(&st->done);
    return;
  }
  FusedWait(&st->done, gemm_blocks);
  RouterTopKBody<512>(blockIdx.x - gemm_blocks, logits, m, ids, weights,
                      n_experts, top_k, probs, shared, chosen, chosen_p);
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == tokens - 1) {
    FusedClear(&st->done);
    FusedClear(&st->exited);
  }
}

std::size_t RouterFusedStateBytes() {
  return sizeof(RouterFusedState);
}

namespace {

template<WeightType type, unsigned tokens>
void LaunchRouterFused(const void* w, const float* x, float* logits,
                       std::uint32_t m, std::uint32_t k, std::int32_t* ids,
                       float* weights, std::uint32_t n_experts,
                       std::uint32_t top_k, void* state, hipStream_t stream) {
  constexpr std::uint32_t kRows = kThreads / 32;
  const bool whole = (reinterpret_cast<std::uintptr_t>(w) |
                      reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0 &&
                     k % (32 * 4 * 4) == 0;
  const dim3 grid((m + kRows - 1) / kRows + tokens);
  const auto st = static_cast<RouterFusedState*>(state);
  if (whole) {
    hipLaunchKernelGGL((RouterFusedKernel<type, tokens, true>), grid,
                       dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                       weights, n_experts, top_k, st);
  } else {
    hipLaunchKernelGGL((RouterFusedKernel<type, tokens, false>), grid,
                       dim3(kThreads), 0, stream, w, x, logits, m, k, ids,
                       weights, n_experts, top_k, st);
  }
}

template<WeightType type>
void RouterFusedForType(const void* w, const float* x, float* logits,
                        std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                        std::int32_t* ids, float* weights,
                        std::uint32_t n_experts, std::uint32_t top_k,
                        void* state, hipStream_t stream) {
  switch (tokens) {
#define GUFO_ROUTER_FUSED(n)                                            \
  case n:                                                               \
    return LaunchRouterFused<type, n>(w, x, logits, m, k, ids, weights, \
                                      n_experts, top_k, state, stream)
    GUFO_ROUTER_FUSED(1);
    GUFO_ROUTER_FUSED(2);
    GUFO_ROUTER_FUSED(3);
    GUFO_ROUTER_FUSED(4);
    GUFO_ROUTER_FUSED(5);
    GUFO_ROUTER_FUSED(6);
    GUFO_ROUTER_FUSED(7);
    GUFO_ROUTER_FUSED(8);
#undef GUFO_ROUTER_FUSED
    default:
      throw std::logic_error("fused router requires 1-8 token rows");
  }
}

}  // namespace

bool RouterFused(const void* w, WeightType type, const float* x, float* logits,
                 std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                 std::int32_t* ids, float* weights, std::uint32_t n_experts,
                 std::uint32_t top_k, void* state, hipStream_t stream) {
  if (state == nullptr || tokens == 0 || tokens > 8 || n_experts > 512 ||
      top_k > 32 || m <= n_experts) {
    return false;
  }
  switch (type) {
    case WeightType::kF32:
      RouterFusedForType<WeightType::kF32>(w, x, logits, tokens, m, k, ids,
                                           weights, n_experts, top_k, state,
                                           stream);
      return true;
    case WeightType::kF16:
      RouterFusedForType<WeightType::kF16>(w, x, logits, tokens, m, k, ids,
                                           weights, n_experts, top_k, state,
                                           stream);
      return true;
    case WeightType::kBF16:
      RouterFusedForType<WeightType::kBF16>(w, x, logits, tokens, m, k, ids,
                                            weights, n_experts, top_k, state,
                                            stream);
      return true;
    default:
      return false;
  }
}

void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream) {
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  }
}

void ExpertCountsReusing(const std::int32_t* ids, std::uint32_t* counts,
                         std::uint32_t n_tokens, std::uint32_t n_experts,
                         std::uint32_t k, bool counts_clean,
                         hipStream_t stream) {
  if (!counts_clean) {
    (void)GuardedMemsetAsync(GUFO_SITE, counts, 0,
                             n_experts * sizeof(std::uint32_t), stream);
  }
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(ExpertCountsKernel, dim3(Blocks(slots)), dim3(kThreads), 0,
                     stream, ids, counts, slots);
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  ExpertCountsReusing(ids, counts, n_tokens, n_experts, k, false, stream);
}

__global__ void NanScanKernel(const unsigned int* words, std::size_t count,
                              int is_half, int* flags) {
  const std::size_t units = is_half ? count / 2 : count;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  int nan = 0;
  int inf = 0;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < units; i += stride) {
    const unsigned int w = words[i];
    if (!is_half) {
      const float f = __uint_as_float(w);
      if (f != f) {
        ++nan;
      } else if (!isfinite(f)) {
        ++inf;
      }
    } else {
      const __half lo = __ushort_as_half(static_cast<unsigned short>(w));
      const __half hi = __ushort_as_half(static_cast<unsigned short>(w >> 16));
      nan += __hisnan(lo) + __hisnan(hi);
      inf += (__hisinf(lo) != 0) + (__hisinf(hi) != 0);
    }
  }
  if (nan != 0) {
    atomicAdd(flags + 0, nan);
  }
  if (inf != 0) {
    atomicAdd(flags + 1, inf);
  }
}

void NanScan(const void* data, std::size_t count, bool is_half, int* flags,
             hipStream_t stream) {
  const std::size_t units = is_half ? count / 2 : count;
  const std::size_t blocks = (units + kThreads - 1) / kThreads < 2048
                                 ? (units + kThreads - 1) / kThreads
                                 : 2048;
  hipLaunchKernelGGL(NanScanKernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kThreads), 0, stream,
                     reinterpret_cast<const unsigned int*>(data), count,
                     is_half ? 1 : 0, flags);
}

__global__ void FirstBadFloatKernel(const unsigned int* words,
                                    std::size_t count,
                                    unsigned long long* report) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < count; i += stride) {
    const float f = __uint_as_float(words[i]);
    if (f != f || !isfinite(f)) {
      const unsigned long long packed =
          (static_cast<unsigned long long>(0xFFFFFFFFu -
                                           static_cast<unsigned>(i))
           << 32) |
          static_cast<unsigned long long>(words[i]);
      atomicMax(report, packed);
    }
  }
}

void FirstBadFloat(const void* data, std::size_t count,
                   unsigned long long* host_out, hipStream_t stream) {
  static unsigned long long* flags = nullptr;
  static unsigned long long* host = nullptr;
  if (flags == nullptr) {
    if (hipMalloc(&flags, sizeof(unsigned long long)) != hipSuccess ||
        hipHostMalloc(&host, sizeof(unsigned long long)) != hipSuccess) {
      *host_out = 0;
      return;
    }
  }
  if (hipMemsetAsync(flags, 0, sizeof(unsigned long long), stream) !=
      hipSuccess) {
    *host_out = 0;
    return;
  }
  const std::size_t blocks = (count + kThreads - 1) / kThreads < 2048
                                 ? (count + kThreads - 1) / kThreads
                                 : 2048;
  hipLaunchKernelGGL(FirstBadFloatKernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kThreads), 0, stream,
                     reinterpret_cast<const unsigned int*>(data), count, flags);
  if (hipMemcpyAsync(host, flags, sizeof(unsigned long long),
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    *host_out = 0;
    return;
  }
  *host_out = *host;
}

__global__ void NegIdsKernel(const int* ids, std::size_t slots, int* flags) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  int neg = 0;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < slots; i += stride) {
    neg += ids[i] < 0;
  }
  if (neg != 0) {
    atomicAdd(flags, neg);
  }
}

void NegIdsCount(const int* ids, std::size_t slots, int* flags,
                 hipStream_t stream) {
  if (slots == 0) {
    return;
  }
  const std::size_t blocks = (slots + kThreads - 1) / kThreads < 2048
                                 ? (slots + kThreads - 1) / kThreads
                                 : 2048;
  hipLaunchKernelGGL(NegIdsKernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kThreads), 0, stream, ids, slots, flags);
}

__global__ void NanRowScanKernel(const float* x, std::size_t cols, int* out) {
  const float* p = x + static_cast<std::size_t>(blockIdx.x) * cols;
  __shared__ int bad;
  if (threadIdx.x == 0) {
    bad = 0;
  }
  __syncthreads();
  int mine = 0;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float f = p[i];
    mine += f != f;
  }
  if (mine != 0) {
    atomicOr(&bad, 1);
  }
  __syncthreads();
  if (threadIdx.x == 0 && bad != 0) {
    atomicAdd(out + 0, 1);
    atomicMin(out + 1, static_cast<int>(blockIdx.x));
  }
}

void NanRowScan(const float* x, std::size_t rows, std::size_t cols, int* out,
                hipStream_t stream) {
  hipLaunchKernelGGL(NanRowScanKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, stream, x, cols, out);
}

__global__ void NanRowScanHalfKernel(const __half* x, std::size_t cols,
                                     int* out) {
  const __half* p = x + static_cast<std::size_t>(blockIdx.x) * cols;
  __shared__ int bad;
  if (threadIdx.x == 0) {
    bad = 0;
  }
  __syncthreads();
  int mine = 0;
  for (std::size_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float f = __half2float(p[i]);
    mine +=
        !(f > -3.40282346638528859812e38f && f < 3.40282346638528859812e38f);
  }
  if (mine != 0) {
    atomicOr(&bad, 1);
  }
  __syncthreads();
  if (threadIdx.x == 0 && bad != 0) {
    atomicAdd(out + 0, 1);
    atomicMin(out + 1, static_cast<int>(blockIdx.x));
  }
}

void NanRowScanHalf(const void* x, std::size_t rows, std::size_t cols, int* out,
                    hipStream_t stream) {
  hipLaunchKernelGGL(NanRowScanHalfKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kThreads), 0, stream,
                     reinterpret_cast<const __half*>(x), cols, out);
}

void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueKernel, dim3(n_tokens, Blocks(dim)),
                     dim3(kThreads), 0, stream, expert_out, weights, shared,
                     gate, gate_stride, out, k, dim);
}

void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream) {
  if (dim % 4 != 0) {
    MoeEpilogue(expert_out, weights, shared, gate, gate_stride, out, n_tokens,
                k, dim, stream);
    return;
  }
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<float>,
                     dim3(n_tokens, Blocks(dim / 4)), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<__half>,
                     dim3(n_tokens, Blocks(dim / 4)), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(base) |
                        reinterpret_cast<std::uintptr_t>(alt) |
                        reinterpret_cast<std::uintptr_t>(dst)) %
                           16 ==
                       0;
  if (aligned && width % 4 == 0) {
    hipLaunchKernelGGL(MtpHiddenVec4Kernel, dim3(n_tokens, Blocks(width / 4)),
                       dim3(kThreads), 0, stream,
                       reinterpret_cast<const float4*>(base),
                       reinterpret_cast<const float4*>(alt), row,
                       reinterpret_cast<float4*>(dst), width / 4);
    return;
  }
  hipLaunchKernelGGL(MtpHiddenKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     base, alt, row, dst, width);
}

void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(embedding) |
                        reinterpret_cast<std::uintptr_t>(residual)) %
                           16 ==
                       0;
  if (aligned && hidden % 4 == 0) {
    hipLaunchKernelGGL(
        MtpAddEmbeddingVec4Kernel, dim3(n_tokens, Blocks(streams * hidden / 4)),
        dim3(kThreads), 0, stream, reinterpret_cast<const float4*>(embedding),
        reinterpret_cast<float4*>(residual), hidden / 4, streams);
    return;
  }
  hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, embedding, residual, hidden, streams);
}

void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxPartialKernel, dim3(kArgmaxParts, n_tokens),
                     dim3(kThreads), 0, stream, logits, scratch, vocab);
  hipLaunchKernelGGL(ArgmaxFinishKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, logits, scratch, out, vocab);
}

void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0)
    throw std::invalid_argument("invalid penalty argmax shape");
  PenaltyArgmaxPartialKernel<<<dim3(kArgmaxParts, rows), kThreads, 0, stream>>>(
      logits, penalties, repeat, frequency, presence, partial, vocab);
  PenaltyArgmaxFinishKernel<<<rows, kThreads, 0, stream>>>(logits, partial, out,
                                                           vocab);
}

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(Blocks(rows)),
                     dim3(kThreads), 0, stream, logits, ids, out, rows, vocab);
}

__global__ void RowLogSumExpKernel(const float* logits, float* out,
                                   std::uint32_t vocab) {
  using Reduce = hipcub::BlockReduce<float, kThreads>;
  __shared__ Reduce::TempStorage scratch;
  __shared__ float shared;
  const float* row = logits + std::size_t(blockIdx.x) * vocab;
  float best = -INFINITY;
  for (std::uint32_t i = threadIdx.x; i < vocab; i += kThreads)
    best = fmaxf(best, row[i]);
  best = Reduce(scratch).Reduce(best, hipcub::Max());
  if (threadIdx.x == 0)
    shared = best;
  __syncthreads();
  best = shared;
  __syncthreads();
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < vocab; i += kThreads)
    sum += expf(row[i] - best);
  sum = Reduce(scratch).Sum(sum);
  if (threadIdx.x == 0)
    out[blockIdx.x] = best + logf(sum);
}

void RowLogSumExp(const float* logits, float* out, std::uint32_t rows,
                  std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(RowLogSumExpKernel, dim3(rows), dim3(kThreads), 0, stream,
                     logits, out, vocab);
}

void VerificationCandidates(const float* logits, GreedyPenaltyRows penalties,
                            std::uint32_t* ids, std::uint32_t* scratch_ids,
                            sampling::LogitCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  if (!logits || !ids || !scratch_ids || !out || !vocab || !rows || rows > 7)
    throw std::invalid_argument("invalid verification candidate shape");
  const auto stride = MtpCandidateWorkspaceSize(vocab);
  const auto tiles = [](std::uint32_t n) { return 1U + (n - 1U) / 1024; };
  auto size = vocab;
  auto blocks = tiles(size);
  VerificationCandidateTileKernel<true>
      <<<dim3(blocks, rows), kThreads, 0, stream>>>(logits, penalties, nullptr,
                                                    ids, size, vocab, stride);
  auto* source = ids;
  auto* destination = scratch_ids;
  while (blocks > 1) {
    size = blocks * kMtpCandidates;
    blocks = tiles(size);
    VerificationCandidateTileKernel<false>
        <<<dim3(blocks, rows), kThreads, 0, stream>>>(
            logits, penalties, source, destination, size, vocab, stride);
    std::swap(source, destination);
  }
  GatherVerificationCandidatesKernel<<<rows, kThreads, 0, stream>>>(
      logits, penalties, source, out, vocab, stride);
}

template<unsigned Keep>
void SelectMtpCandidates(const float* logits, std::uint32_t* ids,
                         std::uint32_t* scratch_ids, float* scores,
                         std::uint32_t vocab, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || scratch_ids == nullptr ||
      vocab == 0) {
    throw std::invalid_argument("invalid MTP candidate selection");
  }
  const auto tiles = [](std::uint32_t n) {
    return 1U + (n - 1U) / kMtpCandidateTile;
  };
  unsigned passes = 1;
  for (auto size = vocab; size > kMtpCandidateTile; size = tiles(size) * Keep) {
    ++passes;
  }
  // Choose the first buffer so the final pass always lands in `ids`.
  auto* destination = passes % 2 != 0 ? ids : scratch_ids;
  const std::uint32_t* source = nullptr;
  auto size = vocab;
  for (;;) {
    const auto blocks = tiles(size);
    hipLaunchKernelGGL((MtpCandidateTileKernel<Keep>), dim3(blocks),
                       dim3(kThreads), 0, stream, logits, source, destination,
                       blocks == 1 ? scores : nullptr, size, vocab);
    if (blocks == 1) {
      break;
    }
    size = blocks * Keep;
    source = destination;
    destination = destination == ids ? scratch_ids : ids;
  }
}

std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab) {
  const auto tiles = (vocab + 1023) / 1024;
  return (tiles > 2 ? tiles : 2) * kMtpCandidates;
}

void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream) {
  if (scores == nullptr)
    throw std::invalid_argument("invalid MTP candidate scores");
  SelectMtpCandidates<kMtpCandidates>(logits, ids, scratch_ids, scores, vocab,
                                      stream);
}

}  // namespace gufo::models::qwen38_flash_next::rocm
