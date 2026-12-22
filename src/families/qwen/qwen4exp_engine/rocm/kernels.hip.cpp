#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

#include <gufo/ext/experimental/steering_device.hpp>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp kernels: the hyper-connection mixers, embeddings, norms, elementwise
// activations and Q8 activation layouts. They follow the layouts and operator
// formulas in reference.cpp.

namespace gufo::models::qwen4exp::rocm {
namespace {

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

/// grid (hidden chunks of kThreads, tokens): the stream loop stays inside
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
  // Chunks vary fastest: consecutive blocks read one token's rows.
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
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
    inject[(static_cast<std::size_t>(t) * streams + threadIdx.x) * gridDim.x +
           blockIdx.x] = total;
  }
}

template<typename XnT>
__global__ void HcMixEpilogueVec4Kernel(const XnT* xn, const float* gate,
                                        const float* inject_w, float* mixed,
                                        float* inject, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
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
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.x +
           blockIdx.x] = total;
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
/// With kSteer, the block output row is steered by `steer` (the write's
/// direction, coefficient and mode) as it is read; every stream block of a
/// token reduces the same row in the same order, so all four see one row.
template<typename XnT, bool kSteer = false>
__global__ void HcCombineKernel(float* res, const float* block_out,
                                const float* inject, std::uint32_t inject_parts,
                                const float* gamma, XnT* xn, void* xn_q8,
                                std::uint32_t hidden, std::uint32_t streams,
                                float eps, void* xn_q8_1,
                                hip::SteeringTerm steer = {}) {
  __shared__ float shared[32];
  // The steering projection's partials (SteerRowScale).
  __shared__ float steer_partial[kSteer ? hip::kSteerThreads : 1];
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
    float sv[kSteer ? kHeld : 1];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * blockDim.x;
      const std::uint32_t k = i < hidden ? i : hidden - 1;
      r[c] = dst[k];
      b[c] = src[k];
      gv[c] = gamma != nullptr ? g[k] : 0.0f;
      if constexpr (kSteer)
        sv[c] = steer.v[k];
    }
    if constexpr (kSteer)
      hip::SteerHeldRow(b, sv, steer, hidden, steer_partial);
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
  float steer_scale = 0.0f;
  if constexpr (kSteer)
    steer_scale = hip::SteerRowScale([&](std::uint32_t i) { return src[i]; },
                                     steer, hidden, steer_partial);
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    float b = src[i];
    if constexpr (kSteer)
      b = hip::SteerElement(b, steer_scale, steer, i);
    const float v = dst[i] + b * w;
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

/// Writes inject partial `part` of token t (HcMixEpilogueF16Kernel<false>'s
/// grid (part, t)): `xh` holds this thread's four F16-rounded norm streams
/// at element (part * kThreads + threadIdx.x) * 4, zero past the row.
/// Reuses `shared` behind a barrier.
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden, std::uint32_t tx = threadIdx.x,
    bool store = true) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + tx) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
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
  if (store && tx < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[tx][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + tx) * parts + part] =
        total;
  }
}

/// HcCombineKernel over one token's whole hyper-connection row (all streams,
/// float4 lanes): a block owns streams * hidden elements in up to
/// kMaxChunks float4 per thread, keeps the updated residual in registers
/// between the two passes, reduces the four stream norms in one block
/// reduction, and quantizes each 32-wide block over its eight lanes with a
/// four-code store. Rows of four streams up to 2,560 wide.
/// Residual rows of a wide prefill pass: F32, or BF16 bits (Loom's
/// layout; rounded to nearest even on store) between the pass's combines.
__device__ __forceinline__ float4 LoadRes4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 LoadRes4(const std::uint16_t* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return float4{__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u)};
}
__device__ __forceinline__ void StoreRes4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ std::uint32_t Bf16Bits(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ void StoreRes4(std::uint16_t* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = uint2{Bf16Bits(v.x) | (Bf16Bits(v.y) << 16),
                                       Bf16Bits(v.z) | (Bf16Bits(v.w) << 16)};
}

/// The steering scale of block output row `src` for thread `tx` of a
/// kThreads part of a block (SteerRowScale: SteerKernel's order, through the
/// part's kThreads floats `partial`). `width` 0 (a part past the last token)
/// adds nothing. Every part of the block must call it: it holds block
/// barriers.
__device__ __forceinline__ float SteerScale4(const float* src,
                                             const hip::SteeringTerm& steer,
                                             std::uint32_t width,
                                             std::uint32_t tx, float* partial) {
  static_assert(kThreads == hip::kSteerThreads);
  return hip::SteerRowScale([src](std::uint32_t i) { return src[i]; }, steer,
                            width, partial, tx);
}
__device__ __forceinline__ float4 Steer4(float4 b, float scale,
                                         const hip::SteeringTerm& steer,
                                         std::uint32_t i) {
  const float4 v = *reinterpret_cast<const float4*>(steer.v + i);
  return float4{fmaf(scale, v.x, b.x), fmaf(scale, v.y, b.y),
                fmaf(scale, v.z, b.z), fmaf(scale, v.w, b.w)};
}
/// Stores row `src` steered in place once every lane of the block has read
/// it (a block barrier: every part must call it).
__device__ __forceinline__ void StoreSteered4(float* src, float scale,
                                              const hip::SteeringTerm& steer,
                                              std::uint32_t width,
                                              std::uint32_t tx) {
  __syncthreads();
  for (std::uint32_t i = tx * 4; i < width; i += kThreads * 4) {
    auto* p = reinterpret_cast<float4*>(src + i);
    *p = Steer4(*p, scale, steer, i);
  }
}

/// With kSteer, the block output row is steered by `steer` as it is read. A
/// deferring combine also stores the steered row back over the block output
/// once every lane has read it: the combine that settles the update (the
/// prior of HcCombineMoeF16Kernel, HcApplyDeferredKernel) rereads it.
template<typename XnT, bool kDefer = false, bool kInject = false,
         std::uint32_t kMaxChunks = 4 * kMaxKnownHidden / 4 / kThreads,
         typename ResT = float, std::uint32_t kHalves = 1, bool kSteer = false>
__global__ void HcCombineVec4Kernel(
    ResT* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    std::uint32_t n_tokens = ~0U, hip::SteeringTerm steer = {}) {
  constexpr std::uint32_t kStreams = 4;
  // kHalves tokens per block, one per 256-thread part, as in
  // HcCombineMoeF16Kernel: the parts share the gamma and inject reads.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  // The F16 norm row, regathered for the next mixer's inject partials.
  __shared__ __half2
      s_xn_parts[kHalves][kInject ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  auto& s_xn = s_xn_parts[half];
  __shared__ float steer_parts[kSteer ? kHalves * kThreads : 1];
  float* const steer_partial = steer_parts + (kSteer ? half * kThreads : 0);
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::size_t limit = tok_live ? hc_dim : 0;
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
  // A deferred update leaves the residual as it was and keeps the stream
  // weights; the next combine reapplies it (HcCombineMoeF16Kernel).
  if constexpr (kDefer) {
    if (tok_live && tx < kStreams) {
      defer_w[static_cast<std::size_t>(t) * kStreams + tx] = w[tx];
    }
  }
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
  float steer_scale = 0.0F;
  if constexpr (kSteer)
    steer_scale =
        SteerScale4(src, steer, tok_live ? hidden : 0, tx, steer_partial);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + tx) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < limit) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      const float4 r = LoadRes4(dst + e);
      float4 b = *reinterpret_cast<const float4*>(src + i);
      if constexpr (kSteer)
        b = Steer4(b, steer_scale, steer, i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      if constexpr (!kDefer) {
        StoreRes4(dst + e, v[c]);
      }
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if constexpr (kSteer && kDefer)
    StoreSteered4(const_cast<float*>(src), steer_scale, steer,
                  tok_live ? hidden : 0, tx);
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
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
    const std::uint32_t e = (c * kThreads + tx) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < limit) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
      if constexpr (std::is_same_v<XnT, float>) {
        *reinterpret_cast<float4*>(out) = n;
      } else {
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          s_xn[e / 2] = lo;
          s_xn[e / 2 + 1] = hi;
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
    if (e < limit) {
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
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    __syncthreads();
    for (std::uint32_t c = 0; c < parts; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 part[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
          const __half2 lo = s_xn[e / 2];
          const __half2 hi = s_xn[e / 2 + 1];
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden, tx,
                   tok_live);
    }
  }
}

/// HcCombineVec4Kernel<__half> with the MoE epilogue fused in: the block
/// output row is formed in registers from the routed experts' F16 rows,
/// their weights and the gated shared expert (MoeEpilogueVec4Kernel), so the
/// block output never round-trips memory. Threads own hidden lanes (up to
/// three float4 each) across the four streams.
///
/// With kSteer, the block output (the MoE write) is steered by `steer`: the
/// block builds the whole row first, reduces its projection, then applies
/// the update. A prior (deferred mixer) row is read already steered.
template<bool kNormalize, bool kPrior = false, bool kInject = false,
         std::uint32_t kMaxChunks = (kMaxKnownHidden / 4 + kThreads - 1) /
                                    kThreads,
         typename ResIn = float, typename ResOut = float,
         std::uint32_t kHalves = 1, bool kSteer = false>
__global__ void HcCombineMoeF16Kernel(
    ResOut* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const float* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out, const ResIn* res_src,
    std::uint32_t n_tokens, hip::SteeringTerm steer = {}) {
  constexpr std::uint32_t kStreams = 4;
  // kHalves tokens per block, one per 256-thread part: the parts read the
  // same gamma and inject weights at the same time, so all but the first
  // read hit the CU's caches. Each part runs the one-token code.
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  // A part past the last token reads that token and stores nothing.
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::uint32_t limit = tok_live ? hidden : 0;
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
  ResOut* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const ResIn* src_res = res_src + static_cast<std::size_t>(t) * hc_dim;
  // The block output: sum of the weighted expert rows plus the gated shared
  // expert, per hidden chunk.
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const __half* rows = expert_out + static_cast<std::size_t>(t) * used * hidden;
  // A steered row is built whole (the same arithmetic as below) before the
  // residual pass, which reads it from these registers. Its projection reads
  // the row back from shared memory in SteerKernel's order (SteerRowScale).
  float4 steered[kSteer ? kMaxChunks : 1];
  if constexpr (kSteer) {
    __shared__ float4 steer_rows[kHalves][kMaxChunks * kThreads];
    __shared__ float steer_parts[kHalves][kThreads];
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 b{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
#pragma unroll 8
        for (std::uint32_t k = 0; k < used; ++k) {
          const float wk = weights[t * used + k];
          const float4 e =
              Load4(rows + static_cast<std::size_t>(k) * hidden + i);
          b.x = __fmaf_rn(wk, e.x, b.x);
          b.y = __fmaf_rn(wk, e.y, b.y);
          b.z = __fmaf_rn(wk, e.z, b.z);
          b.w = __fmaf_rn(wk, e.w, b.w);
        }
        const float4 sh = *reinterpret_cast<const float4*>(
            shared_out + static_cast<std::size_t>(t) * hidden + i);
        b.x += g * sh.x;
        b.y += g * sh.y;
        b.z += g * sh.z;
        b.w += g * sh.w;
      }
      steered[c] = b;
      if (steer.ablate)
        steer_rows[half][c * kThreads + tx] = b;
    }
    float scale = steer.coefficient;
    if (steer.ablate) {
      __syncthreads();
      const float* row = reinterpret_cast<const float*>(steer_rows[half]);
      scale = hip::SteerRowScale([row](std::uint32_t i) { return row[i]; },
                                 steer, limit, steer_parts[half], tx);
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      if (i < limit)
        steered[c] = Steer4(steered[c], scale, steer, i);
    }
  }
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kPrior) {
      if (i < limit)
        prior = *reinterpret_cast<const float4*>(
            prior_out + static_cast<std::size_t>(t) * hidden + i);
    }
    // The residual rows load before the expert sum: none depends on it.
    float4 r_in[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      r_in[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit)
        r_in[s] =
            LoadRes4(src_res + (static_cast<std::size_t>(s) * hidden) + i);
    }
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if constexpr (kSteer) {
      b = steered[c];
    } else if (i < limit) {
      // Unrolled so the expert rows' loads issue together; the FMAs keep
      // their order.
#pragma unroll 8
      for (std::uint32_t k = 0; k < used; ++k) {
        const float wk = weights[t * used + k];
        const float4 e = Load4(rows + static_cast<std::size_t>(k) * hidden + i);
        b.x = __fmaf_rn(wk, e.x, b.x);
        b.y = __fmaf_rn(wk, e.y, b.y);
        b.z = __fmaf_rn(wk, e.z, b.z);
        b.w = __fmaf_rn(wk, e.w, b.w);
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
      if (i < limit) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 r = r_in[s];
        if constexpr (kPrior) {
          const float pw = prior_w[static_cast<std::size_t>(t) * kStreams + s];
          r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                     __fmaf_rn(prior.z, pw, r.z), __fmaf_rn(prior.w, pw, r.w)};
          // Retain the previous combine's F32 rounding boundary without
          // storing and reloading the intermediate residual.
          asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
        }
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        StoreRes4(dst + e, v[s][c]);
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
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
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
  const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 part[kInject ? kStreams : 1] = {};
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      // Every lane of the wave takes part in the block reductions below,
      // so lanes past the row carry zeros instead of leaving.
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      // Eight lanes hold one 32-wide block: absmax over them, then each
      // lane stores its four codes as one word.
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < limit) {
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
    if constexpr (kInject) {
      if (c < parts) {
        HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden,
                     tx, tok_live);
      }
    }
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

/// SwigluKernel over rows of `k` that also quantizes its output for the next
/// projection (the shared expert's down) into unpadded Q8_1 rows (k % 32 == 0,
/// so 32-lane groups are whole and stay within a row). The stored F32 keeps
/// SwigluKernel's values bit for bit, so every other consumer is unchanged.
__global__ void SwigluQ8PlainKernel(float* __restrict__ gate,
                                    const float* __restrict__ up,
                                    std::size_t count, void* x_q8) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = SiluF(gate[i]) * up[i];
  gate[i] = v;
  QuantizeQ8_1Lane(v, x_q8, i);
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

/// up = silu(gate) * up over F16 rows (the separate routed Q8_0 gate and
/// up projections), in F32, rounded once to F16.
__global__ void SwigluHalfInPlaceKernel(const __half* __restrict__ gate,
                                        __half* __restrict__ up,
                                        std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 2;
  if (i + 2 > count) {
    if (i < count) {
      up[i] = __float2half(SiluF(__half2float(gate[i])) * __half2float(up[i]));
    }
    return;
  }
  const float2 g = __half22float2(*reinterpret_cast<const __half2*>(gate + i));
  const float2 u = __half22float2(*reinterpret_cast<const __half2*>(up + i));
  *reinterpret_cast<__half2*>(up + i) =
      __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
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

/// Four columns per thread, one row per grid row (cols and stride multiples
/// of 4); each value rounds as NarrowKernel's does.
__global__ void NarrowRowsKernel(const float* x, __half* out,
                                 std::uint32_t cols, std::size_t stride,
                                 std::uint32_t row0) {
  const std::uint32_t c = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= cols) {
    return;
  }
  const std::size_t row = row0 + blockIdx.y;
  const float4 v = *reinterpret_cast<const float4*>(x + row * cols + c);
  __half* dst = out + row * stride + c;
  *reinterpret_cast<__half2*>(dst) = __halves2half2(__half(v.x), __half(v.y));
  *reinterpret_cast<__half2*>(dst + 2) =
      __halves2half2(__half(v.z), __half(v.w));
}

__global__ void ExpandQ8_0Kernel(const std::uint8_t* q8, float* out,
                                 std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    const std::uint8_t* blk = q8 + (i / 32) * 34;
    const __half d = *reinterpret_cast<const __half*>(blk);
    const auto q = static_cast<const std::int8_t*>(
        static_cast<const void*>(blk + 2))[i % 32];
    out[i] = __half2float(d) * static_cast<float>(q);
  }
}

// YarnRope travels to the kernels by value as a plain 20-byte argument.
// Every rope kernel is instantiated with and without YaRN (`kYarn`) and the
// launcher picks one on the host: a runtime branch in the default kernel let
// fast-math contract its rotation differently, so the default instantiation
// keeps the original code and only the YaRN one carries the extra work.
static_assert(std::is_trivially_copyable_v<YarnRope> && sizeof(YarnRope) == 20);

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
}  // namespace
namespace {

__global__ __launch_bounds__(256) void PrefetchRangesKernel(
    PrefetchRanges ranges, unsigned* sink) {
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
  // Keeps the loads; never true in practice, and sink is null.
  if (acc == 0x9e3779b9u && sink != nullptr)
    *sink = acc;
}
}  // namespace

void PrefetchRangesKernelLaunch(const PrefetchRanges& ranges,
                                std::uint32_t blocks, hipStream_t stream) {
  if (ranges.count == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(PrefetchRangesKernel, dim3(blocks), dim3(256), 0, stream,
                     ranges, nullptr);
}

void EmbedTokens(const void* table, WeightType type, const std::int32_t* tokens,
                 float* res, std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(EmbedKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     table, type, tokens, res, hidden, streams);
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
    hipLaunchKernelGGL(HcMixEpilogueKernel<4>, dim3(Blocks(hidden), n_tokens),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       inject, hidden, streams, mixed_q8);
    return;
  }
  hipLaunchKernelGGL(HcMixEpilogueKernel<0>, dim3(Blocks(hidden), n_tokens),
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
                     dim3(HcInjectPartsVec4(hidden), n_tokens), dim3(kThreads),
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
                     dim3(HcInjectPartsVec4(hidden), n_tokens), dim3(kThreads),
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
               bool decode, const hip::SteeringTerm& steer) {
  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (!decode && n_tokens >= 16 && streams == 4 && hidden % 128 == 0 &&
      hidden <= kMaxKnownHidden) {
    if (steer.v != nullptr) {
      constexpr std::uint32_t kMaxChunks = 4 * kMaxKnownHidden / 4 / kThreads;
      hipLaunchKernelGGL((HcCombineVec4Kernel<float, false, false, kMaxChunks,
                                              float, 1, true>),
                         dim3(n_tokens), dim3(kThreads), 0, stream, res,
                         block_out, inject, inject_parts, gamma, xn, nullptr,
                         hidden, eps, nullptr, nullptr, nullptr, ~0U, steer);
      return;
    }
    hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(n_tokens),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, eps, nullptr);
    return;
  }
  if (steer.v != nullptr) {
    hipLaunchKernelGGL((HcCombineKernel<float, true>), dim3(n_tokens, streams),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                       nullptr, steer);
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
                   std::uint32_t streams, float eps, hipStream_t stream,
                   const hip::SteeringTerm& steer) {
  if (gamma == nullptr || hidden % 32 != 0) {
    return false;
  }
  if (steer.v != nullptr) {
    hipLaunchKernelGGL((HcCombineKernel<float, true>), dim3(n_tokens, streams),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                       xn_q8, steer);
    return true;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8);
  return true;
}

/// Counters of IndexerDecodeFusedKernel, zero between launches.
struct IndexerFusedState {
  unsigned k_done;  ///< key projection blocks finished
  unsigned q_done;  ///< query projection blocks finished
  unsigned stored;  ///< raw key rows stored
  unsigned exited;  ///< blocks finished
};

constexpr std::uint32_t kIndexerHeads = 4;

constexpr std::uint32_t kIndexerDim = 128;

/// A sparse decode pass's indexer (one to eight rows) in one launch, as
/// consecutive block ranges: SmallGemmKernel's whole-pass rows of the key
/// and then the query projection (eight rows per block); StoreRowsKernel's
/// block per token once its key rows exist, and RmsNormKernel's block per
/// (token, head) of the queries followed by RopeKernel's pairs of that head;
/// then PoolBlocksKernel's blocks once every raw key row is stored. Every
/// wave, block and element keeps its kernel's arithmetic.
template<WeightType type, unsigned tokens, bool kYarn>
__launch_bounds__(kThreads) __global__ void IndexerDecodeFusedKernel(
    const void* wk, const void* wq, const float* x, std::uint32_t k, float* ik,
    float* iq, float* ring, const float* q_gamma, const float* k_gamma,
    __half* blocks, const std::uint32_t* first_block,
    const std::uint32_t* start_pos, std::uint32_t ratio,
    std::uint32_t rotary_dim, float theta, float eps, std::uint32_t capacity,
    std::uint32_t pool_blocks, const qwen::vision::DeviceRope* rope,
    [[maybe_unused]] YarnRope yarn, IndexerFusedState* st) {
  __shared__ float shared[32];
  __shared__ float v[256];
  constexpr std::uint32_t kRows = kThreads / 32;
  constexpr std::uint32_t d = kIndexerDim;
  constexpr std::uint32_t k_blocks = d / kRows;
  constexpr std::uint32_t q_blocks = kIndexerHeads * d / kRows;
  constexpr std::uint32_t norm_blocks = tokens * kIndexerHeads;
  const std::uint32_t total =
      k_blocks + q_blocks + tokens + norm_blocks + pool_blocks;
  std::uint32_t block = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % warpSize;
  if (block < k_blocks + q_blocks) {
    // SmallGemmKernel<type, tokens, false, true>.
    const bool key = block < k_blocks;
    const std::uint32_t row =
        (key ? block : block - k_blocks) * kRows + threadIdx.x / warpSize;
    if (key)
      SmallGemmRow<type, tokens, true>(wk, x, ik, d, k, row, lane);
    else
      SmallGemmRow<type, tokens, true>(wq, x, iq, kIndexerHeads * d, k, row,
                                       lane);
    FusedDone(key ? &st->k_done : &st->q_done);
  } else if ((block -= k_blocks + q_blocks) < tokens) {
    // StoreRowsKernel.
    FusedWait(&st->k_done, k_blocks);
    const std::uint32_t t = block;
    const std::uint32_t row = (*start_pos + t) & (capacity - 1);
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
      ring[static_cast<std::size_t>(row) * d + i] =
          ik[static_cast<std::size_t>(t) * d + i];
    }
    FusedDone(&st->stored);
  } else if ((block -= tokens) < norm_blocks) {
    // RmsNormKernel (groups 1), then RopeKernel's pairs of this head.
    FusedWait(&st->q_done, q_blocks);
    const std::uint32_t t = block / kIndexerHeads;
    const std::uint32_t h = block % kIndexerHeads;
    float* row = iq + static_cast<std::size_t>(block) * d;
    float ss = 0.0f;
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
      ss += row[i] * row[i];
    }
    ss = BlockSum(ss, shared);
    const float scale = rsqrtf(ss / static_cast<float>(d) + eps);
    for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
      row[i] = row[i] * scale * q_gamma[i];
    }
    __syncthreads();
    const std::uint32_t half = rotary_dim / 2;
    for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
      float freq = powf(theta, -2.0f * static_cast<float>(i) /
                                   static_cast<float>(rotary_dim));
      if constexpr (kYarn)
        freq = YarnFrequency(freq, i, yarn);
      float sn = 0.0f;
      float cs = 0.0f;
      qwen::vision::RopeSinCos(
          qwen::vision::RopePosition(rope, *start_pos + t, i) * freq, &sn, &cs);
      if constexpr (kYarn)
        YarnScale(sn, cs, yarn);
      const float a = row[i];
      const float b = row[i + half];
      if constexpr (kYarn) {
        row[i] = __fmaf_rn(a, cs, -__fmul_rn(b, sn));
        row[i + half] = __fmaf_rn(a, sn, __fmul_rn(b, cs));
      } else {
        row[i] = a * cs - b * sn;
        row[i + half] = a * sn + b * cs;
      }
    }
    (void)h;
  } else {
    // PoolBlocksKernel.
    block -= norm_blocks;
    FusedWait(&st->stored, tokens);
    const std::uint32_t b = *first_block + block;
    if (b < (*start_pos + tokens) / ratio) {
      const std::uint32_t i = threadIdx.x;
      float mean = 0.0f;
      if (i < d) {
        for (std::uint32_t r = 0; r < ratio; ++r) {
          const std::uint32_t row = (b * ratio + r) & (capacity - 1);
          mean += ring[static_cast<std::size_t>(row) * d + i];
        }
        mean /= static_cast<float>(ratio);
      }
      const float ss = BlockSum(i < d ? mean * mean : 0.0f, shared);
      const float scale = rsqrtf(ss / static_cast<float>(d) + eps);
      if (i < d) {
        v[i] = mean * scale * k_gamma[i];
      }
      __syncthreads();
      const std::uint32_t half = rotary_dim / 2;
      float outv = i < d ? v[i] : 0.0f;
      if (i < rotary_dim) {
        const std::uint32_t p = i < half ? i : i - half;
        float freq = powf(theta, -2.0f * static_cast<float>(p) /
                                     static_cast<float>(rotary_dim));
        if constexpr (kYarn)
          freq = YarnFrequency(freq, p, yarn);
        float sn = 0.0f;
        float cs = 0.0f;
        qwen::vision::RopeSinCos(
            qwen::vision::RopePosition(rope, b * ratio, p) * freq, &sn, &cs);
        if constexpr (kYarn)
          YarnScale(sn, cs, yarn);
        const float a = v[p];
        const float bb = v[p + half];
        outv = i < half ? a * cs - bb * sn : a * sn + bb * cs;
      }
      if (i < d) {
        blocks[static_cast<std::size_t>(b) * d + i] = __float2half_rn(outv);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == total - 1) {
    FusedClear(&st->k_done);
    FusedClear(&st->q_done);
    FusedClear(&st->stored);
    FusedClear(&st->exited);
  }
}

std::size_t IndexerFusedStateBytes() {
  return sizeof(IndexerFusedState);
}
namespace {

template<WeightType type, unsigned tokens>
void LaunchIndexerFused(const IndexerFusedArgs& a, hipStream_t stream) {
  constexpr std::uint32_t kRows = kThreads / 32;
  const std::uint32_t grid =
      (kIndexerDim + kIndexerHeads * kIndexerDim) / kRows +
      tokens * (1 + kIndexerHeads) + a.pool_blocks;
  auto* st = static_cast<IndexerFusedState*>(a.state);
  if (a.yarn.enabled != 0)
    hipLaunchKernelGGL((IndexerDecodeFusedKernel<type, tokens, true>),
                       dim3(grid), dim3(kThreads), 0, stream, a.wk, a.wq, a.x,
                       a.k, a.ik, a.iq, a.ring, a.q_gamma, a.k_gamma, a.blocks,
                       a.first_block, a.start_pos, a.ratio, a.rotary_dim,
                       a.theta, a.eps, a.capacity, a.pool_blocks, a.rope,
                       a.yarn, st);
  else
    hipLaunchKernelGGL((IndexerDecodeFusedKernel<type, tokens, false>),
                       dim3(grid), dim3(kThreads), 0, stream, a.wk, a.wq, a.x,
                       a.k, a.ik, a.iq, a.ring, a.q_gamma, a.k_gamma, a.blocks,
                       a.first_block, a.start_pos, a.ratio, a.rotary_dim,
                       a.theta, a.eps, a.capacity, a.pool_blocks, a.rope,
                       a.yarn, st);
}

template<WeightType type>
void IndexerFusedForType(const IndexerFusedArgs& a, hipStream_t stream) {
  switch (a.n_tokens) {
#define GUFO_INDEXER_FUSED(n) \
  case n:                     \
    return LaunchIndexerFused<type, n>(a, stream)
    GUFO_INDEXER_FUSED(1);
    GUFO_INDEXER_FUSED(2);
    GUFO_INDEXER_FUSED(3);
    GUFO_INDEXER_FUSED(4);
    GUFO_INDEXER_FUSED(5);
    GUFO_INDEXER_FUSED(6);
    GUFO_INDEXER_FUSED(7);
    GUFO_INDEXER_FUSED(8);
#undef GUFO_INDEXER_FUSED
    default:
      throw std::logic_error("fused indexer requires 1-8 token rows");
  }
}
}  // namespace

bool IndexerDecodeFused(const IndexerFusedArgs& a, hipStream_t stream) {
  // SmallGemmKernel's whole-pass rows need 16-byte rows of whole passes.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(a.wk) |
                        reinterpret_cast<std::uintptr_t>(a.wq) |
                        reinterpret_cast<std::uintptr_t>(a.x)) %
                           16 ==
                       0;
  if (a.state == nullptr || !aligned || a.k % (32 * 4 * 4) != 0 ||
      a.heads != kIndexerHeads || a.dim != kIndexerDim ||
      a.rotary_dim > kIndexerDim || a.n_tokens == 0 || a.n_tokens > 8 ||
      (a.capacity & (a.capacity - 1)) != 0)
    return false;
  switch (a.type) {
    case WeightType::kBF16:
      IndexerFusedForType<WeightType::kBF16>(a, stream);
      return true;
    case WeightType::kF16:
      IndexerFusedForType<WeightType::kF16>(a, stream);
      return true;
    case WeightType::kF32:
      IndexerFusedForType<WeightType::kF32>(a, stream);
      return true;
    default:
      return false;
  }
}

bool HcCombineMoeF16(float* res, const __half* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     const float* prior_out, const float* prior_w,
                     float* inject_out, const float* inject_w,
                     std::uint16_t* res16, bool res16_in,
                     const hip::SteeringTerm& steer) {
  if (streams != 4 || hidden % 128 != 0 || hidden > 3 * 4 * kThreads ||
      (gamma != nullptr && xn_q8 == nullptr) ||
      (inject_w != nullptr && (gamma == nullptr || prior_out == nullptr))) {
    return false;
  }
  constexpr std::uint32_t kHalves = 2;
  const auto typed =
      [&]<std::uint32_t kMaxChunks, bool kSteer, typename In, typename Out>(
          Out* out, const In* in) {
        const auto combine =
            inject_w != nullptr
                ? HcCombineMoeF16Kernel<true, true, true, kMaxChunks, In, Out,
                                        kHalves, kSteer>
            : prior_out != nullptr
                ? (gamma ? HcCombineMoeF16Kernel<true, true, false, kMaxChunks,
                                                 In, Out, kHalves, kSteer>
                         : HcCombineMoeF16Kernel<false, true, false, kMaxChunks,
                                                 In, Out, kHalves, kSteer>)
                : (gamma
                       ? HcCombineMoeF16Kernel<true, false, false, kMaxChunks,
                                               In, Out, kHalves, kSteer>
                       : HcCombineMoeF16Kernel<false, false, false, kMaxChunks,
                                               In, Out, kHalves, kSteer>);
        hipLaunchKernelGGL(combine, dim3((n_tokens + kHalves - 1) / kHalves),
                           dim3(kThreads * kHalves), 0, stream, out, expert_out,
                           weights, shared_out, gate, gate_stride, used, inject,
                           inject_parts, gamma, xn, xn_q8, hidden, eps,
                           prior_out, prior_w, inject_w, inject_out, in,
                           n_tokens, steer);
      };
  // A BF16 residual (res16) receives the update; it is read from res16 or,
  // the first time in a pass, from the F32 rows.
  const auto launch = [&]<std::uint32_t kMaxChunks, bool kSteer>() {
    if (res16 == nullptr)
      typed.template operator()<kMaxChunks, kSteer, float, float>(res, res);
    else if (res16_in)
      typed.template operator()<kMaxChunks, kSteer, std::uint16_t,
                                std::uint16_t>(res16, res16);
    else
      typed.template operator()<kMaxChunks, kSteer, float, std::uint16_t>(res16,
                                                                          res);
  };
  const bool steered = steer.v != nullptr;
  if (hidden <= 2 * 4 * kThreads) {
    if (steered)
      launch.template operator()<2, true>();
    else
      launch.template operator()<2, false>();
  } else {
    if (steered)
      launch.template operator()<3, true>();
    else
      launch.template operator()<3, false>();
  }
  return true;
}

/// res[t][s][i] += block_out[t][i] * w[t][s], the update a deferring
/// HcCombineVec4Kernel left out, in the same expression.
__global__ void HcApplyDeferredKernel(float* res, const float* block_out,
                                      const float* w, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t e = threadIdx.x * 4; e < hc_dim; e += kThreads * 4) {
    const std::uint32_t s = e / hidden;
    const std::uint32_t i = e - (s * hidden);
    const float ws = w[static_cast<std::size_t>(t) * kStreams + s];
    const float4 r = *reinterpret_cast<const float4*>(dst + e);
    const float4 b = *reinterpret_cast<const float4*>(src + i);
    *reinterpret_cast<float4*>(dst + e) =
        float4{__fmaf_rn(b.x, ws, r.x), __fmaf_rn(b.y, ws, r.y),
               __fmaf_rn(b.z, ws, r.z), __fmaf_rn(b.w, ws, r.w)};
  }
}

void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HcApplyDeferredKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, res, block_out, w, hidden);
}

__global__ void ExpandRes16Kernel(const std::uint16_t* src, float* dst,
                                  std::size_t count4) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(kThreads) + threadIdx.x;
  if (i < count4)
    StoreRes4(dst + 4 * i, LoadRes4(src + 4 * i));
}

void ExpandRes16(const std::uint16_t* src, float* dst, std::size_t count,
                 hipStream_t stream) {
  const std::size_t count4 = count / 4;
  hipLaunchKernelGGL(
      ExpandRes16Kernel,
      dim3(static_cast<unsigned>((count4 + kThreads - 1) / kThreads)),
      dim3(kThreads), 0, stream, src, dst, count4);
}
namespace {
/// HcCombineF16's one-block-per-token route (four streams).
template<bool kSteer>
bool HcCombineF16Vec4(float* res, const float* block_out, const float* inject,
                      std::uint32_t inject_parts, const float* gamma,
                      __half* xn, void* xn_q8, std::uint32_t n_tokens,
                      std::uint32_t hidden, float eps, hipStream_t stream,
                      float* defer_w, float* inject_out, const float* inject_w,
                      const std::uint16_t* res16,
                      const hip::SteeringTerm& steer) {
  // Inject-writing combines take token pairs (HcCombineVec4Kernel).
  constexpr std::uint32_t kPairs = 2;
  const auto launch = [&]<std::uint32_t kMaxChunks>() {
    if (res16 != nullptr) {
      // A deferring combine reads the BF16 residual and leaves it as is.
      auto* rows = const_cast<std::uint16_t*>(res16);
      if (inject_w != nullptr && gamma != nullptr)
        hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, true, kMaxChunks,
                                                std::uint16_t, kPairs, kSteer>),
                           dim3((n_tokens + kPairs - 1) / kPairs),
                           dim3(kThreads * kPairs), 0, stream, rows, block_out,
                           inject, inject_parts, gamma, xn, xn_q8, hidden, eps,
                           defer_w, inject_w, inject_out, n_tokens, steer);
      else
        hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, false, kMaxChunks,
                                                std::uint16_t, 1, kSteer>),
                           dim3(n_tokens), dim3(kThreads), 0, stream, rows,
                           block_out, inject, inject_parts, gamma, xn, xn_q8,
                           hidden, eps, defer_w, nullptr, nullptr, ~0U, steer);
      return true;
    }
    if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr) {
      // The inject partials may replace the logits this combine reads;
      // every thread reads them before its first barrier.
      hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, true, kMaxChunks,
                                              float, kPairs, kSteer>),
                         dim3((n_tokens + kPairs - 1) / kPairs),
                         dim3(kThreads * kPairs), 0, stream, res, block_out,
                         inject, inject_parts, gamma, xn, xn_q8, hidden, eps,
                         defer_w, inject_w, inject_out, n_tokens, steer);
      return true;
    }
    const auto combine =
        defer_w != nullptr ? HcCombineVec4Kernel<__half, true, false,
                                                 kMaxChunks, float, 1, kSteer>
                           : HcCombineVec4Kernel<__half, false, false,
                                                 kMaxChunks, float, 1, kSteer>;
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, res,
                       block_out, inject, inject_parts, gamma, xn, xn_q8,
                       hidden, eps, defer_w, nullptr, nullptr, ~0U, steer);
    return defer_w != nullptr;
  };
  if (hidden <= 2 * 4 * kThreads) {
    return launch.template operator()<8>();
  }
  return launch.template operator()<10>();
}
}  // namespace

bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w, float* inject_out, const float* inject_w,
                  const std::uint16_t* res16, const hip::SteeringTerm& steer) {
  // F16 prefill keeps the same reduction even for a one-token tail.
  if (streams == 4 && hidden % 128 == 0 && hidden <= kMaxKnownHidden) {
    return steer.v != nullptr
               ? HcCombineF16Vec4<true>(res, block_out, inject, inject_parts,
                                        gamma, xn, xn_q8, n_tokens, hidden, eps,
                                        stream, defer_w, inject_out, inject_w,
                                        res16, steer)
               : HcCombineF16Vec4<false>(res, block_out, inject, inject_parts,
                                         gamma, xn, xn_q8, n_tokens, hidden,
                                         eps, stream, defer_w, inject_out,
                                         inject_w, res16, steer);
  }
  if (steer.v != nullptr) {
    hipLaunchKernelGGL((HcCombineKernel<__half, true>), dim3(n_tokens, streams),
                       dim3(kThreads), 0, stream, res, block_out, inject,
                       inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                       nullptr, steer);
    return false;
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                     nullptr);
  return false;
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

void SwigluQ8Plain(float* gate, const float* up, std::size_t count, void* x_q8,
                   hipStream_t stream) {
  hipLaunchKernelGGL(SwigluQ8PlainKernel, dim3(Blocks(count)), dim3(kThreads),
                     0, stream, gate, up, count, x_q8);
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfKernel, dim3(Blocks((count + 3) / 4)),
                     dim3(kThreads), 0, stream, gate, up, out, count);
}

void SwigluHalfInPlace(const __half* gate, __half* up, std::size_t count,
                       hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfInPlaceKernel, dim3(Blocks((count + 1) / 2)),
                     dim3(kThreads), 0, stream, gate, up, count);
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

bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream) {
  if (count == 0 || count % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(SigmoidMulQ8Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count, x_q8);
  return true;
}

void ExpandQ8_0(const void* q8, float* out, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(ExpandQ8_0Kernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, static_cast<const std::uint8_t*>(q8), out, count);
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

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream) {
  NarrowActivations(x, out, bf16, count, count, "", "", "", 0, 0, stream);
}

void NarrowActivationRows(const float* x, __half* out, std::size_t rows,
                          std::size_t cols, std::size_t stride,
                          hipStream_t stream) {
  const unsigned blocks =
      static_cast<unsigned>((cols / 4 + kThreads - 1) / kThreads);
  constexpr std::size_t kMaxGridRows = 65535;
  for (std::size_t r0 = 0; r0 < rows; r0 += kMaxGridRows) {
    const auto n = static_cast<unsigned>(std::min(kMaxGridRows, rows - r0));
    hipLaunchKernelGGL(NarrowRowsKernel, dim3(blocks, n), dim3(kThreads), 0,
                       stream, x, out, static_cast<std::uint32_t>(cols), stride,
                       static_cast<std::uint32_t>(r0));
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
}  // namespace gufo::models::qwen4exp::rocm

// ---- ported from fork (ours-only) ----

#include <cstdio>
#include <cstdlib>
#include <hipcub/block/block_reduce.hpp>
#include <mutex>

#include "src/families/qwen/hip_common/quant_ops.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace gufo::models::qwen4exp::rocm {

// Single-checkpoint view of GdnCheckpoint for the ported fork GDN kernels
// (upstream carries an array of in-pass checkpoints; these launchers use one).
__device__ __forceinline__ float* GdnOneState(const GdnCheckpoint& c) {
  return c.count > 0 ? c.state[0] : nullptr;
}
__device__ __forceinline__ float* GdnOneHistory(const GdnCheckpoint& c) {
  return c.count > 0 ? c.history[0] : nullptr;
}
__device__ __forceinline__ std::uint32_t GdnOneTokens(const GdnCheckpoint& c) {
  return c.count > 0 ? c.tokens[0] : 0U;
}

/// One wave per Q8_0 block: decodes 32 consecutive Q6_K elements and writes
/// them as block_q8_0 (half scale, 32 int8).
__global__ void Q6KToQ8Kernel(const void* src, void* dst,
                              std::size_t n_blocks) {
  const std::size_t blk =
      static_cast<std::size_t>(blockIdx.x) * (blockDim.x / 32) +
      threadIdx.x / 32;
  if (blk >= n_blocks) {
    return;
  }
  const std::uint32_t lane = threadIdx.x % 32;
  const std::size_t e = blk * 32 + lane;
  const float v =
      RowElement(src, WeightType::kQ6_K, static_cast<std::uint32_t>(e));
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
constexpr int kGdnWaves =
    2;  // waves per block (tuned on this fork; upstream uses 4)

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
        if (GdnOneState(checkpoint) != nullptr &&
            w * kW + tl + 1 == GdnOneTokens(checkpoint)) {
          const int row = blockIdx.x * kRowsPerBlock + row_local(rr);
          auto* target = reinterpret_cast<float4*>(
              GdnOneState(checkpoint) +
              (static_cast<std::size_t>(h) * d + row) * d);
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
      if (GdnOneState(checkpoint) != nullptr &&
          t + 1 == GdnOneTokens(checkpoint)) {
        float* target = GdnOneState(checkpoint) +
                        static_cast<std::size_t>(h) * d * d + j * d + i0;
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

/// Per-head RMSNorm of the raw attention rows and the sigmoid output gate,
/// one wave per (token, head) row.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * d) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows.
// The NPU kernel's C tiles (512 x 128, row-major, 2x2 super blocks of 8x8
// blocks): the layout of the block-float output streams NpuDecodeOutput reads.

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
// Query rows scored per key load by the wide-prefill selector.
constexpr std::uint32_t kSelectTile = 8;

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

struct Q4_1Block {
  __half d;
  __half m;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q4_1Block) == 20, "block_q4_1 must be 20 bytes");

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
  return UploadGrid(gufo::quant::Iq2xxsGridWords(), 512, "iq2xxs-grid", &grid,
                    &once);
}

const std::uint32_t* Iq2sGridDevice() {
  static std::once_flag once;
  static std::uint32_t* grid = nullptr;
  return UploadGrid(gufo::quant::Iq2sGridWords(), 2048, "iq2s-grid", &grid,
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
  const std::size_t row_bytes =
      gufo::core::QuantizedRowBytes(static_cast<gufo::core::GgmlType>(type), k);
  const std::size_t groups = rows * (k / 16);
  hipLaunchKernelGGL(
      DequantRowsHalfKernel, dim3(Blocks(groups)), dim3(kThreads), 0, stream,
      static_cast<const std::uint8_t*>(weights), type, row_bytes, rows, k, out);
}

void RequantToQ8_0(const void* src, std::uint32_t type, std::uint32_t k,
                   std::size_t rows, void* dst, hipStream_t stream) {
  const std::size_t row_bytes =
      gufo::core::QuantizedRowBytes(static_cast<gufo::core::GgmlType>(type), k);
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
  return DenseF16Gemm(DenseWeights::kF16, w, x, out, batch, m, k, stream);
}

bool DenseHalfWeightGemm(const __half* w, const __half* x, float* out,
                         std::size_t batch, std::size_t m, std::size_t k,
                         hipStream_t stream, std::size_t ldx) {
  return DenseF16Gemm(DenseWeights::kF16, w, x, out, batch, m, k, stream, ldx);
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
  return chunks * (std::size_t{kGkh} * 3 * kGc * kGd * 2 +    // K, Q, K^T
                   std::size_t{kGkh} * 2 * kGc * kGc * 2 +    // KK, QK
                   std::size_t{kGhMax} * 2 * kGc * kGc * 2 +  // X, M
                   std::size_t{kGhMax} * 2 * kGc * 4);        // G, w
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

void WarmRangesLaunch(const WarmRanges& ranges, std::uint32_t blocks,
                      hipStream_t stream) {
  if (ranges.count == 0 || blocks == 0)
    return;
  hipLaunchKernelGGL(WarmRangesKernel, dim3(blocks), dim3(256), 0, stream,
                     ranges, nullptr);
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
}  // namespace gufo::models::qwen4exp::rocm
