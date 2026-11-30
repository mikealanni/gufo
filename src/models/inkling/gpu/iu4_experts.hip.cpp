// Rotated symmetric int4 x int4 WMMA path for Inkling's routed gate/up
// experts. The GEMM body follows the exact per-128 kernel of the dense int4
// port: a wave holds 16 gate features and the matching 16 up features, so the
// SiTU activation runs on the accumulators in registers.
#include "src/models/inkling/gpu/iu4_experts.hpp"

#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace gufo::models::inkling::iu4 {
namespace {

typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

constexpr int kLdsBytes = 32768 + 4096;
// Integer accumulators start at 1.5 * 2^23 so a signed int32 dot product
// leaves float(1.5 * 2^23 + c); one subtraction converts it exactly.
constexpr int kMagic = 0x4B400000;
constexpr float kMagicFloat = 12582912.0f;

__device__ __forceinline__ i32x8 MagicInit() {
  return (i32x8){kMagic, kMagic, kMagic, kMagic,
                 kMagic, kMagic, kMagic, kMagic};
}

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

// tanh(x) = sign(x) * (1 - e) / (1 + e), e = exp(-2|x|): a few instructions
// instead of the libm routine, whose register footprint slowed the whole GEMM.
__device__ __forceinline__ float FastTanh(float x) {
  const float e = __expf(-2.0f * fabsf(x));
  const float t = (1.0f - e) * __frcp_rn(1.0f + e);
  return copysignf(t, x);
}

__device__ __forceinline__ float Ue4m3(unsigned b) {
  const unsigned e = (b >> 3) & 15U, m = b & 7U;
  if (b == 0x7F)
    return 0.0f;
  return e == 0 ? static_cast<float>(m) * (1.0f / 512.0f)
                : (1.0f + static_cast<float>(m) * 0.125f) *
                      exp2f(static_cast<float>(e) - 7.0f);
}

// y = R v with R = D2 H D1 / 16 over one 256 block held in LDS (256 threads).
__device__ __forceinline__ void Rot256(float* v, const float* s1,
                                       const float* s2) {
  const int t = threadIdx.x;
  v[t] *= s1[t];
  for (int len = 1; len < 256; len <<= 1) {
    __syncthreads();
    if (t < 128) {
      const int i = (t / len) * 2 * len + (t % len);
      const float a = v[i], b = v[i + len];
      v[i] = a + b;
      v[i + len] = a - b;
    }
  }
  __syncthreads();
  v[t] *= s2[t] * (1.0f / 16.0f);
  __syncthreads();
}

// Quantizes the rotated 256 block in v (LDS): one scale per 128 half, signed
// codes into qc (LDS, as ints); returns this half's scale in `scale_out`.
__device__ __forceinline__ void QuantHalves(const float* v, int* qc,
                                            float* red, float& scale_out,
                                            bool round_scale_half,
                                            bool search_clip) {
  const int t = threadIdx.x;
  float a = fabsf(v[t]);
  for (int o = 16; o > 0; o >>= 1)
    a = fmaxf(a, __shfl_xor(a, o));
  if ((t & 31) == 0)
    red[t >> 5] = a;
  __syncthreads();
  const int g = t >> 7;
  const float amax = fmaxf(fmaxf(red[g * 4], red[g * 4 + 1]),
                           fmaxf(red[g * 4 + 2], red[g * 4 + 3]));
  float s = amax / 7.0f;
  if (search_clip) {
    // Scale minimizing the group's squared rounding error: try a few clipped
    // scales (each element's squared error summed over the 128-wide half).
    float best_err = 3.0e38f;
    float best_s = s;
    for (int ci = 0; ci < 8; ++ci) {
      const float sc = s * (1.0f - 0.04f * ci);
      const float q =
          sc > 0.0f ? fminf(7.0f, fmaxf(-8.0f, rintf(v[t] / sc))) : 0.0f;
      float e = v[t] - q * sc;
      e *= e;
      for (int o = 16; o > 0; o >>= 1)
        e += __shfl_xor(e, o);
      __syncthreads();
      if ((t & 31) == 0)
        red[t >> 5] = e;
      __syncthreads();
      const float tot =
          red[g * 4] + red[g * 4 + 1] + red[g * 4 + 2] + red[g * 4 + 3];
      __syncthreads();
      if (tot < best_err) {
        best_err = tot;
        best_s = sc;
      }
    }
    s = best_s;
  }
  if (round_scale_half)
    s = __half2float(__float2half(s));
  const float q = s > 0.0f ? fminf(7.0f, fmaxf(-8.0f, rintf(v[t] / s))) : 0.0f;
  qc[t] = static_cast<int>(q);
  scale_out = s;
  __syncthreads();
}

__global__ void __launch_bounds__(256)
    RepackKernel(const std::uint8_t* __restrict__ src,
                 std::size_t src_row_bytes, std::uint8_t* __restrict__ tiles,
                 std::uint16_t* __restrict__ scales, int rows, int k_src,
                 int k, const float* __restrict__ signs, bool clip_search) {
  __shared__ float v[256];
  __shared__ int qc[256];
  __shared__ float red[8];
  __shared__ float s1[256], s2[256];
  const int t = threadIdx.x;
  s1[t] = signs[t];
  s2[t] = signs[256 + t];
  const std::size_t gr = blockIdx.x;  // expert * rows + row
  const int expert = static_cast<int>(gr / rows);
  const int row = static_cast<int>(gr % rows);
  const std::uint8_t* sr = src + gr * src_row_bytes;
  const int groups = k >> 7;
  std::uint8_t* tiles_e =
      tiles + static_cast<std::size_t>(expert) * groups * rows * 64;
  std::uint16_t* scales_e =
      scales + static_cast<std::size_t>(expert) * groups * rows;
  constexpr float kMags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (int kb = 0; kb < k / 256; ++kb) {
    const int j = kb * 8 + (t >> 5);
    const int p = t & 31;
    const int byte = (p < 8) ? p : (p < 16) ? p - 8 : (p < 24) ? 8 + p - 16
                                                              : 8 + p - 24;
    float val = 0.0f;
    if (kb * 256 + t < k_src) {
      const unsigned raw = sr[j * 16 + byte];
      const unsigned nb =
          (p < 8 || (p >= 16 && p < 24)) ? (raw & 15U) : (raw >> 4);
      const float mag = kMags[nb & 7U];
      const float sc = Ue4m3(sr[k_src / 2 + j * 2 + (p >> 4)]);
      val = ((nb & 8U) ? -mag : mag) * sc;
    }
    v[t] = val;
    __syncthreads();
    Rot256(v, s1, s2);
    float s;
    QuantHalves(v, qc, red, s, true, clip_search);
    const int g = t >> 7;
    const int e = kb * 2 + g;
    if ((t & 127) == 0)
      scales_e[static_cast<std::size_t>(e) * rows + row] =
          __half_as_ushort(__float2half(s));
    if (t < 8) {
      const int gg = t >> 2, q = t & 3;
      const int ee = kb * 2 + gg;
      std::uint8_t bytes[16];
#pragma unroll
      for (int b = 0; b < 16; ++b) {
        const int c0 = qc[gg * 128 + 2 * (16 * q + b)] & 0xF;
        const int c1 = qc[gg * 128 + 2 * (16 * q + b) + 1] & 0xF;
        bytes[b] = static_cast<std::uint8_t>(c0 | (c1 << 4));
      }
      uint4 w;
      std::memcpy(&w, bytes, 16);
      const std::size_t dst =
          ((static_cast<std::size_t>(ee) * (rows >> 4) + (row >> 4)) * 4 + q) *
              256 +
          (row & 15) * 16;
      *reinterpret_cast<uint4*>(tiles_e + dst) = w;
    }
    __syncthreads();
  }
}

// Lane xor within a row of 16 as a DPP operand (strides 1 to 8); stride 16
// crosses rows and goes through the generic shuffle.
template<int kMask>
__device__ __forceinline__ float XorLanes(float v) {
  if constexpr (kMask < 16)
    return __int_as_float(__builtin_amdgcn_mov_dpp(
        __float_as_int(v), 0x160 | kMask, 0xF, 0xF, false));
  else
    return __shfl_xor(v, kMask);
}

__device__ __forceinline__ float Reduce16Max(float v) {
  v = fmaxf(v, XorLanes<8>(v));
  v = fmaxf(v, XorLanes<4>(v));
  v = fmaxf(v, XorLanes<2>(v));
  return fmaxf(v, XorLanes<1>(v));
}

// One workgroup per compact routed row, one wave per 256-wide K block: lane l
// owns elements 8l..8l+7. Register/DPP Walsh-Hadamard, one scale per 128.
__global__ void __launch_bounds__(1024)
    ActKernel(const __half* __restrict__ x,
              const std::int32_t* __restrict__ rows_in,
              const std::int32_t* __restrict__ rows_out,
              const std::int32_t* __restrict__ pad_bounds, int experts,
              int k_src, int k, std::uint8_t* __restrict__ tiles,
              float* __restrict__ scales, int padded_rows,
              const float* __restrict__ signs, float clip) {
  const int c = blockIdx.x;
  if (pad_bounds != nullptr && c >= pad_bounds[experts])
    return;
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int groups = k >> 7;
  const bool live = rows_out == nullptr || rows_out[c] >= 0;
  float v[8];
  if (live) {
    const std::size_t token =
        rows_in != nullptr ? static_cast<std::size_t>(rows_in[c]) : c;
    const bool inside = wave * 256 + lane * 8 < k_src;
    const uint4 raw = inside ? *reinterpret_cast<const uint4*>(
                                   x + token * k_src + wave * 256 + lane * 8)
                             : make_uint4(0, 0, 0, 0);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(h2[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] *= signs[lane * 8 + i];
#pragma unroll
    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if ((i & st) == 0) {
          const float a = v[i], b = v[i + st];
          v[i] = a + b;
          v[i + st] = a - b;
        }
    const auto stage = [&](auto mask_tag) {
      constexpr int m = decltype(mask_tag)::value;
      const bool hi = (lane & m) != 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float o = XorLanes<m>(v[i]);
        v[i] = hi ? (o - v[i]) : (v[i] + o);
      }
    };
    stage(std::integral_constant<int, 1>{});
    stage(std::integral_constant<int, 2>{});
    stage(std::integral_constant<int, 4>{});
    stage(std::integral_constant<int, 8>{});
    stage(std::integral_constant<int, 16>{});
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] *= 0.0625f * signs[256 + lane * 8 + i];
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = 0.0f;
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
  amax = Reduce16Max(amax);
  const float scale = amax * clip / 7.0f;
  const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
  std::uint32_t word = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int q = static_cast<int>(fminf(fmaxf(rintf(v[i] * inv), -8.0f), 7.0f));
    word |= static_cast<std::uint32_t>(q & 0xF) << (4 * i);
  }
  const int e = wave * 2 + (lane >> 4);
  const int l16 = lane & 15;
  const int chunk = l16 >> 1, j = l16 & 1;
  const std::size_t dst =
      (static_cast<std::size_t>(c >> 4) * groups + e) * 1024 +
      ((chunk & 1) * 16 + (c & 15)) * 32 + (chunk >> 1) * 8 + 4 * j;
  *reinterpret_cast<std::uint32_t*>(tiles + dst) = word;
  if (l16 == 0)
    scales[static_cast<std::size_t>(e) * padded_rows + c] = scale;
}

template<bool kDefer, bool kPair>
__device__ __forceinline__ void RoutedBody(
    const std::uint8_t* __restrict__ pw, const std::uint16_t* __restrict__ psc,
    const std::uint8_t* __restrict__ qs, const float* __restrict__ dsT,
    int Npad, int K, int M, int ff, int f0, int c0, int c_end,
    const std::int32_t* __restrict__ rows_out, __half* __restrict__ act,
    float es, float beta, float lb, char* lds) {
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lr = lane & 15, hi = lane >> 4;
  const int prow = 8 * (lr & 1) + (lr >> 1);
  const int wf = wave & 3, wth = wave >> 2;
  const int E = K >> 7;
  const char* gq = reinterpret_cast<const char*>(qs) +
                   static_cast<size_t>((c0 >> 4) + wave) * E * 1024 + lane * 32;
  const uint32_t lds_off = wave * 1024 + hi * 128 + lr * 8;
  const uint32_t aoff = (wth * 4) * 1024 + prow * 8;
  // pair: b = 0 gate features, b = 1 the matching up features; otherwise the
  // wave owns 32 consecutive output rows (two 16-row sub-tiles)
  const int fr0 = f0 + wf * (kPair ? 16 : 32);
  const int tb[2] = {fr0 >> 4, kPair ? (ff + fr0) >> 4 : (fr0 >> 4) + 1};
  const int mrow[2] = {fr0 + lr, kPair ? ff + fr0 + lr : fr0 + 16 + lr};

  // 16-token sub-tiles past the bucket's rows hold no work: skip their matrix
  // work and fold (wave-uniform).
  bool live_a[4];
  for (int a = 0; a < 4; ++a)
    live_a[a] = c0 + wth * 64 + a * 16 < c_end;

  float sum[4][2][8];
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 2; ++b)
      for (int j = 0; j < 8; ++j)
        sum[a][b][j] = 0.0f;

  float sxn[2] = {0.0f, 0.0f};
  i32x2 sa[2][4];
  const auto stage_load = [&](int e) {
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 2; ++i) {
        const uint4 v =
            *reinterpret_cast<const uint4*>(gq + (e + k) * 1024 + 16 * i);
        sa[k][2 * i] = i32x2{(int)v.x, (int)v.y};
        sa[k][2 * i + 1] = i32x2{(int)v.z, (int)v.w};
      }
      if (tid < 128)
        sxn[k] = dsT[static_cast<size_t>(e + k) * Npad + c0 + tid];
    }
  };
  const auto stage_store = [&](char* slot, int e) {
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < 4; ++i)
        *reinterpret_cast<i32x2*>(slot + k * 8192 + lds_off + i * 256) =
            sa[k][i];
      if (tid < 128)
        *reinterpret_cast<float*>(lds + 32768 + ((e + k) & 7) * 512 + tid * 4) =
            sxn[k];
    }
  };
  uint4 wc[2][4];
  uint4 wn[2][4];
  for (int b = 0; b < 2; ++b)
    for (int q = 0; q < 4; ++q)
      wc[b][q] = *reinterpret_cast<const uint4*>(
          reinterpret_cast<const char*>(pw) +
          (((size_t)0 * (M >> 4) + tb[b]) * 4 + q) * 256 + lr * 16);
  unsigned short scn[2];
  const auto meta_load = [&](int e) {
    for (int b = 0; b < 2; ++b)
      scn[b] = psc[static_cast<size_t>(e) * M + mrow[b]];
  };
  stage_load(0);
  stage_store(lds, 0);
  meta_load(0);
  __syncthreads();

  i32x8 Cp[2][2];
  for (int b = 0; b < 2; ++b)
    for (int a = 0; a < 2; ++a)
      Cp[b][a] = MagicInit();
  float scp[2] = {0.0f, 0.0f};
  const char* sslp = lds + 32768;

  const auto fold = [&](int h, i32x8(&C)[2][2], const float (&sc)[2],
                        const char* ssl) {
#pragma unroll
    for (int a2 = 0; a2 < 2; ++a2) {
      const int a = 2 * h + a2;
      if (!live_a[a])
        continue;
      float scf[8];
      const float4 s0 = *reinterpret_cast<const float4*>(
          ssl + (wth * 64 + 16 * a + 8 * hi) * 4);
      const float4 s1 = *reinterpret_cast<const float4*>(
          ssl + (wth * 64 + 16 * a + 8 * hi) * 4 + 16);
      const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
      for (int j = 0; j < 8; ++j) {
        scf[j] = sv[j];
        asm volatile("" : "+v"(scf[j]));
      }
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        for (int j = 0; j < 8; ++j)
          sum[a][b][j] = __builtin_fmaf(
              scf[j] * sc[b],
              __fsub_rn(__int_as_float(C[b][a2][j]), kMagicFloat),
              sum[a][b][j]);
        asm volatile(""
                     : "+v"(sum[a][b][0]), "+v"(sum[a][b][1]),
                       "+v"(sum[a][b][2]), "+v"(sum[a][b][3]),
                       "+v"(sum[a][b][4]), "+v"(sum[a][b][5]),
                       "+v"(sum[a][b][6]), "+v"(sum[a][b][7]));
      }
    }
    __builtin_amdgcn_sched_barrier(0);
  };

  const auto wmma = [&](int h, i32x8(&C)[2][2], const char* slot,
                        uint4(&wsrc)[2][4], uint4(&wdst)[2][4], bool reload,
                        int e) {
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      i32x2 ar[2];
      for (int a2 = 0; a2 < 2; ++a2)
        ar[a2] = *reinterpret_cast<const i32x2*>(slot + aoff +
                                                 (2 * h + a2) * 1024 + s * 128);
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const uint4 wq = wsrc[b][s >> 1];
        const i32x2 wv =
            (s & 1) ? i32x2{(int)wq.z, (int)wq.w} : i32x2{(int)wq.x, (int)wq.y};
#pragma unroll
        for (int a2 = 0; a2 < 2; ++a2)
          if (live_a[2 * h + a2])
            C[b][a2] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                true, ar[a2], true, wv, s == 0 ? MagicInit() : C[b][a2], false);
      }
      if (reload && (s & 1)) {
        for (int b = 0; b < 2; ++b)
          wdst[b][s >> 1] = *reinterpret_cast<const uint4*>(
              reinterpret_cast<const char*>(pw) +
              (((size_t)(e + 1) * (M >> 4) + tb[b]) * 4 + (s >> 1)) * 256 +
              lr * 16);
      }
      if (s != 7)
        __builtin_amdgcn_sched_barrier(0);
    }
  };

  const auto sub = [&](auto nxt_tag, int e, const char* slot,
                       uint4(&wsrc)[2][4], uint4(&wdst)[2][4]) {
    constexpr bool nxt = decltype(nxt_tag)::value;
    float sc[2];
    for (int b = 0; b < 2; ++b)
      sc[b] = __half2float(__ushort_as_half(scn[b]));
    __builtin_amdgcn_sched_barrier(0);
    if (nxt)
      meta_load(e + 1);
    __builtin_amdgcn_sched_barrier(0);
    i32x8 C0[2][2], C1[2][2];
    const char* ssl = lds + 32768 + (e & 7) * 512;
    if (kDefer)
      fold(1, Cp, scp, sslp);
    wmma(0, C0, slot, wsrc, wdst, nxt, e);
    fold(0, C0, sc, ssl);
    wmma(1, C1, slot, wsrc, wdst, false, e);
    if (kDefer) {
      for (int b = 0; b < 2; ++b)
        for (int a = 0; a < 2; ++a)
          Cp[b][a] = C1[b][a];
      scp[0] = sc[0];
      scp[1] = sc[1];
      sslp = ssl;
    } else {
      fold(1, C1, sc, ssl);
    }
  };
  int e = 0;
  for (; e + 2 < E; e += 2) {
    const char* slot = lds + (e & 2) * 8192;
    stage_load(e + 2);
    sub(std::true_type{}, e, slot, wc, wn);
    sub(std::true_type{}, e + 1, slot + 8192, wn, wc);
    stage_store(lds + ((e + 2) & 2) * 8192, e + 2);
    __syncthreads();
  }
  {
    const char* slot = lds + (e & 2) * 8192;
    sub(std::true_type{}, e, slot, wc, wn);
    sub(std::false_type{}, e + 1, slot + 8192, wn, wc);
  }
  if (kDefer)
    fold(1, Cp, scp, sslp);

  if constexpr (kPair) {
  // Epilogue: gate and up go to LDS as F16 (the K loop's buffers are dead
  // now), then every thread applies SiTU on coalesced rows. Keeping the
  // transcendentals out of the accumulator-live region stops the register
  // allocator from spilling the K loop.
  __syncthreads();
  __half* eg = reinterpret_cast<__half*>(lds);
  const int fi = wf * 16 + lr;
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int tl = wth * 64 + a * 16 + 8 * hi + j;
#pragma unroll
      for (int b = 0; b < 2; ++b)
        eg[(tl * 2 + b) * 64 + fi] = __float2half(sum[a][b][j] * es);
    }
  __syncthreads();
  for (int idx = tid; idx < kTokenTile * 64; idx += 256) {
    const int tl = idx >> 6, f2 = idx & 63;
    const int c = c0 + tl;
    if (c >= c_end)
      continue;
    const std::int32_t dst = rows_out[c];
    if (dst < 0)
      continue;
    const float g = __half2float(eg[(tl * 2) * 64 + f2]);
    const float u = __half2float(eg[(tl * 2 + 1) * 64 + f2]);
    act[static_cast<std::size_t>(dst) * ff + f0 + f2] = __float2half(
        beta * FastTanh(g / beta) * SigmoidF(g) * lb * FastTanh(u / lb));
  }
  } else {
    // Down projection: F16 rows through LDS, stored as coalesced 16-byte runs.
    __syncthreads();
    __half* ey = reinterpret_cast<__half*>(lds);
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int tl = wth * 64 + a * 16 + 8 * hi + j;
#pragma unroll
        for (int b = 0; b < 2; ++b)
          ey[tl * 128 + wf * 32 + b * 16 + lr] =
              __float2half(sum[a][b][j] * es);
      }
    __syncthreads();
    for (int idx = tid; idx < kTokenTile * 16; idx += 256) {
      const int tl = idx >> 4, f8 = idx & 15;
      const int c = c0 + tl;
      if (c >= c_end)
        continue;
      const std::int32_t dst = rows_out[c];
      if (dst < 0)
        continue;
      *reinterpret_cast<uint4*>(act + static_cast<std::size_t>(dst) * M + f0 +
                                f8 * 8) =
          *reinterpret_cast<const uint4*>(ey + tl * 128 + f8 * 8);
    }
  }
}

template<bool kPair>
__global__ void __launch_bounds__(256)
    RoutedKernel(const std::uint8_t* __restrict__ pw,
                 const std::uint16_t* __restrict__ psc,
                 const std::uint8_t* __restrict__ qs,
                 const float* __restrict__ dsT, int Npad, int K, int M, int ff,
                 const std::int32_t* __restrict__ tiles,
                 const std::int32_t* __restrict__ pad_bounds,
                 const std::int32_t* __restrict__ rows_out,
                 __half* __restrict__ out,
                 const float* __restrict__ expert_scale,
                 const float* __restrict__ situ) {
  __shared__ __attribute__((aligned(16))) char lds[kLdsBytes];
  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * kTokenTile;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  if (bucket_rows - t_local <= 0)
    return;
  const int E = K >> 7;
  const std::uint8_t* pw_e =
      pw + static_cast<std::size_t>(expert) * E * M * 64;
  const std::uint16_t* psc_e = psc + static_cast<std::size_t>(expert) * E * M;
  const int f0 = static_cast<int>(blockIdx.x) * (kPair ? kFeatureTile : 128);
  const float es = expert_scale != nullptr ? expert_scale[expert] : 1.0f;
  const int c0 = bucket_begin + t_local;
  const int c_end = bucket_begin + bucket_rows;
  const float beta = kPair ? situ[0] : 1.0f;
  const float lb = kPair ? situ[1] : 1.0f;
  if ((threadIdx.x >> 7) & 1)
    RoutedBody<true, kPair>(pw_e, psc_e, qs, dsT, Npad, K, M, ff, f0, c0,
                            c_end, rows_out, out, es, beta, lb, lds);
  else
    RoutedBody<false, kPair>(pw_e, psc_e, qs, dsT, Npad, K, M, ff, f0, c0,
                             c_end, rows_out, out, es, beta, lb, lds);
}

// Small-n (n <= 8) routed GEMV for the IU4 tile-major layout. The activation
// row is rotated with the same signed Hadamard (256 before and 256 after the
// butterfly), then dotted with the int4 weights, the per-128 scale of the
// weights applied per output row.
__global__ void __launch_bounds__(32)
    RotateActsKernel(const float* __restrict__ x,
                     const std::int32_t* __restrict__ xrow, int k_src, int k,
                     __half* __restrict__ act_rot,
                     const float* __restrict__ signs) {
  const int item = blockIdx.x;
  const int block = blockIdx.y;
  const int lane = threadIdx.x;
  const int token = xrow[item];
  const int col = block * 256 + lane * 8;
  const bool inside = col < k_src;
  const float* src = x + static_cast<std::size_t>(token) * k_src + col;
  float v[8];
  if (inside) {
    const float4 a = *reinterpret_cast<const float4*>(src);
    const float4 b = *reinterpret_cast<const float4*>(src + 4);
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] *= signs[lane * 8 + i];
#pragma unroll
  for (int st = 1; st < 8; st <<= 1)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if ((i & st) == 0) {
        const float a = v[i], b = v[i + st];
        v[i] = a + b;
        v[i + st] = a - b;
      }
  const auto stage = [&](auto mask_tag) {
    constexpr int m = decltype(mask_tag)::value;
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float o = XorLanes<m>(v[i]);
      v[i] = hi ? (o - v[i]) : (v[i] + o);
    }
  };
  stage(std::integral_constant<int, 1>{});
  stage(std::integral_constant<int, 2>{});
  stage(std::integral_constant<int, 4>{});
  stage(std::integral_constant<int, 8>{});
  stage(std::integral_constant<int, 16>{});
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] *= 0.0625f * signs[256 + lane * 8 + i];
  if (col < k) {
    __half2* o2 = reinterpret_cast<__half2*>(
        act_rot + static_cast<std::size_t>(item) * k + col);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      o2[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
  }
}

__global__ void __launch_bounds__(128)
    SmallGemvKernel(const std::uint8_t* __restrict__ tiles,
                    const std::uint16_t* __restrict__ scales,
                    const __half* __restrict__ act_rot,
                    const std::int32_t* __restrict__ ids,
                    const float* __restrict__ expert_scale,
                    float* __restrict__ y, int rows, int k) {
  const int item = blockIdx.x;
  const int expert = ids[item];
  const int row = blockIdx.y * 128 + threadIdx.x;
  if (row >= rows)
    return;
  if (expert < 0) {  // pruned expert: the routing weight is zero anyway
    y[static_cast<std::size_t>(item) * rows + row] = 0.0f;
    return;
  }
  const int groups = k >> 7;
  const std::uint8_t* tiles_e =
      tiles + static_cast<std::size_t>(expert) * groups * rows * 64;
  const std::uint16_t* scales_e =
      scales + static_cast<std::size_t>(expert) * groups * rows;
  const __half* act_row = act_rot + static_cast<std::size_t>(item) * k;
  float acc = 0.0f;
  for (int g = 0; g < groups; ++g) {
    const float scale = __half2float(
        __ushort_as_half(scales_e[static_cast<std::size_t>(g) * rows + row]));
    const std::uint8_t* row_tile = tiles_e +
                                   static_cast<std::size_t>(g) * rows * 64 +
                                   (row >> 4) * 1024 + (row & 15) * 16;
    float s = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 w = *reinterpret_cast<const uint4*>(row_tile + q * 256);
      const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&w);
#pragma unroll
      for (int b = 0; b < 16; ++b) {
        const int c0 = bytes[b] & 0x0F;
        const int c1 = bytes[b] >> 4;
        const int i0 = q * 32 + b * 2;
        const int i1 = q * 32 + b * 2 + 1;
        const int v0 = c0 < 8 ? c0 : c0 - 16;
        const int v1 = c1 < 8 ? c1 : c1 - 16;
        s += __half2float(act_row[g * 128 + i0]) * v0 +
             __half2float(act_row[g * 128 + i1]) * v1;
      }
    }
    acc += s * scale;
  }
  y[static_cast<std::size_t>(item) * rows + row] =
      acc * (expert_scale != nullptr ? expert_scale[expert] : 1.0f);
}

}  // namespace

void FillSigns(float* host_512) {
  unsigned st = 42;
  for (int i = 0; i < 256; ++i) {
    st = (st * 1103515245U + 12345U) & 0x7fffffffU;
    host_512[i] = ((st >> 16) & 1U) ? -1.0f : 1.0f;
  }
  st = 1042;
  for (int i = 0; i < 256; ++i) {
    st = (st * 1103515245U + 12345U) & 0x7fffffffU;
    host_512[256 + i] = ((st >> 16) & 1U) ? -1.0f : 1.0f;
  }
}

std::size_t WeightBytesPerExpert(std::size_t rows, std::size_t k) {
  return (k / 128) * rows * 64;
}
std::size_t ScaleBytesPerExpert(std::size_t rows, std::size_t k) {
  return (k / 128) * rows * 2;
}

void RepackExperts(const std::uint8_t* nvfp4, std::size_t src_row_bytes,
                   std::uint8_t* tiles, std::uint16_t* scales, int experts,
                   int rows, int k_src, int k, const float* signs,
                   hipStream_t stream) {
  // MSE-optimal weight scale search, on by default (INKLING_IU4_WCLIP=0 off)
  static const bool clip = std::getenv("INKLING_IU4_WCLIP") == nullptr ||
                           std::getenv("INKLING_IU4_WCLIP")[0] != '0';
  RepackKernel<<<static_cast<unsigned>(experts) * rows, 256, 0, stream>>>(
      nvfp4, src_row_bytes, tiles, scales, rows, k_src, k, signs, clip);
}

void QuantizeRoutedActs(const __half* x, const std::int32_t* rows_in,
                        const std::int32_t* rows_out,
                        const std::int32_t* pad_bounds, int experts,
                        int max_rows, int k_src, int k, std::uint8_t* tiles,
                        float* scales, int padded_rows, const float* signs,
                        hipStream_t stream) {
  static const float clip =
      std::getenv("INKLING_IU4_ACLIP") != nullptr
          ? static_cast<float>(std::atof(std::getenv("INKLING_IU4_ACLIP")))
          : 0.9f;  // activation scale = 0.9 * absmax / 7 (measured best)
  ActKernel<<<max_rows, (k / 256) * 32, 0, stream>>>(
      x, rows_in, rows_out, pad_bounds, experts, k_src, k, tiles, scales,
      padded_rows, signs, clip);
}

// Copies the already quantized token rows into the per-slot tile layout: 32-byte
// segments per (row, 128-block), one scale per (row, block).
__global__ void __launch_bounds__(256)
    GatherActs(const std::uint8_t* __restrict__ tok_tiles,
               const float* __restrict__ tok_scales, int tok_padded,
               const std::int32_t* __restrict__ rows_in,
               const std::int32_t* __restrict__ rows_out,
               const std::int32_t* __restrict__ pad_bounds, int experts,
               int groups, std::uint8_t* __restrict__ tiles,
               float* __restrict__ scales, int padded_rows) {
  const int c = blockIdx.x * 4 + (threadIdx.x >> 6);
  const int lane = threadIdx.x & 63;
  if (c >= pad_bounds[experts])
    return;
  const bool live = rows_out[c] >= 0;
  const int t = live ? rows_in[c] : 0;
  for (int u = lane; u < groups * 4; u += 64) {
    const int e = u >> 2, sg = (u >> 1) & 1, hf = u & 1;
    const std::size_t dst =
        (static_cast<std::size_t>(c >> 4) * groups + e) * 1024 +
        (sg * 16 + (c & 15)) * 32 + hf * 16;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (live) {
      const std::size_t src =
          (static_cast<std::size_t>(t >> 4) * groups + e) * 1024 +
          (sg * 16 + (t & 15)) * 32 + hf * 16;
      v = *reinterpret_cast<const uint4*>(tok_tiles + src);
    }
    *reinterpret_cast<uint4*>(tiles + dst) = v;
  }
  if (lane < groups)
    scales[static_cast<std::size_t>(lane) * padded_rows + c] =
        live ? tok_scales[static_cast<std::size_t>(lane) * tok_padded + t]
             : 0.0f;
}

void QuantizeRoutedActsOnce(const __half* x, int n, int k_src, int k,
                            std::uint8_t* tok_tiles, float* tok_scales,
                            int tok_padded, const std::int32_t* rows_in,
                            const std::int32_t* rows_out,
                            const std::int32_t* pad_bounds, int experts,
                            int max_rows, std::uint8_t* tiles, float* scales,
                            int padded_rows, const float* signs,
                            hipStream_t stream) {
  static const float clip =
      std::getenv("INKLING_IU4_ACLIP") != nullptr
          ? static_cast<float>(std::atof(std::getenv("INKLING_IU4_ACLIP")))
          : 0.9f;
  ActKernel<<<n, (k / 256) * 32, 0, stream>>>(
      x, nullptr, nullptr, nullptr, experts, k_src, k, tok_tiles, tok_scales,
      tok_padded, signs, clip);
  GatherActs<<<(max_rows + 3) / 4, 256, 0, stream>>>(
      tok_tiles, tok_scales, tok_padded, rows_in, rows_out, pad_bounds,
      experts, k >> 7, tiles, scales, padded_rows);
}

void SmallGemv(const std::uint8_t* tiles, const std::uint16_t* scales,
               const float* x, const std::int32_t* ids,
               const std::int32_t* xrow, const float* expert_scale, float* y,
               int rows, int k, int items, int k_src, __half* act_rot,
               const float* signs, hipStream_t stream) {
  const dim3 rgrid(static_cast<unsigned>(items), k / 256);
  RotateActsKernel<<<rgrid, 32, 0, stream>>>(x, xrow, k_src, k, act_rot, signs);
  const dim3 ggrid(static_cast<unsigned>(items), (rows + 127) / 128);
  SmallGemvKernel<<<ggrid, 128, 0, stream>>>(tiles, scales, act_rot, ids,
                                             expert_scale, y, rows, k);
}

void GateUpSitu(const std::uint8_t* tiles, const std::uint16_t* scales,
                const std::uint8_t* act_tiles, const float* act_scales,
                int padded_rows, const std::int32_t* tile_map,
                std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                const std::int32_t* rows_out, __half* act, int ff, int k,
                const float* expert_scale, const float* situ,
                hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(ff / kFeatureTile), n_tiles);
  RoutedKernel<true><<<grid, 256, 0, stream>>>(
      tiles, scales, act_tiles, act_scales, padded_rows, k, 2 * ff, ff,
      tile_map, pad_bounds, rows_out, act, expert_scale, situ);
}

void DownGemm(const std::uint8_t* tiles, const std::uint16_t* scales,
              const std::uint8_t* act_tiles, const float* act_scales,
              int padded_rows, const std::int32_t* tile_map,
              std::uint32_t n_tiles, const std::int32_t* pad_bounds,
              const std::int32_t* rows_out, __half* y, int rows, int k,
              const float* expert_scale, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(rows / 128), n_tiles);
  RoutedKernel<false><<<grid, 256, 0, stream>>>(
      tiles, scales, act_tiles, act_scales, padded_rows, k, rows, 0, tile_map,
      pad_bounds, rows_out, y, expert_scale, nullptr);
}

}  // namespace gufo::models::inkling::iu4
