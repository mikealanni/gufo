// Kernels of the DSpine2 drafter (dspine2_kernels.hpp). The target verifies
// every proposal, so these are plain F32 arithmetic.
#include <hip/hip_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/families/qwen/hip_common/rope.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dspine2_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::ds2 {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dspine2 ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
__device__ __forceinline__ float bsum256(float v, float* red) {
  v = wsum(v);
  const int w = threadIdx.x / 32;
  __syncthreads();
  if (threadIdx.x % 32 == 0)
    red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    t += red[i];
  return t;
}
__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}
__device__ __forceinline__ float silu(float x) {
  return x * sigm(x);
}

// k_quant_act of one 32-value block held by a wave (dflash2.hip).
__device__ __forceinline__ void act_q32(const KqOut& q, float h, int row, int b,
                                        int nb) {
  const int l = threadIdx.x % 32;
  const float v = (float)(_Float16)h;
  float mx = fabsf(v);
  const float sum = wsum(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  const float inv = mx > 0.f ? 127.f / mx : 0.f;
  const size_t tb = (size_t)(row / 16) * nb + b;
  const int r = row % 16;
  ((int8_t*)q.qa)[(tb * 32 + r + (l >> 4) * 16) * 16 + (l & 15)] =
      (int8_t)__float2int_rn(v * inv);
  if (l == 0) {
    const size_t si = tb * 16 + (r & 1) * 8 + (r >> 1);
    q.qs[si] = mx > 0.f ? mx / 127.f : 0.f;
    q.xs[si] = sum;
  }
}

static_assert(kMaxChain == rocm::kGdnChainRows);
constexpr int kPer = kWidth / 256;
// The kPer values per thread of row `row`, kWidth values from block `b0`.
__device__ __forceinline__ void put_row(const KqOut& q, const float* v, int row,
                                        int b0 = 0, int nb = kWidth / 32) {
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    act_q32(q, v[t], row, b0 + 8 * t + threadIdx.x / 32, nb);
}

// The kWidth values of a row held eight per thread, rms-normalized.
__device__ __forceinline__ void norm_row(float* v, const float* w, float eps,
                                         float* red) {
  float ss = 0.f;
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    ss += v[t] * v[t];
  const float inv = rsqrtf(bsum256(ss, red) / kWidth + eps);
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    v[t] *= inv * w[threadIdx.x + 256 * t];
}

__global__ void __launch_bounds__(256)
    k_store_taps(const _Float16* f, int pos0, _Float16* out) {
  const int r = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 4;
  const size_t ld = (size_t)kTaps * kWidth;
  *(uint2*)(out + (size_t)((pos0 + r) % kHistory) * ld + c) =
      *(const uint2*)(f + (size_t)r * ld + c);
}

__global__ void __launch_bounds__(256)
    k_load_taps(const _Float16* hist, const Control* ctl, const float* w,
                float eps, KqOut aux, _Float16* taps, _Float16* bnd) {
  __shared__ float red[8];
  const int pos = ctl->pos, first = ctl->first;
  const int b = blockIdx.x, tid = threadIdx.x;
  const size_t ld = (size_t)kTaps * kWidth;
  if (b > kAux) {  // a reader's boundary row
    const int i = b - kAux - 1, reader = i / kBoundary, r = i % kBoundary;
    const int p = pos - kBoundary + r;
    const _Float16* src = hist + (size_t)((p + kHistory) % kHistory) * ld +
                          (size_t)(kAux + reader) * kWidth;
#pragma unroll
    for (int t = 0; t < kPer; ++t) {
      const int c = tid + 256 * t;
      bnd[(size_t)i * kWidth + c] = p >= first && p >= 0 ? src[c] : (_Float16)0;
    }
    return;
  }
  const _Float16* src = hist + (size_t)((pos - 1) % kHistory) * ld +
                        (size_t)(b < kAux ? b : kTaps - 1) * kWidth;
  float v[kPer];
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int c = tid + 256 * t;
    v[t] = (float)src[c];
    taps[(size_t)b * kWidth + c] = src[c];
  }
  if (b == kAux)
    return;
  norm_row(v, w + (size_t)b * kWidth, eps, red);
  put_row(aux, v, 0, b * (kWidth / 32), kAux * (kWidth / 32));
}

// One half of the two entry inputs: the anchor's embedding, or the fused
// hidden state x + up.
template<bool kHidden>
__global__ void __launch_bounds__(256)
    k_entry(const float* embd, const _Float16* head_in, const float* up,
            const float* mtp_w, const float* slot_w, float eps, _Float16* mtp,
            _Float16* slot, float* rms) {
  __shared__ float red[8];
  const int tid = threadIdx.x;
  float v[kPer], ss = 0.f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int c = tid + 256 * t;
    v[t] = kHidden ? (float)head_in[c] + up[c] : embd[c];
    ss += v[t] * v[t];
  }
  const float mean = bsum256(ss, red) / kWidth;
  const float inv = rsqrtf(mean + eps);
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int c = tid + 256 * t;
    mtp[c] = (_Float16)(v[t] * inv * mtp_w[c]);
    slot[c] = (_Float16)(v[t] * inv * slot_w[c]);
  }
  if (!kHidden && tid == 0)
    rms[0] = sqrtf(fmaxf(mean, 1e-6f));
}

__global__ void __launch_bounds__(256)
    k_context(const float* base, const float* mix, const _Float16* taps,
              const float* w, float eps, KqOut ctx) {
  __shared__ float red[8];
  const int l = blockIdx.x, tid = threadIdx.x;
  float v[kPer];
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int c = tid + 256 * t;
    v[t] = base[c];
#pragma unroll
    for (int i = 0; i <= kAux; ++i)
      v[t] += mix[l * (kAux + 1) + i] * (float)taps[(size_t)i * kWidth + c];
  }
  norm_row(v, w, eps, red);
  put_row(ctx, v, l);
}

__global__ void __launch_bounds__(256)
    k_block_rows(const float* embd, const float* delta, const float* lat,
                 const _Float16* up, const float* slot_embed, const float* rms,
                 const float* ctx, float* x) {
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  float y = 0.f;
  if (r == 0) {
    y = embd[c] + delta[c] + ctx[c];
  } else if (r < kDraft) {
    const float* la = lat + (r - 1) * kSlotRank;
    const _Float16* u = up + (size_t)(r - 1) * kSlotRank * kWidth + c;
    float s = slot_embed[(r - 1) * kWidth + c];
    for (int i = 0; i < kSlotRank; ++i)
      s += silu(la[i]) * (float)u[(size_t)i * kWidth];
    y = rms[0] * s + ctx[c];
  }
  x[(size_t)r * kWidth + c] = y;
}

__global__ void __launch_bounds__(256)
    k_norm(const float* x, const float* w, float eps, float* h, _Float16* h16,
           KqOut q) {
  __shared__ float red[8];
  const size_t row = (size_t)blockIdx.x * kWidth;
  float v[kPer];
#pragma unroll
  for (int t = 0; t < kPer; ++t)
    v[t] = x[row + threadIdx.x + 256 * t];
  norm_row(v, w, eps, red);
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const size_t c = row + threadIdx.x + 256 * t;
    if (h)
      h[c] = v[t];
    if (h16)
      h16[c] = (_Float16)v[t];
  }
  if (q.qa)
    put_row(q, v, blockIdx.x);
}

__global__ void __launch_bounds__(256)
    k_residual(const float* y, const float* coef, const float* base,
               const float* add, float* x, const float* w, float eps, float* h,
               _Float16* h16, KqOut q) {
  constexpr int kGroups = kCoef / 4;
  __shared__ float red[8];
  const int r = blockIdx.x;
  const float* cf = coef + (size_t)r * kCoef + 2 * kGroups;
  const float* b = base + 2 * kWidth;
  float v[kPer];
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int c = threadIdx.x + 256 * t, g = c / 16;
    const size_t i = (size_t)r * kWidth + c;
    float s = x[i] + (b[c] + cf[g]) * y[i];
    if (r > 0)
      s += (b[kWidth + c] + cf[kGroups + g]) * y[i - kWidth];
    if (add && r < kDraft)
      s += add[c];
    x[i] = v[t] = s;
  }
  if (!w)
    return;
  norm_row(v, w, eps, red);
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const size_t i = (size_t)r * kWidth + threadIdx.x + 256 * t;
    if (h)
      h[i] = v[t];
    if (h16)
      h16[i] = (_Float16)v[t];
  }
  if (q.qa)
    put_row(q, v, r);
}

__global__ void __launch_bounds__(256)
    k_sum(const float* a, const float* b, const float* c, float* out, KqOut q) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  float v = a[i];
  if (b)
    v += b[i];
  if (c)
    v += c[i];
  if (out)
    out[i] = v;
  if (q.qa)
    act_q32(q, v, i / kWidth, i % kWidth / 32, kWidth / 32);
}

__global__ void __launch_bounds__(256)
    k_silu(const float* x, const float* u, int n, int ld, KqOut out) {
  const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  float v = 0.f;
  if (c < n) {
    v = silu(x[(size_t)r * n + c]);
    if (u)
      v *= u[(size_t)r * n + c];
  }
  act_q32(out, v, r, c / 32, ld / 32);
}

// Block per (row, head): heads [0, kHeads) queries, then keys.
__global__ void __launch_bounds__(64)
    k_head_norm_rope(float* q, float* k, const float* qn, const float* qs,
                     const float* kn, const Control* ctl, float theta,
                     float eps) {
  __shared__ float red[2];
  const int pos = ctl->pos;
  constexpr int kHalf = kRotary / 2;
  const int r = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int wave = tid / 32, l = tid % 32;
  const bool isq = h < kHeads;
  float* x = isq ? q + (size_t)r * kQ + h * kHeadDim
                 : k + (size_t)r * kKv + (h - kHeads) * kHeadDim;
  const float* w = isq ? qn : kn;
  const int i[4] = {wave * 64 + l, wave * 64 + 32 + l, wave * 64 + 128 + l,
                    wave * 64 + 160 + l};
  float v[4], ss = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    v[c] = x[i[c]];
    ss += v[c] * v[c];
  }
  ss = wsum(ss);
  if (l == 0)
    red[wave] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHeadDim + eps);
#pragma unroll
  for (int c = 0; c < 4; ++c)
    v[c] *= inv * w[i[c]];
  if (wave == 0) {
    const float freq = powf(theta, -(float)l / kHalf);
    float sn, cs;
    qwen::vision::RopeSinCos((pos + r) * freq, &sn, &cs);
    const float a = v[0], b = v[1];
    v[0] = a * cs - b * sn;
    v[1] = b * cs + a * sn;
  }
#pragma unroll
  for (int c = 0; c < 4; ++c)
    x[i[c]] = isq ? v[c] * qs[h * kHeadDim + i[c]] : v[c];
}

typedef _Float16 v16h_t __attribute__((ext_vector_type(16)));
typedef float v8f_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16h_t cat16(uint4 a, uint4 b) {
  v16h_t r;
  __builtin_memcpy(&r, &a, 16);
  __builtin_memcpy((char*)&r + 16, &b, 16);
  return r;
}

// Block: (two query heads, split of the keys). Keys are the cached rows
// [lo, pos), then the block rows.
__global__ void __launch_bounds__(256) k_attention(AttnArgs a) {
  constexpr int NQ = kRows, NR = 2, D = kHeadDim, KP = D + 8;
  constexpr int SR = NR * NQ + 1, kPairs = kHeads / kKvHeads / NR;
  const int kvh = blockIdx.x / kPairs, qh0 = blockIdx.x * NR;
  const int split = blockIdx.y, t = threadIdx.x, w = t / 32, l = t % 32;
  const int lo = a.c->lo, nctx = a.c->pos - lo, nkeys = nctx + NQ;
  const int per = ((nkeys + a.splits - 1) / a.splits + 31) / 32 * 32;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  constexpr float scale = 0.0625f;  // 1 / sqrt(kHeadDim)
  __shared__ __attribute__((aligned(16))) _Float16 sq[NR * NQ][KP];
  __shared__ __attribute__((aligned(16))) union {
    _Float16 sk[32][KP];
    _Float16 sv[32][D];
  } skv;
  __shared__ float ss[2][32][SR];
  __shared__ float2 sp[8][32];
  {
    const int row = t / 16, col = (t % 16) * 16;
    const float* qp =
        a.q + (size_t)(row % NQ) * kQ + (qh0 + row / NQ) * D + col;
#pragma unroll
    for (int c = 0; c < 16; ++c)
      sq[row][col + c] = (_Float16)(qp[c] * scale);
  }
  const int lk = t / 8, lp = t % 8;
  uint4 rk[4], rv[4];
  const auto fetch = [&](int t0) {
    const int j = t0 + lk;
#pragma unroll
    for (int m = 0; m < 4; ++m)
      rk[m] = rv[m] = make_uint4(0, 0, 0, 0);
    if (j >= k1)
      return;
    if (j < nctx) {
      const size_t at = (size_t)(lo + j) * kKv + kvh * D + 32 * lp;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        rk[m] = *(const uint4*)(a.kc + at + 8 * m);
        rv[m] = *(const uint4*)(a.vc + at + 8 * m);
      }
      return;
    }
    const size_t at = (size_t)(j - nctx) * kKv + kvh * D + 32 * lp;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      _Float16 hk[8], hv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        hk[i] = (_Float16)a.k[at + 8 * m + i];
        hv[i] = (_Float16)a.v[at + 8 * m + i];
      }
      __builtin_memcpy(&rk[m], hk, 16);
      __builtin_memcpy(&rv[m], hv, 16);
    }
  };
  float m[NR], s[NR], o[NR][8];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    m[r] = -INFINITY;
    s[r] = 0.f;
#pragma unroll
    for (int c = 0; c < 8; ++c)
      o[r][c] = 0.f;
  }
  for (int t0 = k0; t0 < k1; t0 += 32) {
    fetch(t0);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *(uint4*)&skv.sk[lk][32 * lp + 8 * i] = rk[i];
    __syncthreads();
    if (w < 4) {
      const int kb = w & 1, dh = w >> 1, j16 = l & 15, half = l >> 4;
      const _Float16* kr = skv.sk[kb * 16 + j16] + dh * 128;
      const _Float16* qr = sq[j16] + dh * 128;
      v8f_t c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 8; ++q)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*(const uint4*)(kr + 16 * q),
                  *(const uint4*)(kr + 16 * q + 8)),
            cat16(*(const uint4*)(qr + 16 * q),
                  *(const uint4*)(qr + 16 * q + 8)),
            c);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ss[dh][kb * 16 + 2 * i + half][j16] = c[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *(uint4*)&skv.sv[lk][32 * lp + 8 * i] = rv[i];
    const int key = t0 + l;
    float pr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int R = NR * w + r;
      const bool ok = key < k1 && key <= nctx + R % NQ;
      const float x = ok ? ss[0][l][R] + ss[1][l][R] : -INFINITY;
      float mt = x;
#pragma unroll
      for (int y = 16; y > 0; y >>= 1)
        mt = fmaxf(mt, __shfl_xor(mt, y, 32));
      pr[r] = 0.f;
      if (mt > -INFINITY) {
        const float mn = fmaxf(m[r], mt);
        const float al = m[r] > -INFINITY ? __expf(m[r] - mn) : 0.f;
        pr[r] = ok ? __expf(x - mn) : 0.f;
        s[r] = s[r] * al + pr[r];
#pragma unroll
        for (int c = 0; c < 8; ++c)
          o[r][c] *= al;
        m[r] = mn;
      }
    }
    sp[w][l] = make_float2(pr[0], pr[1]);
    __syncthreads();
    const int nk = min(32, k1 - t0);
#pragma unroll 4
    for (int k = 0; k < nk; ++k) {
      const uint4 raw = *(const uint4*)&skv.sv[k][8 * l];
      _Float16 hv[8];
      __builtin_memcpy(hv, &raw, 16);
      const float2 p = sp[w][k];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        o[0][c] += p.x * (float)hv[c];
        o[1][c] += p.y * (float)hv[c];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float st = wsum(s[r]);
    const int R = NR * w + r, h = qh0 + R / NQ, row = R % NQ;
    float* e = a.ws + (((size_t)h * a.splits + split) * NQ + row) * (D + 2);
#pragma unroll
    for (int c = 0; c < 8; ++c)
      e[2 + 8 * l + c] = o[r][c];
    if (l == 0) {
      e[0] = m[r];
      e[1] = st;
    }
  }
}

// The splits' sums, the sink's mass and the output gate: block per
// (head, row).
__global__ void __launch_bounds__(256) k_attention_combine(AttnArgs a) {
  constexpr int D = kHeadDim;
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const float* ws = a.ws + ((size_t)h * a.splits * kRows + r) * (D + 2);
  const size_t step = (size_t)kRows * (D + 2);
  __shared__ float sf[kSplits], sm;
  if (d < 32) {
    const float mx = d < a.splits ? ws[d * step] : -INFINITY;
    float v = fmaxf(mx, a.sink[h]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      v = fmaxf(v, __shfl_xor(v, o, 32));
    const float f = mx == -INFINITY ? 0.f : __expf(mx - v);
    sf[d] = f;
    const float mass = wsum(d < a.splits ? f * ws[d * step + 1] : 0.f);
    if (d == 0)
      sm = mass + __expf(a.sink[h] - v);
  }
  __syncthreads();
  float sum = 0.f;
  for (int x = 0; x < a.splits; ++x)
    sum += ws[x * step + 2 + d] * sf[x];
  const size_t at = (size_t)r * kQ + h * D + d;
  act_q32(a.out, sum / sm * sigm(a.gate[at]), r, (h * D + d) / 32, kQ / 32);
}

// Block per value head, thread per value dimension (and key dimension).
__global__ void __launch_bounds__(128) k_gdn_read(GdnArgs a) {
  constexpr int D = kGdnHead, N = kDraft, kVec = 2 * N;
  const int h = blockIdx.x, kh = h % kKeyHeads, i = threadIdx.x;
  const int w = i / 32, l = i % 32;
  const bool block = a.kv != nullptr;
  const int nv = block ? kVec : N;
  const int chain_start = a.c->chain_start, chain_rows = a.c->chain_rows;
  __shared__ __attribute__((aligned(16))) float vec[kVec][D];
  __shared__ float red[kVec][4];
  __shared__ float gram[kVec][N];  // vec . k_t
  __shared__ float seen[kMaxChain][kVec];
  const auto conv = [&](const float* cur, const float* old, int ld, int at,
                        const float* taps, int r) {
    float y = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int p = r + t;  // row p of [kBoundary old rows, block rows]
      y += taps[t] * (p < kBoundary ? old[(size_t)p * ld + at]
                                    : cur[(size_t)(p - kBoundary) * ld + at]);
    }
    return y;
  };
  // the normalized queries, then the block's keys
  const int kc = kh * D + i;
  float x[kVec];
  for (int n = 0; n < nv; ++n) {
    x[n] = silu(n < N ? conv(a.q, a.q_old, kKeys, kc, a.conv + 4 * kc, n)
                      : conv(a.kv, a.kv_old, kKeys + kValues, kc,
                             a.conv + 4 * (kKeys + kc), n - N));
    const float ss = wsum(x[n] * x[n]);
    if (l == 0)
      red[n][w] = ss;
  }
  __syncthreads();
  for (int n = 0; n < nv; ++n)
    vec[n][i] =
        x[n] * rsqrtf(red[n][0] + red[n][1] + red[n][2] + red[n][3] + 1e-6f);
  __syncthreads();
  if (block)
    for (int p = w; p < kVec * N; p += 4) {
      const float* u = vec[p / N];
      const float* k = vec[N + p % N];
      float s = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c)
        s += u[l + 32 * c] * k[l + 32 * c];
      s = wsum(s);
      if (l == 0)
        gram[p / N][p % N] = s;
    }
  const size_t row_floats = (size_t)kKeys + kValueHeads * (size_t)(D + 2);
  const auto update = [&](int t) {
    return a.ring +
           (size_t)((chain_start + t) % (int)rocm::kGdnChainSlots) * row_floats;
  };
  for (int p = w; p < chain_rows * nv; p += 4) {
    const float* key = update(p / nv) + kh * D + l;
    const float* u = vec[p % nv] + l;
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c)
      s += key[32 * c] * u[32 * c];
    s = wsum(s);
    if (l == 0)
      seen[p / nv][p % nv] = s;
  }
  __syncthreads();
  // the stored state's reads, then its pending updates'
  const float* st = a.state + ((size_t)h * D + i) * D;
  float rd[kVec];
#pragma unroll
  for (int n = 0; n < kVec; ++n)
    rd[n] = 0.f;
  for (int k = 0; k < D; k += 4) {
    const float4 e = *(const float4*)(st + k);
#pragma unroll
    for (int n = 0; n < kVec; ++n) {
      if (n >= nv)
        continue;
      const float4 u = *(const float4*)&vec[n][k];
      rd[n] += e.x * u.x + e.y * u.y + e.z * u.z + e.w * u.w;
    }
  }
  for (int t = 0; t < chain_rows; ++t) {
    const float* u = update(t) + kKeys;
    const float decay = u[h],
                be = u[kValueHeads + h] * u[2 * kValueHeads + h * D + i];
    for (int n = 0; n < nv; ++n)
      rd[n] = rd[n] * decay + be * seen[t][n];
  }
  constexpr float scale = 0.08838834764831845f;  // 1 / sqrt(kGdnHead)
  float o[N];
  if (!block) {
#pragma unroll
    for (int r = 0; r < N; ++r)
      o[r] = rd[r] * scale;
  } else {
    // S_r = g_r S_{r-1} + delta_r k_r^T, delta_r = beta_r (v_r - g_r S_{r-1}
    // k_r); o_r = S_r q_r
    const int vc = kKeys + h * D + i;
    float cum[N], delta[N], g = 0.f;
#pragma unroll 1
    for (int r = 0; r < N; ++r) {
      const float al = a.ab[(size_t)r * 2 * kValueHeads + h] + a.dt[h];
      const float be =
          sigm(a.ab[(size_t)r * 2 * kValueHeads + kValueHeads + h]);
      g += a.a[h] * (al > 20.f ? al : log1pf(__expf(al)));
      cum[r] = g;
      float sk = rd[N + r] * __expf(g), sq = rd[r] * __expf(g);
      for (int t = 0; t < r; ++t) {
        const float f = delta[t] * __expf(g - cum[t]);
        sk += f * gram[N + r][t];
        sq += f * gram[r][t];
      }
      const float v = silu(conv(a.kv, a.kv_old, kKeys + kValues, vc,
                                a.conv + 4 * (kKeys + vc), r));
      delta[r] = be * (v - sk);
      o[r] = (sq + delta[r] * gram[r][r]) * scale;
    }
  }
#pragma unroll 1
  for (int r = 0; r < N; ++r) {
    const float ss = wsum(o[r] * o[r]);
    if (l == 0)
      red[r][w] = ss;
  }
  __syncthreads();
#pragma unroll 1
  for (int r = 0; r < kRows; ++r) {
    const size_t at = (size_t)r * kValues + h * D + i;
    float y = 0.f;
    if (r < N)
      y = o[r] * a.norm[i] * sigm(a.z[at]) *
          rsqrtf((red[r][0] + red[r][1] + red[r][2] + red[r][3]) / D + a.eps);
    act_q32(a.out, y, r, (h * D + i) / 32, kValues / 32);
  }
}

__global__ void __launch_bounds__(256)
    k_bridge_embed(const float* vals, const int* ids, float beta,
                   const _Float16* core, const float* embd, const float* w,
                   float eps, KqOut out) {
  __shared__ float red[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  float v[kPer];
  if (r == 0 || r >= kDraft) {
#pragma unroll
    for (int t = 0; t < kPer; ++t)
      v[t] = r == 0 ? embd[tid + 256 * t] : 0.f;
  } else {
    const float* q = vals + (r - 1) * kBridgeTop;  // largest first
    float p[kBridgeTop], z = 0.f;
#pragma unroll
    for (int j = 0; j < kBridgeTop; ++j) {
      p[j] = __expf((q[j] - q[0]) * beta);
      z += p[j];
    }
#pragma unroll
    for (int t = 0; t < kPer; ++t)
      v[t] = 0.f;
#pragma unroll 4
    for (int j = 0; j < kBridgeTop; ++j) {
      const _Float16* e =
          core + (size_t)ids[(r - 1) * kBridgeTop + j] * kWidth + tid;
#pragma unroll
      for (int t = 0; t < kPer; ++t)
        v[t] += p[j] / z * (float)e[256 * t];
    }
  }
  norm_row(v, w, eps, red);
  put_row(out, v, r);
}

// Block per (head, row): lane per two head dimensions, 32 apart.
__global__ void __launch_bounds__(32)
    k_bridge_spine(const float* q, const float* k, const float* v, KqOut out) {
  constexpr int HD = kSpine / kSpineHeads;
  const int h = blockIdx.x, r = blockIdx.y, l = threadIdx.x;
  const int at = h * HD + l;
  const float slope = -0.25f * exp2f((float)h / (kSpineHeads - 1));
  const float q0 = q[r * kSpine + at], q1 = q[r * kSpine + at + 32];
  float sc[kRows], mx = -INFINITY;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    sc[j] = wsum(q0 * k[j * kSpine + at] + q1 * k[j * kSpine + at + 32]) *
                0.125f +  // 1 / sqrt(HD)
            slope * (r - j);
    if (j > r)
      sc[j] = -INFINITY;
    mx = fmaxf(mx, sc[j]);
  }
  float z = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    const float p = j > r ? 0.f : __expf(sc[j] - mx);
    z += p;
    o0 += p * v[j * kSpine + at];
    o1 += p * v[j * kSpine + at + 32];
  }
  act_q32(out, o0 / z, r, 2 * h, kSpine / 32);
  act_q32(out, o1 / z, r, 2 * h + 1, kSpine / 32);
}

__global__ void __launch_bounds__(256)
    k_bridge_write(const float* delta, float scale, float* x) {
  __shared__ float red[8];
  const size_t row = (size_t)blockIdx.x * kWidth;
  float v[kPer], ss = 0.f;
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    v[t] = x[row + threadIdx.x + 256 * t];
    ss += v[t] * v[t];
  }
  const float rms = sqrtf(fmaxf(bsum256(ss, red) / kWidth, 1e-30f));
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const size_t c = row + threadIdx.x + 256 * t;
    x[c] = v[t] + rms * scale * delta[c];
  }
}

__global__ void __launch_bounds__(256)
    k_tail_embed(const Control* ctl, const uint8_t* embd, const int* token,
                 const float* w, float eps, KqOut out) {
  __shared__ float red[8];
  if (ctl->stop)
    return;
  const uint8_t* row = embd + (size_t)*token * (kWidth / 32) * 34;
  float v[kPer];
#pragma unroll
  for (int t = 0; t < kPer; ++t) {
    const int c = threadIdx.x + 256 * t;
    const uint8_t* b = row + (c / 32) * 34;
    v[t] = __half2float(*(const __half*)b) * (float)(int8_t)b[2 + c % 32];
  }
  norm_row(v, w, eps, red);
  put_row(out, v, 0);
}

__global__ void __launch_bounds__(256)
    k_tail_gate(const Control* ctl, const float* a, const float* b, KqOut out) {
  if (ctl->stop)
    return;
  const int c = blockIdx.x * 256 + threadIdx.x;
  act_q32(out, silu(a[c] + b[c]) * (a[kTailFf + c] + b[kTailFf + c]), 0, c / 32,
          kTailFf / 32);
}

// A Q8_0 head row against the hidden row x held by a wave (kWidth / 32
// values per lane).
__device__ __forceinline__ float head_dot(const uint8_t* head, int id,
                                          const float* x) {
  const uint8_t* w = head + (size_t)id * (kWidth / 32) * 34;
  const int l = threadIdx.x % 32;
  float acc = 0.f;
#pragma unroll 4
  for (int b = 0; b < kWidth / 32; ++b)
    acc += __half2float(*(const __half*)(w + b * 34)) *
           (float)(int8_t)w[b * 34 + 2 + l] * x[b];
  return wsum(acc);
}

__global__ void __launch_bounds__(256)
    k_table_scores(const uint8_t* head, const float* h, const int* table,
                   const Control* ctl, float* out) {
  const int c = blockIdx.x * 8 + threadIdx.x / 32, r = blockIdx.y;
  const int l = threadIdx.x % 32;
  float s = -INFINITY;
  if (c < ctl->table_count) {
    float x[kWidth / 32];
#pragma unroll
    for (int b = 0; b < kWidth / 32; ++b)
      x[b] = h[(size_t)r * kWidth + b * 32 + l];
    s = head_dot(head, table[c], x);
  }
  if (l == 0)
    out[(size_t)r * d2::kTableRows + c] = s;
}

// Each of the kExtra lanes keeps the best of its own 32 columns.
__global__ void __launch_bounds__(32)
    k_table_top(const float* scores, const int* table, const Control* ctl,
                int* ids) {
  const int r = blockIdx.x, l = threadIdx.x;
  float best = -INFINITY;
  int id = -1;
  for (int c = l; c < ctl->table_count; c += kExtra) {
    const float s = scores[(size_t)r * d2::kTableRows + c];
    if (s > best) {
      best = s;
      id = table[c];
    }
  }
  ids[r * kExtra + l] = id;
}

__device__ __forceinline__ int candidate(const PickArgs& a, int c) {
  return c < d2::kShortlist ? a.shortlist[c]
         : a.extra          ? a.extra[c - d2::kShortlist]
                            : -1;
}
// Wave per candidate.
__global__ void __launch_bounds__(128) k_pick_scores(PickArgs a) {
  const int c = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
  if (a.c->stop)
    return;
  const int id = candidate(a, c);
  float s = -INFINITY;
  if (id >= 0) {
    float x[kWidth / 32];
#pragma unroll
    for (int b = 0; b < kWidth / 32; ++b)
      x[b] = a.h[b * 32 + l] + a.delta[b * 32 + l];
    s = head_dot((const uint8_t*)a.head, id, x);
  }
  if (l == 0)
    a.scores[c] = s;
}

__global__ void __launch_bounds__(32) k_pick(PickArgs a) {
  constexpr int K = d2::kTopK, C = d2::kShortlist + kExtra, P = C / 32;
  constexpr unsigned kUnits = 1u << 24;
  const Control& q = *a.c;
  const int l = threadIdx.x;
  if (q.stop)
    return;
  // the K best, largest first (then the lower id); lane c keeps the c-th
  float cv[P];
  int ci[P];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    ci[p] = candidate(a, l + 32 * p);
    cv[p] = a.scores[l + 32 * p];
  }
  float lv = INFINITY, sc = -INFINITY;
  int li = -1, id = -1;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int p = 0; p < P; ++p)
      if (ci[p] >= 0 && (cv[p] < lv || (cv[p] == lv && ci[p] > li)) &&
          (cv[p] > bv || (cv[p] == bv && ci[p] < bi))) {
        bv = cv[p];
        bi = ci[p];
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (l == k) {
      sc = bv;
      id = bi;
    }
    lv = bv;
    li = bi;
  }
  const bool sampled = q.temperature > 0.f;
  if (sampled && l < K &&
      (q.repeat != 1.f || q.frequency != 0.f || q.presence != 0.f)) {
    int lo = 0, hi = q.penalty_count;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (a.penalties[mid].token < (unsigned)id)
        lo = mid + 1;
      else
        hi = mid;
    }
    unsigned generated = 0, repeated = 0;
    if (lo < q.penalty_count && a.penalties[lo].token == (unsigned)id) {
      generated = a.penalties[lo].generated;
      repeated = a.penalties[lo].repeated;
    }
    for (int t = 1; t <= a.j; ++t)
      if (a.tokens[t] == id) {
        ++generated;
        ++repeated;
      }
    if (repeated != 0)
      sc = sc > 0.f ? sc / q.repeat : sc * q.repeat;
    sc -= q.frequency * (float)generated;
    if (generated != 0)
      sc -= q.presence;
  }
  float mx = sc;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    mx = fmaxf(mx, __shfl_xor(mx, o, 32));
  const float t = sampled ? q.temperature : 1.f;
  const float p = l < K ? __expf((sc - mx) / t) : 0.f;
  const float zs = wsum(p);
  const int first = __ffsll((long long)__ballot(sc == mx && l < K)) - 1;
  unsigned m;
  int pick = first;
  if (!sampled) {
    m = (unsigned)fminf(p / zs * (float)kUnits, (float)kUnits);
  } else {
    // mass of the candidates ordered before this one
    float before = 0.f;
#pragma unroll
    for (int c = 0; c < K; ++c) {
      const float o = __shfl(p, c, 32);
      if (o > p || (o == p && c < l))
        before += o;
    }
    const bool kept =
        l < K && (l == first || (before < q.top_p * zs && p >= q.min_p));
    const float pk = kept ? p : 0.f;
    m = min((unsigned)floorf(pk / wsum(pk) * (float)kUnits), kUnits);
    unsigned total = m;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      total += __shfl_xor(total, o, 32);
    // the rounding remainder goes to the best: the masses sum to 2^24
    if (l == first)
      m = m + kUnits - total;
    const unsigned draw = min((unsigned)(q.u[a.j] * (float)kUnits), kUnits - 1);
    unsigned run = 0;
    bool done = false;
#pragma unroll
    for (int c = 0; c < K; ++c) {
      run += __shfl(m, c, 32);
      if (!done && draw < run) {
        pick = c;
        done = true;
      }
    }
  }
  if (l < K) {
    a.ids[a.j * K + l] = id;
    a.mass[a.j * K + l] = m;
  }
  if (l == pick) {
    a.tokens[a.j + 1] = id;
    a.conf[a.j] = (float)m / (float)kUnits;
  }
  if (l == first) {
    // by the best candidate, not the drawn one: a width may depend on it
    const float survive = a.c->survive * ((float)m / (float)kUnits);
    a.c->survive = survive;
    a.c->picked = a.j + 1;
    a.c->stop = survive < kMinSurvival;
  }
}

}  // namespace

void StoreTaps(hipStream_t s, const _Float16* feats, int pos0, int n,
               _Float16* history) {
  if (n < 1 || n > kHistory)
    throw std::runtime_error("dspine2: bad tap rows");
  k_store_taps<<<dim3(kTaps * kWidth / 1024, n), 256, 0, s>>>(feats, pos0,
                                                              history);
  Chk("store taps");
}
void LoadTaps(hipStream_t s, const _Float16* history, const Control* c,
              const float* aux_norm, float eps, const KqOut& aux,
              _Float16* taps, _Float16* boundary) {
  k_load_taps<<<kAux + 1 + kReaders * kBoundary, 256, 0, s>>>(
      history, c, aux_norm, eps, aux, taps, boundary);
  Chk("load taps");
}
void EntryInputs(hipStream_t s, const float* embd, const _Float16* head_in,
                 const float* aux_up, const float* mtp_e, const float* mtp_h,
                 const float* slot_e, const float* slot_h, float eps,
                 _Float16* mtp, _Float16* slot, float* rms) {
  k_entry<false><<<1, 256, 0, s>>>(embd, head_in, aux_up, mtp_e, slot_e, eps,
                                   mtp, slot, rms);
  k_entry<true><<<1, 256, 0, s>>>(embd, head_in, aux_up, mtp_h, slot_h, eps,
                                  mtp + kWidth, slot + kWidth, rms);
  Chk("entry");
}
void ContextRows(hipStream_t s, const float* base, const float* mix,
                 const _Float16* taps, const float* w, float eps,
                 const KqOut& ctx) {
  k_context<<<kLayers, 256, 0, s>>>(base, mix, taps, w, eps, ctx);
  Chk("context");
}
void BlockRows(hipStream_t s, const float* embd, const float* delta,
               const float* latent, const _Float16* slot_up,
               const float* slot_embed, const float* rms, const float* ctx,
               float* x) {
  k_block_rows<<<dim3(kWidth / 256, kRows), 256, 0, s>>>(
      embd, delta, latent, slot_up, slot_embed, rms, ctx, x);
  Chk("block rows");
}
void Norm(hipStream_t s, const float* x, const float* w, float eps, float* h,
          _Float16* h16, const KqOut& q, int n) {
  k_norm<<<n, 256, 0, s>>>(x, w, eps, h, h16, q);
  Chk("norm");
}
void Residual(hipStream_t s, const float* y, const float* coef,
              const float* base, const float* add, float* x, const float* w,
              float eps, float* h, _Float16* h16, const KqOut& q) {
  k_residual<<<kRows, 256, 0, s>>>(y, coef, base, add, x, w, eps, h, h16, q);
  Chk("residual");
}
void Sum(hipStream_t s, const float* a, const float* b, const float* c,
         float* out, const KqOut& q, int n) {
  k_sum<<<n * kPer, 256, 0, s>>>(a, b, c, out, q);
  Chk("sum");
}
void Silu(hipStream_t s, const float* x, const float* u, int rows, int n,
          int ld, const KqOut& out) {
  if (ld % 256 != 0)
    throw std::runtime_error("dspine2: silu width");
  k_silu<<<dim3(ld / 256, rows), 256, 0, s>>>(x, u, n, ld, out);
  Chk("silu");
}
void HeadNormRope(hipStream_t s, float* q, float* k, const float* q_norm,
                  const float* q_scale, const float* k_norm, const Control* c,
                  float theta, float eps) {
  k_head_norm_rope<<<dim3(kRows, kHeads + kKvHeads), 64, 0, s>>>(
      q, k, q_norm, q_scale, k_norm, c, theta, eps);
  Chk("head norm");
}
void Attention(hipStream_t s, const AttnArgs& a) {
  if (a.splits < 1 || a.splits > kSplits)
    throw std::runtime_error("dspine2: attention splits");
  k_attention<<<dim3(kHeads / 2, a.splits), 256, 0, s>>>(a);
  k_attention_combine<<<dim3(kHeads, kRows), 256, 0, s>>>(a);
  Chk("attention");
}
void GdnRead(hipStream_t s, const GdnArgs& a) {
  k_gdn_read<<<kValueHeads, 128, 0, s>>>(a);
  Chk("recurrent read");
}
void BridgeEmbed(hipStream_t s, const float* vals, const int* ids, float beta,
                 const _Float16* core, const float* embd, const float* w,
                 float eps, const KqOut& out) {
  k_bridge_embed<<<kRows, 256, 0, s>>>(vals, ids, beta, core, embd, w, eps,
                                       out);
  Chk("bridge embed");
}
void BridgeSpine(hipStream_t s, const float* q, const float* k, const float* v,
                 const KqOut& out) {
  k_bridge_spine<<<dim3(kSpineHeads, kRows), 32, 0, s>>>(q, k, v, out);
  Chk("bridge spine");
}
void BridgeWrite(hipStream_t s, const float* delta, float scale, float* x) {
  k_bridge_write<<<kRows, 256, 0, s>>>(delta, scale, x);
  Chk("bridge write");
}
void TailEmbed(hipStream_t s, const Control* c, const void* token_embd,
               const int* token, const float* w, float eps, const KqOut& out) {
  k_tail_embed<<<1, 256, 0, s>>>(c, static_cast<const uint8_t*>(token_embd),
                                 token, w, eps, out);
  Chk("tail embed");
}
void TailGate(hipStream_t s, const Control* c, const float* a, const float* b,
              const KqOut& out) {
  k_tail_gate<<<kTailFf / 256, 256, 0, s>>>(c, a, b, out);
  Chk("tail gate");
}
void TableScores(hipStream_t s, const void* head, const float* h,
                 const int* table, const Control* c, int rows, float* out) {
  k_table_scores<<<dim3(d2::kTableRows / 8, rows), 256, 0, s>>>(
      static_cast<const uint8_t*>(head), h, table, c, out);
  Chk("table scores");
}
void TableTop(hipStream_t s, const float* scores, const int* table,
              const Control* c, int rows, int* ids) {
  k_table_top<<<rows, 32, 0, s>>>(scores, table, c, ids);
  Chk("table top");
}
void Pick(hipStream_t s, const PickArgs& a) {
  constexpr int kWaves = 4;
  k_pick_scores<<<(d2::kShortlist + kExtra) / kWaves, 128, 0, s>>>(a);
  k_pick<<<1, 32, 0, s>>>(a);
  Chk("pick");
}

}  // namespace gufo::models::qwen4exp::ds2
