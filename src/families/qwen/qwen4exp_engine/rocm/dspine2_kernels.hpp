// Kernels of the DSpine2 drafter of Qwen4-35B-A3B (see ../dspine2.hpp): what
// its block needs beyond the DFlash2 kernels (dflash2_kernels.hpp).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"

namespace gufo::models::qwen4exp::ds2 {

inline constexpr int kWidth = 2048, kRows = 8, kDraft = 7, kAux = 5,
                     kReaders = 2, kTaps = kAux + kReaders + 1, kLayers = 5,
                     kHistory = 4, kBoundary = 3, kHeads = 16, kKvHeads = 2,
                     kHeadDim = 256, kQ = kHeads * kHeadDim,
                     kKv = kKvHeads * kHeadDim, kRotary = 64, kSplits = 32,
                     kWindow = 2048, kCoef = 512, kSlotRank = 512,
                     kKeyHeads = 16, kValueHeads = 32, kGdnHead = 128,
                     kKeys = kKeyHeads * kGdnHead,
                     kValues = kValueHeads * kGdnHead, kSpine = 512,
                     kSpineHeads = 8, kBridgeTop = 16, kTailFf = 4096,
                     kMaxChain = 16;

using d2::KqOut;

/// A proposal's values the kernels read from device memory, so that one
/// captured graph replays at any position.
struct Control {
  int pos, lo, first;  ///< the anchor, the first key and tap positions
  int chain_start, chain_rows;
  int table_count, penalty_count;
  float temperature, top_p, min_p;  ///< temperature 0: greedy
  float repeat, frequency, presence;
  float u[kDraft];
  /// Written by Pick: the chance the drafts so far survive, and whether the
  /// walk stopped (its kernels then return at once).
  float survive;
  int stop, picked;
};
/// The walk stops once its drafts survive with less than this chance: no
/// width policy verifies further.
inline constexpr float kMinSurvival = 0.06f;

/// history[(pos0 + r) % kHistory] = feats[r], rows of kTaps features.
void StoreTaps(hipStream_t s, const _Float16* feats, int pos0, int n,
               _Float16* history);

/// The taps of position pos - 1: aux [kAux][kWidth] = rms_norm(tap) * w, all
/// of them plain in taps [kAux + 1][kWidth] (the head input last); and each
/// reader's rows pos - 3..pos - 1, zero below `first`.
void LoadTaps(hipStream_t s, const _Float16* history, const Control* c,
              const float* aux_norm, float eps, const KqOut& aux,
              _Float16* taps, _Float16* boundary);
/// The two entry inputs [embedding, h_fused], each half normalized; rms[0] =
/// the anchor embedding's.
void EntryInputs(hipStream_t s, const float* embd, const _Float16* head_in,
                 const float* aux_up, const float* mtp_e, const float* mtp_h,
                 const float* slot_e, const float* slot_h, float eps,
                 _Float16* mtp, _Float16* slot, float* rms);
/// ctx[l] = rms_norm(base + sum_i mix[l][i] taps[i]) * w.
void ContextRows(hipStream_t s, const float* base, const float* mix,
                 const _Float16* taps, const float* w, float eps,
                 const KqOut& ctx);
/// The block's rows (row kDraft zero), with the first layer's context.
void BlockRows(hipStream_t s, const float* embd, const float* delta,
               const float* latent, const _Float16* slot_up,
               const float* slot_embed, const float* rms, const float* ctx,
               float* x);
/// h = rms_norm(x) * w (F32, F16 and/or q) for n rows of kWidth.
void Norm(hipStream_t s, const float* x, const float* w, float eps, float* h,
          _Float16* h16, const KqOut& q, int n);
/// x += DynConv(y, side 1) + add (kWidth, or null); with `w`, h =
/// rms_norm(x) * w as Norm.
void Residual(hipStream_t s, const float* y, const float* coef,
              const float* base, const float* add, float* x,
              const float* w = nullptr, float eps = 0.f, float* h = nullptr,
              _Float16* h16 = nullptr, const KqOut& q = {});
/// out = a + b + c (b, c may be null) over n rows of kWidth, F32 and/or q.
void Sum(hipStream_t s, const float* a, const float* b, const float* c,
         float* out, const KqOut& q, int n);
/// out [rows][ld] = silu(x [rows][n]), or with `u` silu(x) * u; the
/// columns past n zero.
void Silu(hipStream_t s, const float* x, const float* u, int rows, int n,
          int ld, const KqOut& out);

/// Per-head norm, rotation at pos + r and the queries' scale, in place.
void HeadNormRope(hipStream_t s, float* q, float* k, const float* q_norm,
                  const float* q_scale, const float* k_norm, const Control* c,
                  float theta, float eps);
/// Queries over the cached rows [lo, pos), the block rows 0..r and the sink.
struct AttnArgs {
  const float* q;
  const float* k;
  const float* v;
  const float* gate;
  const float* sink;
  const _Float16* kc;
  const _Float16* vc;
  const Control* c;
  int splits;
  float* ws;  // [kHeads][kSplits][kRows][kHeadDim + 2]
  KqOut out;
};
void Attention(hipStream_t s, const AttnArgs& a);

struct GdnArgs {
  const float* q;      ///< [kRows][kKeys]
  const float* kv;     ///< [kRows][kKeys + kValues], null: read only
  const float* ab;     ///< [kRows][2][kValueHeads]
  const float* z;      ///< [kRows][kValues]
  const float* q_old;  ///< [kBoundary][kKeys]
  const float* kv_old;
  const float* conv;  ///< [kKeys (+ kKeys + kValues)][4]
  const float* dt;
  const float* a;
  const float* norm;
  const float* state;
  const float* ring;
  const Control* c;
  float eps;
  KqOut out;  ///< [kRows][kValues]
};
void GdnRead(hipStream_t s, const GdnArgs& a);

/// The predicted embeddings of rows 1.. from the previous rows' top core
/// tokens, row 0 the anchor's: rms_norm(e) * w.
void BridgeEmbed(hipStream_t s, const float* vals, const int* ids, float beta,
                 const _Float16* core, const float* embd, const float* w,
                 float eps, const KqOut& out);
void BridgeSpine(hipStream_t s, const float* q, const float* k, const float* v,
                 const KqOut& out);
/// x += rms(x) * scale * delta.
void BridgeWrite(hipStream_t s, const float* delta, float scale, float* x);

/// out = rms_norm(token_embd[*token]) * w (Q8_0 rows).
void TailEmbed(hipStream_t s, const Control* c, const void* token_embd,
               const int* token, const float* w, float eps, const KqOut& out);
/// out[c] = silu(g) * u, [g, u] = a + b.
void TailGate(hipStream_t s, const Control* c, const float* a, const float* b,
              const KqOut& out);

/// One step of the walk over the block: proposal j's head input h + delta
/// scores its candidates (the shortlist, then the table's best) against the
/// Q8_0 head; the best kTopK, penalized and filtered as the request samples,
/// give the exact proposal (2^24-unit masses) and the token drawn from it.
struct PickArgs {
  const void* head;
  const float* h;
  const float* delta;
  const int* shortlist;  ///< [d2::kShortlist]
  const int* extra;      ///< [kExtra] or null; ids < 0 are empty
  Control* c;
  const d2::TokenPenalty* penalties;
  float* scores;  ///< [d2::kShortlist + kExtra]
  int j;
  int* tokens;  ///< [0] the anchor; writes [j + 1]
  float* conf;  ///< [j]
  int* ids;     ///< [j][d2::kTopK]
  unsigned* mass;
};
inline constexpr int kExtra = 32;
void Pick(hipStream_t s, const PickArgs& a);
/// The kExtra best of each row's table scores ([rows][d2::kTableRows]), as
/// token ids.
void TableTop(hipStream_t s, const float* scores, const int* table,
              const Control* c, int rows, int* ids);
/// out[r][c] = Q8_0 head row table[c] . h[r], c < the table's count.
void TableScores(hipStream_t s, const void* head, const float* h,
                 const int* table, const Control* c, int rows, float* out);

}  // namespace gufo::models::qwen4exp::ds2
