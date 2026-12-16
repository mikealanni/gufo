// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
extern "C" {
int qfn_mmq_init(int device);

void qfn_mmq_set_routed_max_expert_rows(int rows);

void qfn_mmq_set_routed_tile_cols(int cols);

int qfn_mmq_routed_tile_cols_for_counts(const unsigned int *counts,
                                        int n_experts);

int qfn_mmq_q8_0_dense(
    const void  * W_q8_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    hipStream_t  stream);

// Dense MMQ projection for any instantiated GGML weight type: out[n][M] =
// sum_k W[m][k] x[n][k].  weight_type is a ggml_type value.
int qfn_mmq_dense_q(int weight_type, const void* W, const float* X_f32,
                    float* out_f32, int M, int N, int K, hipStream_t stream);

// Routed MMQ projection: out[t][j] = sum_k W[ids[t]][j][k] x[t][k], with
// out laid out [n_tokens][n_expert_used][M].
int qfn_mmq_moe_q(int weight_type, const void* W, const float* X_f32,
                  const int32_t* ids, float* out, int M, int K, int n_tokens,
                  int n_experts, int n_expert_used, hipStream_t stream);

// qfn_mmq_q8_0_dense split into quantize + GEMM, in mul_mat_q's own MMQ tile
// layout (distinct from qfn_mmq_quantize_q8_1's vec layout below). Lets a
// caller issuing several dense projections against the same X_f32 (e.g. a
// shared row-normed activation feeding Q/K/V or a gate/up pair) quantize
// once and reuse the buffer across calls.
size_t qfn_mmq_q8_1_mmq_bytes(int N, int K);

int qfn_mmq_quantize_q8_1_mmq(const float* X_f32, void* X_q8_1_mmq, int N,
                              int K, hipStream_t stream);

int qfn_mmq_q8_0_dense_gemm_preq(const void* W_q8_0, const void* X_q8_1_mmq,
                                 float* out_f32, int M, int N, int K,
                                 hipStream_t stream);

int qfn_mmq_q4_K_moe_pair_unique(const void* W_a, const void* W_b,
                                 const float* X_f32, const int32_t* ids,
                                 float* out_a, float* out_b, int M, int K,
                                 int n_tokens, int n_experts, int n_expert_used,
                                 hipStream_t stream);

// Routed vector projection for GGML Q4_K/Q5_K/Q5_1/Q8_0. Optional paired
// weights use the same shape, routing and quantized input; both outputs are
// [n_tokens][n_expert_used][M]. W_b and out_b must be supplied together.
// Builds the two-bit sketch of `M` Q6_K draft head rows (K <= 3072) into
// caller buffers: M * K / 32 * 8 bytes of codes, M * K / 32 scale bytes and M
// row scales.
int qfn_mmq_q6_K_sketch_build(const void* W, void* codes, void* scales,
                              float* row_scales, int M, int K,
                              hipStream_t stream);
// One caller-quantized row through the sketch: sketch logits for all M rows,
// then the exact Q6_K logit for rows within `margin` of the largest. Rows
// below `prefix_rows` read W, the rest `W_tail`.
int qfn_mmq_q6_K_sketch_vec_preq(const void* codes, const void* scales,
                                 const float* row_scales, const void* W,
                                 const void* W_tail, const void* X_q8,
                                 float* out, uint32_t* counters, int M, int K,
                                 int prefix_rows, float margin,
                                 hipStream_t stream);

int qfn_mmq_moe_vec(int weight_type, const void* W, const float* X_f32,
                    const int32_t* ids, float* out, int M, int K, int n_tokens,
                    int n_experts, int n_expert_used, hipStream_t stream,
                    const void* W_b = nullptr, float* out_b = nullptr);

// Dense Q4_K/Q5_K/Q5_1/Q6_K projection of 1-8 tokens in one launch; each
// weight row is read once for all tokens. out is [n_tokens][M].
int qfn_mmq_dense_vec(int weight_type, const void* W, const float* X_f32,
                      float* out, int M, int K, int n_tokens,
                      hipStream_t stream);

// Q4_K/Q5_K/Q8_0 gate/up for 1–8 tokens, with the SwiGLU result in out.
// Q4_K also accepts up to 64 independent rows, grouped by expert.
int qfn_mmq_moe_gated_vec(int weight_type, const void* gate, const void* up,
                          const float* x, const int32_t* ids, float* out, int m,
                          int k, int tokens, int experts, int experts_used,
                          hipStream_t stream);

// qfn_mmq_moe_gated_vec over x already in qfn_mmq_quantize_q8_1's layout.
int qfn_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                               const void* up, const void* x_q8,
                               const int32_t* ids, float* out, int m, int k,
                               int tokens, int experts, int experts_used,
                               hipStream_t stream);

size_t qfn_mmq_q8_1_bytes(int N, int K);

int qfn_mmq_quantize_q8_1(const float* X_f32, void* X_q8, int N, int K,
                          hipStream_t stream);

// Exact decode arithmetic for 1–8 rows, or up to 32 ungated rows.
// Wide projections (M >= 8192, K = 2560) accept up to 48 ungated rows.
// The 320×10240 HC projection also accepts larger multiples of eight.
// Only N output rows are written.
int qfn_mmq_q8_0_dense_vec_preq(const void* W_q8_0, const void* W_gate,
                                const void* X_q8, float* out_f32, int M, int N,
                                int K, hipStream_t stream);

/// The one-to-eight-token Q8_0 GEMV over Loom's 4-row-grouped layout; same
/// arithmetic and reduction order as qfn_mmq_q8_0_dense_vec_preq.
int qfn_mmq_q8_0_dense_vec_preq_tiled(const void* W_tiled, const void* X_q8,
                                      float* out_f32, int M, int N, int K,
                                      hipStream_t stream);

// Shared-expert gate/up pair from Q4_1 weights: out = silu(gate) * up.
int qfn_mmq_q4_1_gated_vec_preq(const void* W_up, const void* W_gate,
                                const void* X_q8, float* out_f32, int M, int N,
                                int K, hipStream_t stream);

// Q4_1 projection of 1-8 tokens from rows already quantized to Q8_1 (the
// 320x10240 HC down projection has its own kernel). out is [n_tokens][M].
int qfn_mmq_q4_1_dense_vec_preq(const void* W, const void* X_q8, float* out_f32,
                                int M, int N, int K, hipStream_t stream);

int qfn_mmq_build_ids_maps(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, hipStream_t stream);

int qfn_mmq_q8_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q4_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q5_1_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q5_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_q6_K_moe_raw(const void* W, const float* X_f32, const int32_t* ids,
                         float* out, int M, int K, int n_tokens, int n_experts,
                         int n_expert_used, hipStream_t stream);

int qfn_mmq_iq3_s_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_iq4_xs_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qfn_mmq_iq4_nl_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

}
