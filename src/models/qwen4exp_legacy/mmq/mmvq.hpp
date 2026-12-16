#pragma once
#include "common.hpp"

constexpr int MMVQ_MAX_BATCH_SIZE = 8;
constexpr int MMVQ_MAX_ROUTED_BATCH = 64;

// One expert's independent inputs, in groups of eight. The anchor also
// identifies an inactive slot that must be zeroed.
struct MoeBatchGroup {
  int expert;
  int anchor;
  int token[MMVQ_MAX_BATCH_SIZE];
  uint32_t slots[MMVQ_MAX_BATCH_SIZE];
};

// Tuned routed-vector batch limits for gfx1151.
constexpr __host__ __device__ int mmvq_moe_max_batch(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 4 : 8;
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                            const block_q8_1* input, float* output,
                            int k, int rows, int tokens, int input_stride,
                            hipStream_t stream);
void mul_mat_vec_q8_tiled_dispatch(const void* weights, const block_q8_1* input,
                                   float* output, int k, int rows, int tokens,
                                   int input_stride, hipStream_t stream);
// Shared-expert gate/up pair from Q4_1 weights (defined in mmvq.hip.cpp).
void mul_mat_vec_q4_1_gated_dispatch(const void* weights, const void* gate,
                                     const block_q8_1* input, float* output,
                                     int k, int rows, int tokens,
                                     int input_stride, hipStream_t stream);
void mul_mat_vec_dense_dispatch(const void* weights, ggml_type type,
                                const block_q8_1* input, float* output, int k,
                                int rows, int tokens, int input_stride,
                                hipStream_t stream);
void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots = nullptr);
// Scratch ints mul_mat_vec_moe_gated needs for 2..MMVQ_MAX_BATCH_SIZE tokens:
// a group per slot and two anchor lists.
constexpr int mmvq_moe_group_ints(int tokens, int experts_used) {
  return tokens * experts_used * (tokens + 1) + 2 * (tokens * experts_used + 1);
}
void mul_mat_vec_iq3s_gated_f16(const void* gate, const void* up,
                                const float* x, const int32_t* ids,
                                half* x_half, int32_t* groups, float* output,
                                int k, int rows, int tokens, int experts_used,
                                hipStream_t stream);
void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream);

void mul_mat_vec_moe_batch_wave64(const void* gate, const void* up,
                                 const block_q8_1* input, const int32_t* groups,
                                 float* output, int k, int rows,
                                 int experts_used, int input_stride,
                                 hipStream_t stream);

// Two-bit sketch of a Q6_K draft head: build (k a multiple of 256, at most
// 3072), then sketch logits for every row and the exact dense logit for each
// row within `margin` of the largest. Rows below prefix_rows read `weights`,
// the rest `tail_weights`. counters: two zeroed words, zero again after.
void sketch_q6k_build_dispatch(const void* weights, void* codes, void* scales,
                               float* row_scales, int k, int rows,
                               hipStream_t stream);
void mul_mat_vec_q6k_sketch_dispatch(const void* codes, const void* scales,
                                     const float* row_scales,
                                     const void* weights,
                                     const void* tail_weights,
                                     const block_q8_1* input, float* output,
                                     uint32_t* counters, int k, int rows,
                                     int prefix_rows, float margin,
                                     hipStream_t stream);
