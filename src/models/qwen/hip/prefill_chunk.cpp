#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <optional>
#include <cstdlib>
#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <span>
#include <stdexcept>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/hip_common/gemm_route.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/families/qwen/kernels/ops/iu4.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/moe_ffn.hpp"

namespace gufo::hip {
namespace {
constexpr std::array<LoraSlot, 3> kAttentionInputs{kLoraAttnQ, kLoraAttnK,
                                                   kLoraAttnV};
constexpr std::array<LoraSlot, 4> kRecurrentInputs{kLoraSsmQkv, kLoraSsmGate,
                                                   kLoraSsmAlpha, kLoraSsmBeta};

bool UseQwen27bFp16Prefill(const models::QwenModelWeights& weights,
                           std::size_t batch) {
  const auto& config = weights.config;
  // Large Qwen27B low-bit prefill is qualified independently from the Q8
  // target and from the small-batch decode/verification kernels.
  if (batch < 1024 || config.hidden_size != 5120 ||
      config.intermediate_size != 17408 || config.num_layers != 64 ||
      config.AttentionSize() != 6144 || config.ssm_inner_size != 6144)
    return false;
  const auto supported = [](const models::QwenTensorRef& tensor) {
    return tensor.type == core::GgmlType::kQ8_0 ||
           detail::IsNativeWmmaQuant(tensor.type);
  };
  bool low_bit_ffn = false;
  for (const auto& layer : weights.layers) {
    if (!supported(layer.ffn_gate) || !supported(layer.ffn_up) ||
        !supported(layer.ffn_down))
      return false;
    low_bit_ffn |= detail::IsNativeWmmaQuant(layer.ffn_gate.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_up.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_down.type);
    if (layer.is_full_attention) {
      if (!supported(layer.attn_q) || !supported(layer.attn_k) ||
          !supported(layer.attn_v) || !supported(layer.attn_output))
        return false;
    } else if (!supported(layer.attn_qkv) || !supported(layer.attn_gate) ||
               !supported(layer.ssm_alpha) || !supported(layer.ssm_beta) ||
               !supported(layer.ssm_out))
      return false;
  }
  return low_bit_ffn;
}
}  // namespace

double QwenGpuExecutor::PrefillPassCost(std::size_t rows) const {
  // Measured on gfx1151 at depth 2048 (gufo-org/gufo#1178): every pass reads
  // all weights once, about 120 ms, and each row then costs about 2.25 ms,
  // or 1.80 ms on the FP16 route of a large low-bit pass.
  return 120.0 + static_cast<double>(rows) *
                     (UseQwen27bFp16Prefill(weights_, rows) ? 1.80 : 2.25);
}

tokenization::TokenId QwenGpuExecutor::ForwardPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  std::optional<DeviceLoraPlan::Submission> submission;
  if (lora_)
    submission.emplace(*lora_, arena_.stream);
  auto task = PrefillChunkTask(prompt_tokens, start_pos, compute_logits, 0);
  while (!task.Done())
    task.Resume();
  return task.Result();
}

detail::PrefillTask QwenGpuExecutor::PrefillChunkTask(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits, int bank) {
  if (lora_)
    return PrefillChunkTaskImpl<true>(prompt_tokens, start_pos, compute_logits,
                                      bank);
  return PrefillChunkTaskImpl<false>(prompt_tokens, start_pos, compute_logits,
                                     bank);
}

tokenization::TokenId QwenGpuExecutor::ForwardPromptChunkPair(
    std::span<const tokenization::TokenId> first_tokens,
    std::span<const tokenization::TokenId> second_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  const QwenPrefillBank* const spare = arena_.SecondBank();
  if (spare == nullptr || lora_) {
    (void)ForwardPromptChunk(first_tokens, start_pos, false);
    return ForwardPromptChunk(
        second_tokens,
        start_pos + static_cast<std::uint32_t>(first_tokens.size()),
        compute_logits);
  }
  const QwenPrefillBank primary = arena_.CurrentBank();
  struct Restore {
    QwenGpuArena& arena;
    const QwenPrefillBank& bank;
    ~Restore() { arena.UseBank(bank); }
  } restore{arena_, primary};
  QwenNpuFfn* const pair_npu = model_->NpuFfn();
  struct PairedFlag {
    QwenNpuFfn* npu;
    explicit PairedFlag(QwenNpuFfn* n) : npu(n) {
      if (npu != nullptr)
        npu->SetPaired(true);
    }
    ~PairedFlag() {
      if (npu != nullptr)
        npu->SetPaired(false);
    }
  } paired_flag{pair_npu};
  arena_.UseBank(*spare);
  auto first = PrefillChunkTask(first_tokens, start_pos, false, 1);
  arena_.UseBank(primary);
  auto second = PrefillChunkTask(
      second_tokens,
      start_pos + static_cast<std::uint32_t>(first_tokens.size()),
      compute_logits, 0);
  while (!first.Done() || !second.Done()) {
    if (!first.Done()) {
      arena_.UseBank(*spare);
      first.Resume();
    }
    if (!second.Done()) {
      arena_.UseBank(primary);
      second.Resume();
    }
  }
  return second.Result();
}
template<bool Adapted>
detail::PrefillTask QwenGpuExecutor::PrefillChunkTaskImpl(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits, int bank) {
  CheckReset();
  const auto& config = weights_.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t batch_size = prompt_tokens.size();
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const float eps = 1e-6F;

  if (batch_size == 0) {
    co_return 0;
  }
  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  arena_.EnsureKvRows(start_pos + static_cast<std::uint32_t>(batch_size));
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(batch_size));
  auto scratch = arena_.GetScratchView(batch_size);
  const auto attention_workspace =
      arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
  const std::size_t target_layer_count = arena_.GetTargetLayerCapture().size();
  const std::size_t prompt_capture_offset = h_prompt_hidden_.Size();
  if (capture_prompt_hidden_ && target_layer_count > 0) {
    h_prompt_hidden_.Resize(prompt_capture_offset +
                            batch_size * target_layer_count * hidden_size);
  }

  // 1. Copy prompt token IDs to GPU
  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),
                                         prompt_tokens.end());
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));

  // 2. Batched Embedding lookup: d_hidden [B, hidden_size]
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);

  vision_input_.Inject(scratch.decode.hidden.data(), start_pos, batch_size,
                       hidden_size, 1, arena_.stream);

  Iu4Weights* const iu4_weights = model_->Iu4();
  const bool iu4 =
      iu4_weights != nullptr && batch_size >= 256 && !config.IsMoe() &&
      config.hidden_size == 5120 && config.intermediate_size == 17408 &&
      config.num_layers == 64 && iu4_weights->layers() == config.num_layers &&
      config.AttentionSize() == 6144 && config.ssm_inner_size == 6144 &&
      !Adapted;
  const std::size_t iu4_padded = (batch_size + 127) / 128 * 128;
  if (iu4) {
    const std::size_t tile_need = iu4_padded * 17408 / 2;
    const std::size_t scale_need = (17408 / 128) * iu4_padded * sizeof(float);
    if (iu4_tile_bytes_[bank] < tile_need) {
      if (iu4_tiles_[bank] != nullptr)
        HIP_CHECK(hipFree(iu4_tiles_[bank]));
      iu4_tiles_[bank] = nullptr;
      HIP_CHECK(hipMalloc(&iu4_tiles_[bank], tile_need));
      iu4_tile_bytes_[bank] = tile_need;
    }
    if (iu4_scale_bytes_[bank] < scale_need) {
      if (iu4_scales_[bank] != nullptr)
        HIP_CHECK(hipFree(iu4_scales_[bank]));
      iu4_scales_[bank] = nullptr;
      HIP_CHECK(hipMalloc(&iu4_scales_[bank], scale_need));
      iu4_scale_bytes_[bank] = scale_need;
    }
  }
  if (iu4 && model_->NpuFfn() != nullptr) {
    const std::size_t need = iu4_padded * 17408 * 2;
    if (iu4_npu_half_bytes_[bank] < need) {
      if (iu4_npu_half_[bank] != nullptr)
        HIP_CHECK(hipFree(iu4_npu_half_[bank]));
      iu4_npu_half_[bank] = nullptr;
      HIP_CHECK(hipMalloc(&iu4_npu_half_[bank], need));
      iu4_npu_half_bytes_[bank] = need;
    }
  }
  const auto iu4_gemm = [&](const Iu4Projection& p, float* output,
                            bool accumulate, std::size_t row_begin = 0) {
    LaunchIu4Gemm(p.tiles, p.scales, iu4_tiles_[bank], iu4_scales_[bank],
                  output, accumulate, p.padded_rows, row_begin, batch_size,
                  iu4_padded, p.cols, arena_.stream, p.rows, p.rows);
  };
  const auto iu4_quantize = [&](const float* x, const float* awq, std::size_t k,
                                bool remap_gdn_heads) {
    LaunchIu4Quantize(x, awq, iu4_weights->signs(), remap_gdn_heads, batch_size,
                      iu4_padded, k, iu4_tiles_[bank], iu4_scales_[bank],
                      arena_.stream);
  };
  const bool half_prefill = iu4 || UseQwen27bFp16Prefill(weights_, batch_size);
  QwenNpuFfn* const npu_ffn = [&]() -> QwenNpuFfn* {
    if (!half_prefill || Adapted)
      return nullptr;
    QwenNpuFfn* const candidate = model_->NpuFfn();
    return iu4 && candidate != nullptr && !candidate->Paired() ? nullptr
                                                               : candidate;
  }();
  const auto set_rows = [&] {
    if (npu_ffn != nullptr &&
        npu_ffn->Accepts(static_cast<std::uint32_t>(batch_size))) {
      npu_ffn->SetRows(static_cast<std::uint32_t>(batch_size));
    }
  };
  set_rows();
  const bool lockstep_yield = npu_ffn != nullptr && npu_ffn->Paired();
  const auto gemm_weight = [&](const models::QwenTensorRef& w,
                               const void* bf16_input, const float* fp32_input,
                               float* output, std::size_t m, std::size_t k,
                               const void* q8_act = nullptr) {
    if (half_prefill) {
      LaunchBatchedQuantGEMMFp16(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
      return;
    }
    const auto resolution = models::qwen::ResolveQwenGemmRoute(
        {.type = w.type,
         .batch_size = batch_size,
         .m = m,
         .k = k,
         .mode = models::qwen::QwenGemmMode::kHipPrefill});
    if (!resolution.accepted()) {
      std::abort();
    }
    switch (resolution.route) {
      case models::qwen::QwenGemmRoute::kHipPrefillBf16Fp32:
        // Preserve FP32 activation precision and a fixed reduction order.
        LaunchExactBf16GEMMFp32SmallBatch(w.data, fp32_input, output,
                                          batch_size, m, k, arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillF32Blas:
        LaunchHipblasGEMM(arena_.hipblas_handle, w.data, false, fp32_input,
                          output, batch_size, m, k, arena_.d_scratch_bf16,
                          arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillQuantDirect: {
        if (w.type == core::GgmlType::kQ8_0 ||
            detail::IsNativeWmmaQuant(w.type)) {
          // Route Q8_0 and every K-quant/IQ format the UD-Q4_K_XL shard uses
          // through the native W-quant x A8 WMMA matrix-core kernel with zero
          // scratch dequantization. Without the second half of this condition
          // the K-quants fell into the branch below, which dequantizes the
          // whole weight matrix to a BF16 scratch buffer and then runs a BF16
          // hipBLASLt GEMM -- paying the dequant AND giving up the 2x matrix
          // -core throughput of the int8 path.
          if (q8_act != nullptr) {
            LaunchBatchedQuantGEMMPreQuantized(w.type, w.data, q8_act, output,
                                               batch_size, m, k, arena_.stream);
          } else {
            LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output,
                                   batch_size, m, k, arena_.stream);
          }
        } else if (batch_size > 1) {
          LaunchDequantizeToBf16(w.type, w.data, arena_.d_weights_bf16, m * k,
                                 arena_.stream);
          if (arena_.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024 &&
              arena_.hipblaslt_gemm->RunBf16(arena_.d_weights_bf16, bf16_input,
                                             output, batch_size, m, k,
                                             arena_.stream)) {
            // hipBLASLt executed successfully
          } else {
            LaunchHipblasGEMMBF16(arena_.hipblas_handle, arena_.d_weights_bf16,
                                  bf16_input, output, batch_size, m, k,
                                  arena_.stream);
          }
        } else {
          LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
        }
        return;
      }
      default:
        std::abort();
    }
  };

  const auto half_output = [&](std::uint32_t site,
                               const models::QwenTensorRef& weight,
                               const void* input, float* projection,
                               float* hidden, std::size_t rows,
                               std::size_t inputs) {
    if constexpr (Adapted) {
      if (!lora_->sites[site].empty() || lora_->Steers(site)) {
        // Preserve the logical FP32 projection before it joins the residual.
        LaunchBatchedQuantGEMMFp16(weight.type, weight.data, input, projection,
                                   rows, hidden_size, inputs, arena_.stream);
        lora_->AddFp16(site, input, projection, rows, LowRankRegime::Matrix,
                       arena_.stream);
        if (!SteerResidual(lora_.get(), site, hidden, projection, rows,
                           hidden_size, arena_.stream))
          LaunchBatchedResidualAdd(hidden, projection, hidden, rows,
                                   hidden_size, arena_.stream);
        return;
      }
    }
    LaunchBatchedQuantGEMMResidualFp16(weight.type, weight.data, input, hidden,
                                       rows, hidden_size, inputs,
                                       arena_.stream);
  };

  // 3. Layer stack. One recurrent pass per chunk.
  const auto recurrent_state = arena_.BeginRecurrentWrite();
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    PrefillLayerCheckpoint(l);
    const auto& layer = weights_.layers[l];
    // Cache updates retain every row. The final layer's query/FFN outputs
    // only feed the last token unless this layer is explicitly captured.
    // Keep its original 256-token GEMM tile, including the original tail mask
    // and FP16 rounding boundaries.
    const bool final_output_tile =
        half_prefill && !iu4 && l + 1 == config.num_layers &&
        (!capture_prompt_hidden_ ||
         (target_layer_count != 0 &&
          !arena_.GetTargetLayerCaptureIndex(l).has_value()));
    const std::size_t output_first_row =
        final_output_tile ? ((batch_size - 1) / 256) * 256 : 0;
    const std::size_t output_rows = batch_size - output_first_row;
    float* const output_hidden =
        arena_.d_hidden + output_first_row * hidden_size;
    const auto route_resolution = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kPrefill, layer.is_full_attention);
    const auto& route_plan = route_resolution.plan;
    detail::EmitQwenRouteResolution(
        "prefill", l, layer.is_full_attention ? "attention" : "ssm",
        route_plan.Fingerprint(),
        static_cast<std::uint32_t>(route_resolution.rejected));

    // opt-q4kxl: "reads the tiled Q8_1 activation" is the property every gate
    // below actually cares about, and it is no longer synonymous with Q8_0.
    // The K-quant/IQ formats in the UD-Q4_K_XL shard take the same
    // pre-quantized WMMA route, so they must drive the same fusion decisions --
    // a gate left at `== kQ8_0` would leave the activation buffer unwritten
    // under a route that reads it.
    const auto reads_q8_act = [&](const models::QwenTensorRef& w) {
      return !half_prefill && (w.type == core::GgmlType::kQ8_0 ||
                               detail::IsNativeWmmaQuant(w.type));
    };
    const auto is_q8 = reads_q8_act;
    bool adapted_inputs = false;
    if constexpr (Adapted)
      adapted_inputs = std::ranges::any_of(
          layer.is_full_attention ? std::span<const LoraSlot>(kAttentionInputs)
                                  : std::span<const LoraSlot>(kRecurrentInputs),
          [&](LoraSlot slot) {
            return !lora_->sites[LoraSite(l, slot)].empty();
          });
    // An input update reads the normed rows the projection read, as FP32 or,
    // on the FP16 route, as halves.
    const auto add_input = [&](LoraSlot slot, float* projection,
                               std::size_t rows) {
      if (!Adapted)
        return;
      if (half_prefill)
        lora_->AddFp16(LoraSite(l, slot), arena_.d_scratch_bf16, projection,
                       rows, LowRankRegime::Matrix, arena_.stream);
      else
        lora_->Add(LoraSite(l, slot), arena_.d_normed, projection, rows,
                   LowRankRegime::Matrix, arena_.stream);
    };
    // opt-c173-norm-quant: when every projection reading a norm is Q8_0 the
    // FP32 normed row and the BF16 staging copy are both dead, so the norm can
    // write the tiled Q8_1 activation directly and skip two round trips.
    const bool norm_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        (layer.is_full_attention
             ? (is_q8(layer.attn_q) && is_q8(layer.attn_k) &&
                is_q8(layer.attn_v))
             : (is_q8(layer.attn_qkv) && is_q8(layer.attn_gate) &&
                is_q8(layer.ssm_alpha) && is_q8(layer.ssm_beta)));
    const bool ffn_feeds_q8_only =
        !config.IsMoe() && IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        is_q8(layer.ffn_gate) && is_q8(layer.ffn_up);

    // Pre-layer RMSNorm (generates BF16 into d_scratch_bf16 directly)
    if (iu4) {
      LaunchIu4NormQuantize(
          arena_.d_hidden, static_cast<const float*>(layer.attn_norm.data),
          iu4_weights
              ->Find(l, layer.is_full_attention ? Iu4Role::kAttnQ
                                                : Iu4Role::kSsmQkv)
              .awq,
          iu4_weights->signs(), eps, batch_size, iu4_padded, hidden_size,
          iu4_tiles_[bank], iu4_scales_[bank], arena_.stream, nullptr);
    } else if (half_prefill) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.attn_norm.data),
                               nullptr, arena_.d_scratch_bf16, batch_size,
                               hidden_size, eps, arena_.stream);
    } else if (norm_feeds_q8_only && adapted_inputs) {
      // An input update reads the FP32 rows. Quantizing them directly gives
      // the projections the fused norm's codes.
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, nullptr, batch_size, hidden_size,
                           eps, arena_.stream);
      LaunchQuantizeActivationQ8_1FromFp32(arena_.d_normed,
                                           arena_.d_scratch_q8_act, batch_size,
                                           hidden_size, arena_.stream);
    } else if (norm_feeds_q8_only) {
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, /*residual=*/nullptr,
          static_cast<const float*>(layer.attn_norm.data), /*sum_out=*/nullptr,
          arena_.d_scratch_q8_act, batch_size, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                           hidden_size, eps, arena_.stream);
    }

    if (layer.is_full_attention) {
      // The quantized activation is read only by Q8_0 projections; when q/k/v
      // are all BF16 (as in the Q8_K_XL artifact) nothing consumes it, and when
      // they are all Q8_0 the fused norm already wrote it.
      if (!norm_feeds_q8_only &&
          (reads_q8_act(layer.attn_q) || reads_q8_act(layer.attn_k) ||
           reads_q8_act(layer.attn_v))) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      if (iu4) {
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kAttnQ), arena_.d_ssm_qkv, false);
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kAttnK), arena_.d_k, false);
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kAttnV), arena_.d_v, false);
      } else {
      gemm_weight(layer.attn_q, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, q_projection_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_k, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_k, kv_size, hidden_size, arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_v, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_v, kv_size, hidden_size, arena_.d_scratch_q8_act);
      }
      add_input(kLoraAttnQ, arena_.d_ssm_qkv, batch_size);
      add_input(kLoraAttnK, arena_.d_k, batch_size);
      add_input(kLoraAttnV, arena_.d_v, batch_size);

      LaunchBatchedUnpackQG(arena_.d_ssm_qkv, arena_.d_q, arena_.d_ssm_gate,
                            batch_size, config.num_attention_heads,
                            config.head_dim, arena_.stream);

      const std::size_t total_k = arena_.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;

      // QK-Norm + RoPE + KV-cache write fused into one kernel
      // (opt-c010-qk-rope-kv). The unfused chain stays wired behind the policy
      // toggle as the independent reference.
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (fused_qknorm_rope_kv) {
        LaunchBatchedFusedQKNormRoPEKvWrite(
            arena_.d_q, arena_.d_k, arena_.d_v,
            static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data), arena_.d_q,
            arena_.d_k, arena_.d_kv_cache,
            OffsetIfPresent(arena_.d_kv_cache, total_k),
            arena_.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                total_k),
            attn_layer_idx, start_pos, batch_size, arena_.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, config.rotary_dim, config.rope_theta, eps,
            arena_.stream, vision_input_.rope());
      } else {
        if (!layer.attn_q_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
              arena_.d_q, batch_size, config.num_attention_heads,
              config.head_dim, eps, arena_.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
              arena_.d_k, batch_size, config.num_key_value_heads,
              config.head_dim, eps, arena_.stream);
        }

        LaunchBatchedRoPE(
            arena_.d_q, arena_.d_k, batch_size, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, config.rotary_dim,
            start_pos, config.rope_theta, arena_.stream, vision_input_.rope());
      }

      const std::size_t visible_context =
          static_cast<std::size_t>(start_pos) + batch_size;
      // One masked WMMA pass covers the visible prefix and causal diagonal.
      // Unsupported shapes use the tiled or scalar fallback below.
      // opt-c180-kv-resync: the fused QK-norm/RoPE kernel above already wrote
      // this chunk's K and V into the selected canonical cache plane. Earlier
      // chunks and all three decode paths maintain that same plane. The
      // attention launcher's own pack pass would therefore rewrite identical
      // bytes, and an FP16 prefix sync would reconvert a prefix that already
      // matches -- work that grows linearly with depth. The unfused fallback
      // below only applies RoPE in place and never touches the cache, so it
      // still needs the pack.
      const bool kv_already_written = fused_qknorm_rope_kv;
      const bool wmma_attention = LaunchQwenWmmaAttention(
          arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
          arena_.d_kv_cache, OffsetIfPresent(arena_.d_kv_cache, total_k),
          arena_.d_attention_kv_f16,
          OffsetIfPresent(
              static_cast<std::uint16_t*>(arena_.d_attention_kv_f16), total_k),
          arena_.d_ssm_out, attn_layer_idx, start_pos, batch_size,
          arena_.GetMaxContext(), config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, arena_.stream,
          /*lse_out=*/nullptr, /*key_begin=*/0,
          /*skip_kv_write=*/kv_already_written, attention_workspace.gate,
          attention_workspace.up, output_first_row);
      if (wmma_attention) {
        detail::EmitAttentionDispatch("prefill_wmma", "");
      }

      if (!wmma_attention) {
        bool tiled_attention = false;
        detail::DispatchPrefillAttention(
            visible_context,
            [&] {
              tiled_attention = LaunchBatchedAttentionTile(
                  arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
                  arena_.d_kv_cache,
                  OffsetIfPresent(arena_.d_kv_cache, total_k),
                  arena_.d_attention_kv_f16,
                  OffsetIfPresent(
                      static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                      total_k),
                  arena_.d_ssm_out, attn_layer_idx, start_pos, batch_size,
                  arena_.GetMaxContext(), config.num_attention_heads,
                  config.num_key_value_heads, config.head_dim, arena_.stream);
              return tiled_attention;
            },
            [&] {
              LaunchBatchedAttention(
                  arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
                  arena_.d_kv_cache,
                  OffsetIfPresent(arena_.d_kv_cache, total_k),
                  arena_.d_attention_kv_f16,
                  OffsetIfPresent(
                      static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                      total_k),
                  arena_.d_ssm_out, attn_layer_idx, start_pos, batch_size,
                  arena_.GetMaxContext(), config.num_attention_heads,
                  config.num_key_value_heads, config.head_dim, arena_.stream,
                  fused_qknorm_rope_kv);
            });
        if (tiled_attention) {
          detail::EmitAttentionDispatch("prefill_tiled", "");
        } else if (!detail::BatchedAttentionScoresFitLds(visible_context)) {
          detail::EmitAttentionDispatch(
              arena_.d_kv_cache != nullptr ? "prefill_online_fp32"
                                           : "prefill_online_fp16",
              "prefill_baseline: score_rows_exceed_lds");
        } else {
          detail::EmitAttentionDispatch(
              "prefill_baseline",
              detail::ShouldAttemptOptimizedAttention(visible_context)
                  ? "prefill_tiled: rejected"
                  : "prefill_tiled: below_threshold");
        }
      }

      // opt-c172-fp32-quant: the Q8_0 route reads only the quantized
      // activation, so the BF16 staging buffer is dead. Quantizing straight
      // from FP32 drops one launch and one round trip (about 75 MB per layer
      // at batch 2048) and keeps the activation's full precision going into the
      // Q8_1 codes instead of rounding to BF16 first.
      if (iu4) {
        iu4_quantize(arena_.d_ssm_out,
                     iu4_weights->Find(l, Iu4Role::kAttnO).awq, attention_size,
                     false);
      } else if (half_prefill) {
        LaunchFloatToFp16(arena_.d_ssm_out + output_first_row * attention_size,
                          arena_.d_scratch_bf16, output_rows * attention_size,
                          arena_.stream);
      } else if (reads_q8_act(layer.attn_output)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            attention_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * attention_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     attention_size, arena_.stream);
      }
      if (iu4) {
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kAttnO), arena_.d_hidden, true);
      } else if (half_prefill) {
        half_output(LoraSite(l, kLoraMixerOut), layer.attn_output,
                    arena_.d_scratch_bf16, arena_.d_attn_out, output_hidden,
                    output_rows, attention_size);
      } else {
        gemm_weight(layer.attn_output, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, attention_size,
                    arena_.d_scratch_q8_act);
        if constexpr (Adapted) {
          lora_->Add(LoraSite(l, kLoraMixerOut), arena_.d_ssm_out,
                     arena_.d_attn_out, batch_size, LowRankRegime::Matrix,
                     arena_.stream);
          SteerRows(*lora_, LoraSite(l, kLoraMixerOut), arena_.d_attn_out,
                    batch_size, hidden_size, arena_.stream);
        }
      }
    } else {
      if (!half_prefill && !norm_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      if (iu4) {
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kSsmQkv), arena_.d_ssm_qkv,
                 false);
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kSsmZ), arena_.d_ssm_gate,
                 false);
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kSsmA), arena_.d_alpha_buf,
                 false);
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kSsmB), arena_.d_beta_buf,
                 false);
      } else {
      gemm_weight(layer.attn_qkv, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, ssm_qkv_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_gate, ssm_inner_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_alpha, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_alpha_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_beta, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_beta_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      }
      // Before the replay capture, so a replayed state is the adapted one.
      add_input(kLoraSsmQkv, arena_.d_ssm_qkv, batch_size);
      add_input(kLoraSsmGate, arena_.d_ssm_gate, batch_size);
      add_input(kLoraSsmAlpha, arena_.d_alpha_buf, batch_size);
      add_input(kLoraSsmBeta, arena_.d_beta_buf, batch_size);
      if (arena_.IsSsmReplayCaptureActive()) {
        LaunchCaptureBatchedSsmReplay(
            arena_.d_ssm_qkv, arena_.d_alpha_buf, arena_.d_beta_buf,
            arena_.GetSsmReplayCapture(), config.SsmLayerIndex(l), start_pos,
            batch_size, ssm_qkv_size, time_step_rank, arena_.stream);
      }

      // The row-split recurrence parallelizes independent state rows. Its
      // epilogue emits the activation consumed by ssm_out directly.
      // A side-path update reads the FP32 activation, so a patched layer
      // keeps the FP32 epilogue and quantizes from it.
      const bool ssm_epilogue_q8 =
          reads_q8_act(layer.ssm_out) &&
          (!Adapted || lora_->sites[LoraSite(l, kLoraMixerOut)].empty()) &&
          IsFusedSSMEpilogueQuantizeQ8_1Supported(config.SsmValueSize(),
                                                  ssm_inner_size);
      const bool ssm_row_split = detail::ShouldUseSsmRowSplitRecurrence(
          IsDeltaNetRowSplitSupported(config.ssm_state_size,
                                      config.SsmValueSize()),
          arena_.d_ssm_kq_scales != nullptr &&
              arena_.d_ssm_alpha_beta != nullptr);
      const bool iu4_fused_post_norm = iu4 && ssm_row_split;
      if (ssm_row_split) {
        LaunchBatchedSSMConvRecurrenceRowSplit(
            arena_.d_ssm_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
            recurrent_state, arena_.d_conv_out, arena_.d_alpha_buf,
            arena_.d_beta_buf, static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data), arena_.d_ssm_gate,
            arena_.d_ssm_out,
            ssm_epilogue_q8 ? arena_.d_scratch_q8_act : nullptr,
            arena_.d_ssm_kq_scales, arena_.d_ssm_alpha_beta,
            config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), arena_.stream,
            arena_.GetRecurrentStateStorage(),
            (half_prefill && !iu4) ? arena_.d_scratch_bf16 : nullptr,
            iu4_fused_post_norm);
      } else {
        LaunchBatchedSSMConvRecurrence(
            arena_.d_ssm_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
            recurrent_state, arena_.d_conv_out, arena_.d_alpha_buf,
            arena_.d_beta_buf, static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data), arena_.d_ssm_gate,
            arena_.d_ssm_out, config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), arena_.stream,
            arena_.GetRecurrentStateStorage());
      }

      if (iu4) {
        // quantized below
      } else if (half_prefill) {
        if (!ssm_row_split) {
          LaunchFloatToFp16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                            batch_size * ssm_inner_size, arena_.stream);
        }
      } else if (ssm_row_split && ssm_epilogue_q8) {
        // The recurrence epilogue already wrote the quantized activation.
      } else if (reads_q8_act(layer.ssm_out)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            ssm_inner_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * ssm_inner_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     ssm_inner_size, arena_.stream);
      }
      if (iu4) {
        if (iu4_fused_post_norm) {
          LaunchIu4PostNormGateQuantize(
              arena_.d_ssm_out, static_cast<const float*>(layer.ssm_norm.data),
              arena_.d_ssm_gate, iu4_weights->Find(l, Iu4Role::kSsmOut).awq,
              iu4_weights->signs(), batch_size, iu4_padded, ssm_inner_size,
              iu4_tiles_[bank], iu4_scales_[bank], arena_.stream);
        } else {
          iu4_quantize(arena_.d_ssm_out,
                       iu4_weights->Find(l, Iu4Role::kSsmOut).awq,
                       ssm_inner_size, true);
        }
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kSsmOut), arena_.d_hidden, true);
      } else if (half_prefill) {
        half_output(LoraSite(l, kLoraMixerOut), layer.ssm_out,
                    arena_.d_scratch_bf16, arena_.d_attn_out, arena_.d_hidden,
                    batch_size, ssm_inner_size);
      } else {
        gemm_weight(layer.ssm_out, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, ssm_inner_size,
                    arena_.d_scratch_q8_act);
        if constexpr (Adapted) {
          lora_->Add(LoraSite(l, kLoraMixerOut), arena_.d_ssm_out,
                     arena_.d_attn_out, batch_size, LowRankRegime::Matrix,
                     arena_.stream);
          SteerRows(*lora_, LoraSite(l, kLoraMixerOut), arena_.d_attn_out,
                    batch_size, hidden_size, arena_.stream);
        }
      }
    }

    const bool adapted_ffn_inputs = Adapted && HasFfnInputs(*lora_, l);
    if (iu4) {
      LaunchIu4NormQuantize(
          arena_.d_hidden, static_cast<const float*>(layer.ffn_norm.data),
          iu4_weights->Find(l, Iu4Role::kFfnGate).awq, iu4_weights->signs(),
          eps, batch_size, iu4_padded, hidden_size, iu4_tiles_[bank],
          iu4_scales_[bank], arena_.stream,
          (npu_ffn != nullptr && npu_ffn->Accepts(batch_size) &&
           npu_ffn->Columns(l) != 0)
              ? arena_.d_scratch_bf16
              : nullptr);
    } else if (half_prefill) {
      LaunchBatchedRMSNormFp16(output_hidden, nullptr,
                               static_cast<const float*>(layer.ffn_norm.data),
                               nullptr, arena_.d_scratch_bf16, output_rows,
                               hidden_size, eps, arena_.stream);
    } else if (ffn_feeds_q8_only && !adapted_ffn_inputs) {
      // The post-attention residual add folds into the norm: one pass reads the
      // hidden state and the attention output, writes the updated hidden state
      // for the next residual link, and emits the Q8_1 activation.
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, arena_.d_attn_out,
          static_cast<const float*>(layer.ffn_norm.data), arena_.d_hidden,
          arena_.d_scratch_q8_act, batch_size, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);

      LaunchBatchedRMSNorm(
          arena_.d_hidden, static_cast<const float*>(layer.ffn_norm.data),
          arena_.d_normed, ffn_feeds_q8_only ? nullptr : arena_.d_scratch_bf16,
          batch_size, hidden_size, eps, arena_.stream);
      // Match the fused norm's codes even when LoRA needs the FP32 rows.
      if (ffn_feeds_q8_only)
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_normed, arena_.d_scratch_q8_act, batch_size, hidden_size,
            arena_.stream);
    }

    if (config.IsMoe()) {
      if (!MoePrefillFfn(layer, l, batch_size)) {
        for (std::uint32_t t = 0; t < batch_size; ++t) {
          MoeFfnForwardSingleToken(
              layer, config, arena_.d_normed + t * hidden_size,
              arena_.d_ffn_out + t * hidden_size, arena_.stream);
        }
      }
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);
    } else {
    // Which buffer holds the Q8_1 form of the SwiGLU output ffn_down consumes.
    // The fused epilogue below moves it out of the shared activation scratch.
    const void* ffn_down_q8_act = arena_.d_scratch_q8_act;
    const void* ffn_down_input = arena_.d_scratch_bf16;

    {
      if (!half_prefill && !ffn_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      // opt-c192-swiglu-epilogue: when ffn_down also reads the Q8_1 activation,
      // the whole gate -> up -> SwiGLU -> quantize chain collapses into the two
      // projections, because the up projection can apply SwiGLU against the
      // already-written gate and emit the quantized activation from its own
      // accumulator. The FP32 up intermediate is then dead, so its allocation
      // is where the Q8_1 result goes -- reusing it keeps resident memory flat
      // and avoids writing the [batch, k] activation the same kernel is
      // reading.
      // A side-path update on ffn_down reads the FP32 SwiGLU output, which
      // the fused epilogue never writes.
      const bool ffn_down_side_path =
          Adapted && !lora_->sites[LoraSite(l, kLoraFfnDown)].empty();
      const bool fused_dual_swiglu =
          !adapted_ffn_inputs && !ffn_down_side_path &&
          reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
          layer.ffn_gate.type == layer.ffn_up.type &&
          reads_q8_act(layer.ffn_down) &&
          IsFusedSwiGluGemmEpilogueSupported(
              layer.ffn_gate.type, batch_size, intermediate_size,
              batch_size * intermediate_size * sizeof(float));
      if (iu4) {
        std::uint32_t npu_columns = 0;
        if (npu_ffn != nullptr && npu_ffn->Accepts(batch_size) &&
            npu_ffn->Columns(l) != 0 &&
            npu_ffn->Begin(l, bank, arena_.d_scratch_bf16, arena_.stream)) {
          npu_columns = npu_ffn->Columns(l);
          co_yield 0;
          set_rows();
        }
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kFfnGate), arena_.d_ffn_gate,
                 false, npu_columns);
        iu4_gemm(iu4_weights->Find(l, Iu4Role::kFfnUp), arena_.d_ffn_up, false,
                 npu_columns);
        Iu4NpuSwigluSource streams;
        const bool have_streams =
            npu_columns != 0 &&
            npu_ffn->FfnStreams(l, bank, arena_.stream, &streams);
        if (npu_columns != 0 && !have_streams) {
          npu_ffn->Finish(l, bank, iu4_npu_half_[bank], intermediate_size,
                          arena_.stream);
        }
        LaunchIu4SwiGluQuantize(
            arena_.d_ffn_gate, arena_.d_ffn_up, iu4_npu_half_[bank],
            have_streams ? &streams : nullptr, npu_columns,
            iu4_weights->Find(l, Iu4Role::kFfnDown).awq, iu4_weights->signs(),
            batch_size, iu4_padded, intermediate_size, iu4_tiles_[bank],
            iu4_scales_[bank], arena_.stream);
        if (have_streams)
          npu_ffn->ReleaseFfnStreams(bank, arena_.stream);
      } else if (half_prefill && adapted_ffn_inputs) {
        LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                   arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                   output_rows, intermediate_size, hidden_size,
                                   arena_.stream);
        LaunchBatchedQuantGEMMFp16(layer.ffn_up.type, layer.ffn_up.data,
                                   arena_.d_scratch_bf16, arena_.d_ffn_up,
                                   output_rows, intermediate_size, hidden_size,
                                   arena_.stream);
      } else if (half_prefill) {
        std::uint32_t npu_columns = 0;
        if (npu_ffn != nullptr && npu_ffn->Accepts(batch_size) &&
            npu_ffn->Columns(l) != 0 &&
            TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
                layer.ffn_gate.type, layer.ffn_up.type, layer.ffn_gate.data,
                layer.ffn_up.data, arena_.d_scratch_bf16, arena_.d_ffn_up,
                batch_size, intermediate_size, hidden_size, arena_.stream, 0, 0,
                /*dry_run=*/true) &&
            npu_ffn->Begin(l, bank, arena_.d_scratch_bf16, arena_.stream)) {
          npu_columns = npu_ffn->Columns(l);
          if (lockstep_yield) {
            co_yield 0;
            set_rows();
          }
        }
        const bool paired = TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
            layer.ffn_gate.type, layer.ffn_up.type, layer.ffn_gate.data,
            layer.ffn_up.data, arena_.d_scratch_bf16, arena_.d_ffn_up,
            output_rows, intermediate_size, hidden_size, arena_.stream,
            npu_columns, npu_columns != 0 ? intermediate_size : 0);
        if (npu_columns != 0)
          npu_ffn->Finish(l, bank, arena_.d_ffn_up, intermediate_size,
                          arena_.stream);
        if (!paired) {
          LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                     arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                     output_rows, intermediate_size,
                                     hidden_size, arena_.stream);
          LaunchBatchedQuantGEMMSwiGLUFp16(
              layer.ffn_up.type, layer.ffn_up.data, arena_.d_scratch_bf16,
              arena_.d_ffn_gate, arena_.d_ffn_up, output_rows,
              intermediate_size, hidden_size, arena_.stream);
        }
        ffn_down_input = arena_.d_ffn_up;
      } else if (fused_dual_swiglu) {
        LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
            batch_size, intermediate_size, hidden_size, arena_.stream);
        ffn_down_q8_act = arena_.d_ffn_up;
      } else if (reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
                 layer.ffn_gate.type == layer.ffn_up.type) {
        LaunchBatchedDualQuantGEMMPreQuantized(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
            batch_size, intermediate_size, hidden_size, arena_.stream);
      } else {
        gemm_weight(layer.ffn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ffn_gate, intermediate_size, hidden_size,
                    arena_.d_scratch_q8_act);

        gemm_weight(layer.ffn_up, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ffn_up, intermediate_size, hidden_size,
                    arena_.d_scratch_q8_act);
      }

      if (adapted_ffn_inputs) {
        add_input(kLoraFfnGate, arena_.d_ffn_gate, output_rows);
        add_input(kLoraFfnUp, arena_.d_ffn_up, output_rows);
      }

      // opt-c164-swiglu-quant: when ffn_down reads Q8_0 the only consumer of
      // the activation is the quantized buffer, so SwiGLU can write it
      // directly. That drops the FP32 activation and BF16 scratch round trips
      // (about 500 MB per layer at batch 2048) and one kernel launch. Other
      // ffn_down formats still need the FP32/BF16 forms, so they keep the
      // unfused chain.
      if (iu4) {
        // quantized by the SwiGLU quantizer above
      } else if (half_prefill && adapted_ffn_inputs) {
        const auto count = output_rows * intermediate_size;
        LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                      arena_.d_ffn_act, nullptr, count,
                                      arena_.stream);
        LaunchFloatToFp16(arena_.d_ffn_act, arena_.d_scratch_bf16, count,
                          arena_.stream);
      } else if (half_prefill || fused_dual_swiglu) {
        // The up projection's epilogue already wrote the activation.
      } else if (reads_q8_act(layer.ffn_down)) {
        // The side path reads the FP32 activation the quantizer stores.
        if (ffn_down_side_path)
          LaunchSwiGLUQuantizeQ8_1WithPrimal(
              arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
              arena_.d_ffn_act, batch_size, intermediate_size, arena_.stream);
        else
          LaunchBatchedFusedSwiGLUQuantizeQ8_1(
              arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
              batch_size, intermediate_size, arena_.stream);
      } else {
        LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                      arena_.d_ffn_act, arena_.d_scratch_bf16,
                                      batch_size * intermediate_size,
                                      arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     intermediate_size, arena_.stream);
      }
    }

    if (iu4) {
      iu4_gemm(iu4_weights->Find(l, Iu4Role::kFfnDown), arena_.d_hidden, true);
    } else if (half_prefill && npu_ffn != nullptr &&
               npu_ffn->Accepts(batch_size) && npu_ffn->DownColumns(l) != 0 &&
               npu_ffn->BeginDown(l, bank, ffn_down_input, arena_.stream)) {
      const std::uint32_t npu_down = npu_ffn->DownColumns(l);
      if (lockstep_yield) {
        co_yield 0;
        set_rows();
      }
      LaunchBatchedQuantGEMMResidualFp16Rows(
          layer.ffn_down.type, layer.ffn_down.data, ffn_down_input,
          arena_.d_hidden, batch_size, hidden_size, intermediate_size, npu_down,
          arena_.stream);
      npu_ffn->FinishDown(l, bank, arena_.d_hidden, hidden_size, arena_.stream);
    } else if (half_prefill) {
      half_output(LoraSite(l, kLoraFfnDown), layer.ffn_down, ffn_down_input,
                  arena_.d_ffn_out, output_hidden, output_rows,
                  intermediate_size);
    } else {
      gemm_weight(layer.ffn_down, ffn_down_input, arena_.d_ffn_act,
                  arena_.d_ffn_out, hidden_size, intermediate_size,
                  ffn_down_q8_act);
      if constexpr (Adapted) {
        lora_->Add(LoraSite(l, kLoraFfnDown), arena_.d_ffn_act,
                   arena_.d_ffn_out, batch_size, LowRankRegime::Matrix,
                   arena_.stream);
      }
      if (!SteerResidual(Adapted ? lora_.get() : nullptr,
                         LoraSite(l, kLoraFfnDown), arena_.d_hidden,
                         arena_.d_ffn_out, batch_size, hidden_size,
                         arena_.stream))
        LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                                 arena_.d_hidden, batch_size, hidden_size,
                                 arena_.stream);
    }
    }

    if (capture_prompt_hidden_) {
      if (const auto tap_index = arena_.GetTargetLayerCaptureIndex(l);
          tap_index.has_value()) {
        float* destination = h_prompt_hidden_.Data() + prompt_capture_offset +
                             (*tap_index * hidden_size);
        HIP_CHECK(hipMemcpy2DAsync(
            destination, target_layer_count * hidden_size * sizeof(float),
            scratch.decode.hidden.data(), hidden_size * sizeof(float),
            hidden_size * sizeof(float), batch_size, hipMemcpyDeviceToHost,
            arena_.stream));
        // Bound the work queued past a tap, as the blocking pageable copy
        // did, so cancelling a prefill stays prompt.
        if (cancellation_check_) {
          HIP_CHECK(hipStreamSynchronize(arena_.stream));
        }
      }
    }
  }

  if (capture_prompt_hidden_) {
    if (target_layer_count == 0) {
      const std::size_t old_size = h_prompt_hidden_.Size();
      const std::size_t chunk_elements = batch_size * hidden_size;
      h_prompt_hidden_.Resize(old_size + chunk_elements);
      HIP_CHECK(hipMemcpyAsync(h_prompt_hidden_.Data() + old_size,
                               scratch.decode.hidden.data(),
                               chunk_elements * sizeof(float),
                               hipMemcpyDeviceToHost, arena_.stream));
    }
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
  }
  last_hidden_offset_ = (batch_size - 1) * hidden_size;

  if (!compute_logits) {
    write.Commit(start_pos + static_cast<std::uint32_t>(batch_size), false);
    co_return 0;
  }

  // 4. Output Norm for final token
  const float* final_hidden =
      scratch.decode.hidden.data() + ((batch_size - 1) * hidden_size);
  LaunchRMSNorm(final_hidden,
                static_cast<const float*>(weights_.output_norm.data),
                scratch.decode.normed.data(), hidden_size, eps, arena_.stream);

  // 5. LM Head Logits GEMV on final token
  LaunchGEMV(weights_.output.data, weights_.output.type,
             scratch.decode.normed.data(), scratch.decode.logits.data(),
             vocab_size, hidden_size, arena_.stream);

  // 6. GPU Argmax. The sampled-token view enters its documented alias epoch
  // only after all SSM layer uses of alpha have completed.
  auto* d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUArgmax(scratch.decode.logits.data(), d_out_token, vocab_size,
                  arena_.stream);
  if constexpr (Adapted)
    CheckLoraLogits(scratch.decode.logits.data(), d_out_token, 1, vocab_size,
                    arena_.stream);

  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));

  const auto result = CheckedSampleToken(next_token_id, config.vocab_size);
  write.Commit(start_pos + static_cast<std::uint32_t>(batch_size), true);
  co_return result;
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  return ForwardDecodeEquivalentVerificationChunk(candidate_tokens, start_pos,
                                                  capture_logits);
}

void QwenGpuExecutor::CommitVerificationChunk(
    std::span<const tokenization::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (committed_tokens.empty()) {
    return;
  }
  CheckReset();
  if (start_pos > arena_.GetMaxContext() ||
      committed_tokens.size() > arena_.GetMaxContext() - start_pos)
    throw std::length_error("committed Qwen chunk exceeds context");
  arena_.EnsureKvRows(start_pos +
                      static_cast<std::uint32_t>(committed_tokens.size()));
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(committed_tokens.size()));
  std::size_t replayed = 0;
  if (replaying_ssm_state_) {
    while (replayed < committed_tokens.size() &&
           arena_.CanReplaySsmPosition(start_pos +
                                       static_cast<std::uint32_t>(replayed)))
      ++replayed;
    if (replayed != 0)
      ReplaySsmState(start_pos, static_cast<std::uint32_t>(replayed));
  }
  replaying_ssm_state_ = false;
  if (replayed == committed_tokens.size()) {
    write.Commit(
        start_pos + static_cast<std::uint32_t>(committed_tokens.size()), false);
    return;
  }
  arena_.DisableSsmReplayCapture();

  const bool capture_hidden = capture_prompt_hidden_;
  capture_prompt_hidden_ = false;
  try {
    // Unrecorded rows must use the original decode arithmetic. Prefill
    // projections can round differently and leave a different recurrent state.
    for (std::size_t row = replayed; row < committed_tokens.size(); ++row)
      (void)ForwardToken(committed_tokens[row],
                         start_pos + static_cast<std::uint32_t>(row), false);
  } catch (...) {
    capture_prompt_hidden_ = capture_hidden;
    throw;
  }
  capture_prompt_hidden_ = capture_hidden;
  write.Commit(start_pos + static_cast<std::uint32_t>(committed_tokens.size()),
               false);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
