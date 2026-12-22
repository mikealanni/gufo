#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/npu_gemm.hpp"

namespace gufo::models::qwen4exp::rocm {

constexpr std::uint32_t kWidePrefillRows = 8;

/// Prefill passes wider than kWidePrefillRows take the fused projections and
/// the paired routed expert tiles: measured against the narrow routes they are
/// 4% slower at 128 rows, equal at 256 and 4% to 17% faster from 300 to 768.
/// Decode and verification batches keep their single-token arithmetic.
bool WidePrefill(std::uint32_t rows) {
  return prefill_phase && rows > kWidePrefillRows;
}

/// An NPU prefill that returns non-finite logits is discarded and the NPU
/// stays off for the rest of the process.
bool NpuLogitsCorrupt(NpuGemm* npu, const float* logits, std::size_t count) {
  if (npu == nullptr || !npu->Healthy()) {
    return false;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(logits[i])) {
      npu->MarkFailed();
      return true;
    }
  }
  return false;
}

bool Executor::AllocateScratch(std::size_t T, Scratch* out, const Scratch* base,
                               std::string* error_msg) {
  if (T == 0) {
    AssignError(error_msg, "scratch row capacity is zero");
    return false;
  }
  const Config& c = config();
  auto& a = allocations_;
  Scratch s{};
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  // Loom rewrites: one tiled Q8_0 matrix and the F16 expansion of one
  // dense K-quant/Q5_1 matrix, both rewritten per pass on stream_.
  if (model_->max_tiled_bytes() != 0) {
    s.untiled = Alloc<std::uint8_t>(a, model_->max_tiled_bytes(), error_msg);
    if (s.untiled == nullptr)
      return false;
  }
  if (const std::size_t n =
          std::min(model_->max_dequant_elems(), kDequantHalfMaxElems);
      n > 0) {
    s.w_half = Alloc<std::uint16_t>(a, n, error_msg);
    if (s.w_half == nullptr)
      return false;
    s.w_half_capacity = n;
  }
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                                static_cast<int>(model_->max_q8_cols())),
        error_msg);
    if (slot == nullptr)
      return false;
  }
  s.head_q8 = Alloc<std::uint8_t>(
      a,
      qwen4exp_mmq_q8_1_bytes(qwen4exp_mmq_q6_K_head_rows(),
                              static_cast<int>(model_->max_q8_cols())),
      error_msg);
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                                static_cast<int>(k)),
        error_msg);
  };
  // The fused mixer's rows (kFusedMixerRows).
  const auto mixer_q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kFusedMixerRows),
                                static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = mixer_q8_1(c.HcDim());
  s.lo_q8_1 = mixer_q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(c.hidden_size);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  std::size_t shexp_cols = 0;
  for (const auto& layer : model_->layers())
    shexp_cols =
        std::max(shexp_cols, static_cast<std::size_t>(layer.shexp_up.rows));
  s.shexp_q8_1 = shexp_cols != 0 ? q8_1(shexp_cols) : nullptr;
  if (s.head_q8 == nullptr || s.xn_q8_1 == nullptr || s.lo_q8_1 == nullptr ||
      s.mixed_q8_1 == nullptr || s.gdn_q8_1 == nullptr || s.ctx_q8_1 == nullptr)
    return false;
  if (!CarveRowScratch(s, T, [&](std::size_t bytes) -> void* {
        return Alloc<std::uint8_t>(a, bytes, error_msg);
      }))
    return false;
  s.scores = f32(select_score_floats_ + kSelectScoreExtraFloats);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (s.scores == nullptr || s.attn_partials == nullptr ||
      s.attn_lists == nullptr || s.attn_counts == nullptr)
    return false;
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim());
    if (s.ple_history_scratch == nullptr)
      return false;
    if (base != nullptr) {
      s.ple_emb = base->ple_emb;
    } else {
      void* pinned = nullptr;
      if (!Check(host_allocations_.Allocate(
                     &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                     hipHostMallocMapped | hipHostMallocCoherent),
                 "pinned n-gram buffer", error_msg))
        return false;
      host_emb_ = static_cast<float*>(pinned);
      if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                         pinned, 0),
                 "mapped n-gram buffer", error_msg))
        return false;
      host_rows_.resize(T * c.ple_heads);
    }
  }
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
  s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
  s.logits = f32(static_cast<std::size_t>(HeadRowCapacity()) * c.vocab_size);
  if (s.expert_counts == nullptr || s.routed_bounds == nullptr ||
      s.routed_cursors == nullptr || s.logits == nullptr)
    return false;
  if (model_->has_mtp() || dflash2()) {
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    s.mtp_token = Alloc<std::int32_t>(a, 2, error_msg);
    s.draft_head_ids = Alloc<std::int32_t>(a, kDraftHeadRows, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    if (s.mtp_argmax == nullptr || s.mtp_token == nullptr ||
        s.draft_head_ids == nullptr || s.mtp_ids == nullptr ||
        s.mtp_scratch_ids == nullptr)
      return false;
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
  }
  *out = s;
  return true;
}
constexpr std::uint32_t kLazyMarginRows = 64;

bool Executor::Expandable(const DeviceTensor& w) const {
  return (w.type == GgmlType::kQ4_K || w.type == GgmlType::kQ5_K ||
          w.type == GgmlType::kQ5_1) &&
         static_cast<std::size_t>(w.rows) * w.cols <= s_.w_half_capacity &&
         w.cols <= model_->max_half_cols();
}

bool Executor::Untile(const DeviceTensor& w, DeviceTensor* view,
                      std::string* error_msg) const {
#ifdef GUFO_NPU
  if (s_.untiled == nullptr ||
      !DetileQ8_0(w.data, s_.untiled, w.rows, w.cols, stream_)) {
    AssignError(error_msg, "Loom Q8_0 tile rewrite failed");
    return false;
  }
  *view = w;
  view->data = s_.untiled;
  view->tiled4 = false;
  return true;
#else
  (void)w;
  (void)view;
  AssignError(error_msg, "Loom Q8_0 tile rewrite needs the NPU build");
  return false;
#endif  // GUFO_NPU
}

const __half* Executor::ExpandHalf(const DeviceTensor& w) const {
#ifdef GUFO_NPU
  if (w.tiled4) {
    DeviceTensor view;
    return Untile(w, &view, nullptr) ? ExpandHalf(view) : nullptr;
  }
  auto* half = static_cast<__half*>(s_.w_half);
  return Expandable(w) &&
                 DequantizeHalf(w.data, w.type, half,
                                static_cast<std::size_t>(w.rows) * w.cols,
                                stream_)
             ? half
             : nullptr;
#else
  (void)w;
  return nullptr;
#endif  // GUFO_NPU
}

#ifdef GUFO_NPU
namespace {

/// GUFO_NPU_WARMUP_MS=N keeps the NPU out of the first N ms of each burst of
/// prefill work (a burst starts after 1.5 s without a linear-attention layer),
/// so the GPU's idle-to-full power and bandwidth step happens alone.
bool NpuWarm() {
  static const long warmup_ms = [] {
    const char* v = std::getenv("GUFO_NPU_WARMUP_MS");
    return v != nullptr ? std::atol(v) : 0L;
  }();
  if (warmup_ms <= 0) {
    return true;
  }
  static std::atomic<std::int64_t> last_call{0};
  static std::atomic<std::int64_t> burst_start{0};
  const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                       .count();
  if (now - last_call.exchange(now) > 1500) {
    burst_start.store(now);
  }
  return now - burst_start.load() >= warmup_ms;
}

const std::uint8_t* const* MakeNpuWholeStreamTable(
    NpuGemm* npu, const int* c_ids, std::uint32_t groups, std::uint32_t slices,
    std::uint32_t slice0, std::uint32_t slice_count, std::uint32_t stride,
    hipStream_t stream) {
  if (npu == nullptr || c_ids == nullptr || groups == 0 || slices == 0 ||
      stride == 0 || slice0 >= slices || slice_count == 0 ||
      slice0 + slice_count > slices) {
    return nullptr;
  }
  const std::size_t count = std::size_t{groups} * stride;
  constexpr std::size_t kMaxTableEntries = 4096;
  if (count > kMaxTableEntries) {
    return nullptr;
  }

  static thread_local void* dev = nullptr;
  if (dev == nullptr) {
    if (hipMalloc(&dev, kMaxTableEntries * sizeof(std::uint8_t*)) !=
        hipSuccess) {
      return nullptr;
    }
  }

  std::vector<std::uint8_t*> host(count, nullptr);
  for (std::uint32_t g = 0; g < groups; ++g) {
    for (std::uint32_t s = 0; s < slice_count; ++s) {
      const int id = c_ids[std::size_t{g} * slices + slice0 + s];
      host[std::size_t{g} * stride + s] =
          static_cast<std::uint8_t*>(npu->Staged(stream, id));
    }
  }

  if (hipMemcpyAsync(dev, host.data(), count * sizeof(std::uint8_t*),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    return nullptr;
  }
  return static_cast<const std::uint8_t* const*>(dev);
}
}  // namespace
#endif  // GUFO_NPU

bool Executor::WaitStream(const char* label, std::string* error_msg) const {
  constexpr double kStallSeconds = 120.0;
  if (gpu_stalled_.load(std::memory_order_relaxed)) {
    AssignError(error_msg,
                "GPU stalled earlier; restart gufo to reset the device");
    return false;
  }
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    const hipError_t err = hipStreamQuery(stream_);
    if (err == hipSuccess) {
      return true;
    }
    if (err != hipErrorNotReady) {
      return Check(err, "forward", error_msg);
    }
    const double waited =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    if (waited > kStallSeconds) {
      gpu_stalled_.store(true, std::memory_order_relaxed);
      std::fprintf(stderr,
                   "[gpu-stall] %s pass did not finish in %.0f s; failing the "
                   "request. The device stays wedged until gufo restarts.\n",
                   label, waited);
      AssignError(error_msg, std::string("GPU stall in the ") + label +
                                 " pass; restart gufo to reset the device");
      return false;
    }
    std::this_thread::yield();
  }
}

void Executor::SaveCache(BankCache* cache) const {
  cache->half_src_ = half_src_;
  cache->half_rows_ = half_rows_;
  cache->half_cols_ = half_cols_;
  cache->half_bf16_ = half_bf16_;
  cache->q8t_src_ = q8t_src_;
  cache->q8t_rows_ = q8t_rows_;
  cache->q8t_cols_ = q8t_cols_;
  cache->xn_q8_ready_ = xn_q8_ready_;
  cache->mixed_q8_ready_ = mixed_q8_ready_;
  cache->shexp_q8_ready_ = shexp_q8_ready_;
  cache->pending_combine_ = pending_combine_;
  cache->shexp_half_ready_ = shexp_half_ready_;
  cache->moe_pending_ = moe_pending_;
  cache->xn_half_ = xn_half_;
  cache->inject_fused_ = inject_fused_;
  cache->inject_parts_ = inject_parts_;
  cache->q8_slot_ = q8_slot_;
}

void Executor::LoadCache(const BankCache& cache) const {
  half_src_ = cache.half_src_;
  half_rows_ = cache.half_rows_;
  half_cols_ = cache.half_cols_;
  half_bf16_ = cache.half_bf16_;
  q8t_src_ = cache.q8t_src_;
  q8t_rows_ = cache.q8t_rows_;
  q8t_cols_ = cache.q8t_cols_;
  xn_q8_ready_ = cache.xn_q8_ready_;
  mixed_q8_ready_ = cache.mixed_q8_ready_;
  shexp_q8_ready_ = cache.shexp_q8_ready_;
  pending_combine_ = cache.pending_combine_;
  shexp_half_ready_ = cache.shexp_half_ready_;
  moe_pending_ = cache.moe_pending_;
  xn_half_ = cache.xn_half_;
  inject_fused_ = cache.inject_fused_;
  inject_parts_ = cache.inject_parts_;
  q8_slot_ = cache.q8_slot_;
}

void Executor::SetScratchHost(const Scratch& scratch, Session::Control* control,
                              std::int32_t* tokens) {
  UseScratch(scratch);
  control_host_ = control;
  tokens_host_ = tokens;
  route_bank_ = &scratch == &bank_b_scratch_ ? 1U : 0U;
}

bool Executor::ForwardBodyRange(
    Session& session, std::uint32_t n, std::uint32_t n_logits,
    bool download_logits, bool speculative, bool sparse,
    std::uint32_t start_pos, std::uint32_t pool_grid, std::uint32_t first_layer,
    std::uint32_t end_layer, std::string* error_msg,
    std::span<PrefillCheckpoint* const> checkpoints, bool initial_normed,
    bool upload_control, bool* out_normed, bool* out_res_is_half, bool premixed,
    const PreparedNpu* prepared) const {
  const Config& c = config();
  PrefillCheckpoint* const checkpoint =
      checkpoints.empty() ? nullptr : checkpoints.front();
  if (first_layer == 0 || upload_control) {
    if (!Check(hipMemcpyAsync(session.control_, control_host_,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              stream_),
               "control upload", error_msg))
      return false;
  }
  if (first_layer == 0) {
    if (!Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg))
      return false;
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }

  const auto& layers = model_->layers();
  PassCheckpoints pass_rows;
  if (checkpoint != nullptr) {
    pass_rows.tokens[0] = checkpoint->tokens;
    pass_rows.count = 1;
  }
  bool normed = initial_normed;
  const auto combine_rows = [&](const float* gamma, std::uint32_t rows,
                                const DeviceMixer* next, const float* inject) {
    Combine(s_.res, gamma, rows, inject, next);
  };

  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il)) {
      if (!Ple(l, session, n, s_.res, speculative, error_msg, false,
               checkpoints)) {
        return false;
      }
    }
    const bool mixed_tap = dflash_capture_ != nullptr && dflash_mixed_input_ &&
                           std::find(dflash_taps_.begin(), dflash_taps_.end(),
                                     il) != dflash_taps_.end();
    if (mixed_tap && premixed) {
      AssignError(error_msg, "DFlash mixed-input tap needs the layer mixer");
      return false;
    }
    const bool half_only =
        !mixed_tap && WidePrefill(n) && n <= options_.max_batch && l.linear &&
        DenseF16Route(l.ssm_in, n) && l.ssm_alpha_beta.type == GgmlType::kF16 &&
        l.ssm_alpha_beta.cols == l.ssm_in.cols;
    if (!premixed) {
      if (!HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n, error_msg,
                 half_only)) {
        return false;
      }
    }
    if (mixed_tap) {
      const auto tap = std::find(dflash_taps_.begin(), dflash_taps_.end(), il);
      const auto rows = std::min(n, dflash_capture_rows_);
      const auto width = std::size_t{c.hidden_size} * sizeof(float);
      const auto copied = hipMemcpy2DAsync(
          dflash_capture_ +
              static_cast<std::size_t>(tap - dflash_taps_.begin()) *
                  c.hidden_size,
          dflash_taps_.size() * width,
          s_.mixed + static_cast<std::size_t>(n - rows) * c.hidden_size, width,
          width, rows, hipMemcpyDeviceToDevice, stream_);
      if (copied != hipSuccess) {
        AssignError(error_msg, "DFlash mixed-input capture failed");
        return false;
      }
    }
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled() &&
                                !dflash_captures_last_layer_ &&
                                il + 1 == c.num_layers && n_logits == 1 &&
                                checkpoint == nullptr;
    const bool prepared_layer =
        prepared != nullptr && prepared->valid && prepared->groups != 0 &&
        prepared->slices != 0 && prepared->c_ids != nullptr &&
        ((prepared->linear && l.linear && !l.ssm_in.empty()) ||
         (!prepared->linear && !l.linear && !l.attn_qkv.empty()));
#ifndef GUFO_NPU
    if (prepared_layer) {
      AssignError(error_msg, "NPU whole projection needs the NPU build");
      return false;
    }
#endif
#ifdef GUFO_NPU
    if (prepared_layer) {
      NpuGemm* npu = model_->npu();
      if (npu == nullptr || !npu->Healthy()) {
        AssignError(error_msg, "NPU unavailable for whole projection");
        return false;
      }
      const std::uint32_t group_tokens = npu->tokens();
      if (group_tokens == 0 || prepared->groups * group_tokens != n) {
        AssignError(error_msg, "NPU whole projection group mismatch");
        return false;
      }
      if (prepared->linear) {
        const std::uint32_t stride = l.ssm_in.rows;
        if (stride != prepared->slices * npu->n()) {
          AssignError(error_msg, "NPU whole projection shape mismatch");
          return false;
        }
        if (!npu->Wait(stream_, prepared->ticket)) {
          AssignError(error_msg, "NPU whole projection wait failed");
          return false;
        }

        auto& s = session.linear_[il];
        const std::uint32_t channels = c.SsmConvChannels();
        bool whole_streams =
            !speculative && checkpoint == nullptr && group_tokens != 0 &&
            prepared->groups * group_tokens == n && channels % npu->n() == 0 &&
            stride == channels + c.SsmValueDim() &&
            c.SsmValueDim() % npu->n() == 0;

        const std::uint8_t* const* streams = nullptr;
        if (whole_streams) {
          streams = MakeNpuWholeStreamTable(
              npu, prepared->c_ids, prepared->groups, prepared->slices, 0,
              prepared->slices, prepared->slices, stream_);
          if (streams == nullptr) {
            whole_streams = false;
          }
        }

        if (!l.ssm_alpha_beta.empty()) {
          if (l.ssm_alpha_beta.type == GgmlType::kF16) {
            if (!blaslt_->Gemm(
                    l.ssm_alpha_beta.data, s_.x_half, s_.alpha_beta, HIP_R_16F,
                    static_cast<int>(l.ssm_alpha_beta.rows),
                    static_cast<int>(n),
                    static_cast<int>(l.ssm_alpha_beta.cols), error_msg)) {
              return false;
            }
          } else if (!Dense(l.ssm_alpha_beta, s_.mixed, s_.alpha_beta, n,
                            error_msg)) {
            return false;
          }
        }

        if (whole_streams) {
          Whole() = {streams, prepared->groups, group_tokens, prepared->slices};
        } else {
          for (std::uint32_t g = 0; g < prepared->groups; ++g) {
            float* dst =
                s_.qkvz + static_cast<std::size_t>(g) * group_tokens * stride;
            for (std::uint32_t i = 0; i < prepared->slices; ++i) {
              NpuDecodeOutput(
                  npu->Staged(stream_,
                              prepared->c_ids[static_cast<std::size_t>(g) *
                                                  prepared->slices +
                                              i]),
                  dst, group_tokens, npu->n(), stride,
                  static_cast<std::uint32_t>(i) * npu->n(), false, stream_);
            }
          }
        }
        GdnCheckpoint capture;
        if (checkpoint != nullptr) {
          capture.state[0] = checkpoint->state->linear_[il].state;
          capture.history[0] = checkpoint->state->linear_[il].conv_state;
          capture.tokens[0] = checkpoint->tokens;
          capture.count = 1;
        }
        const bool linear_ok =
            LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                            speculative, error_msg, true, true, capture);
        Whole() = {};
        if (!linear_ok) {
          return false;
        }
      } else {
        const std::uint32_t stride = l.attn_qkv.rows;
        if (stride != prepared->slices * npu->n()) {
          AssignError(error_msg, "NPU whole projection shape mismatch");
          return false;
        }
        if (!npu->Wait(stream_, prepared->ticket)) {
          AssignError(error_msg, "NPU whole projection wait failed");
          return false;
        }
        const std::uint8_t* const* attn_streams =
            !(c.num_kv_heads == 2 && c.head_dim == 256 &&
              l.attn_qkv.rows == (2 * c.num_heads + 4) * 256)
                ? nullptr
                : MakeNpuWholeStreamTable(
                      npu, prepared->c_ids, prepared->groups, prepared->slices,
                      0, prepared->slices, prepared->slices, stream_);
        if (attn_streams != nullptr) {
          Whole() = {attn_streams, prepared->groups, group_tokens,
                     prepared->slices};
          const std::uint32_t kKvSlice = prepared->slices - 1;
          for (std::uint32_t g = 0; g < prepared->groups; ++g) {
            NpuDecodeOutput(
                npu->Staged(stream_,
                            prepared->c_ids[static_cast<std::size_t>(g) *
                                                prepared->slices +
                                            kKvSlice]),
                s_.qg + static_cast<std::size_t>(g) * group_tokens * stride,
                group_tokens, npu->n(), stride, kKvSlice * npu->n(), false,
                stream_);
          }
        } else {
          for (std::uint32_t g = 0; g < prepared->groups; ++g) {
            float* dst =
                s_.qg + static_cast<std::size_t>(g) * group_tokens * stride;
            for (std::uint32_t i = 0; i < prepared->slices; ++i) {
              NpuDecodeOutput(
                  npu->Staged(stream_,
                              prepared->c_ids[static_cast<std::size_t>(g) *
                                                  prepared->slices +
                                              i]),
                  dst, group_tokens, npu->n(), stride,
                  static_cast<std::uint32_t>(i) * npu->n(), false, stream_);
            }
          }
        }
        const bool attn_ok =
            Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                      &session.control_->position, &session.control_->blocks,
                      start_pos, pool_grid, session.max_context_, sparse,
                      error_msg, last_attention, true, true, pass_rows);
        Whole() = {};
        if (!attn_ok) {
          return false;
        }
      }
    } else
#endif  // GUFO_NPU
    {
      if (l.linear) {
        GdnCheckpoint capture;
        if (checkpoint != nullptr) {
          capture.state[0] = checkpoint->state->linear_[il].state;
          capture.history[0] = checkpoint->state->linear_[il].conv_state;
          capture.tokens[0] = checkpoint->tokens;
          capture.count = 1;
        }
        if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                             speculative, error_msg, false, true, capture)) {
          return false;
        }
      } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                            n, &session.control_->position,
                            &session.control_->blocks, start_pos, pool_grid,
                            session.max_context_, sparse, error_msg,
                            last_attention, false, true, pass_rows)) {
        return false;
      }
    }

    const float* next_norm =
        il + 1 < c.num_layers
            ? (c.IsPleLayer(il + 1) ? nullptr
                                    : layers[il + 1].hc_attn.norm.f32())
            : nullptr;
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    const auto needed =
        std::max({96U, n_logits, checkpoint ? n - checkpoint->tokens + 1 : 0U});
    const auto skipped = std::getenv("GUFO_X_NOSKIP") == nullptr &&
                                 prefill_phase && !session.mtp_enabled() &&
                                 !dflash_captures_last_layer_ &&
                                 il + 1 == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      combine_rows(l.hc_ffn.norm.f32(), rows, &l.hc_ffn,
                   InjectWeights(l.hc_ffn));
      if (!HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows,
                 error_msg) ||
          !Moe(l, s_.mixed, s_.block_out, rows, error_msg))
        return false;
      combine_rows(next_norm, rows,
                   next_norm != nullptr ? &layers[il + 1].hc_attn : nullptr,
                   next_inject);
      return true;
    };
    if (skipped != 0) {
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      auto tail = RowScratch(s_, skipped);
      tail.inject =
          s_.inject + std::size_t{skipped} * c.hc_count * inject_parts_;
      UseScratch(tail);
      if (!finish(n - skipped))
        return false;
    } else if (!finish(n)) {
      return false;
    }
    normed = next_norm != nullptr;
  }

  if (out_normed != nullptr)
    *out_normed = normed;
  if (out_res_is_half != nullptr)
    *out_res_is_half = false;
  if (end_layer < c.num_layers)
    return true;

  if (checkpoint) {
    if (checkpoint->hidden_rows != 0 &&
        !Check(hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                              s_.res + std::size_t{checkpoint->tokens -
                                                   checkpoint->hidden_rows} *
                                           c.HcDim(),
                              std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                                  sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(), false,
               s_.mixed, nullptr, 1, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg) ||
        !Check(hipMemcpyAsync(checkpoint->logits.data(), s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }

  const auto kept = std::min(
      checkpoint && checkpoint->tokens < n ? n - checkpoint->tokens : n,
      options_.max_speculative);
  if (session.mtp_enabled() &&
      !Check(hipMemcpyAsync(
                 session.mtp_.target_hidden,
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg))
    return false;

  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, n_logits, error_msg)) {
      return false;
    }
    if (download_logits &&
        !Check(hipMemcpyAsync(logits_host_, s_.logits,
                              static_cast<std::size_t>(n_logits) *
                                  c.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "logits download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::CanForwardPair(const Session& session, std::size_t n,
                              std::uint32_t n_logits, std::uint32_t* nA,
                              std::uint32_t* nB, std::string* error_msg) const {
  static_cast<void>(error_msg);
  auto why = [&](int) { return false; };
  if (!TwoBankEnabled())
    return why(__LINE__);
  const char* mode = std::getenv("GUFO_TWO_BANK");
  const bool relaxed = mode != nullptr && mode[0] == '2';
  if (n < 8192 || (n % 4096 != 0 && !relaxed))
    return why(__LINE__);
  if (n > options_.max_batch)
    return why(__LINE__);
  if (session.owner_ != this)
    return why(__LINE__);
  if (session.position_ + n > session.max_context_)
    return why(__LINE__);
  const auto prefix = session.VisionLayout().PrefixLength();
  if (prefix != 0 && session.position_ < prefix)
    return why(__LINE__);
  if (session.mtp_enabled() && session.mtp_.position != session.position_)
    return why(__LINE__);
  if (n_logits > n)
    return why(__LINE__);
  if (n_logits > options_.max_logit_rows)
    return why(__LINE__);

  const std::uint32_t groups = static_cast<std::uint32_t>(n / 4096);
  std::uint32_t a_groups = (groups + 1) / 2;
  if (n % 8192 == 0)
    a_groups = groups / 2;
  const std::uint32_t a = a_groups * 4096;
  const std::uint32_t b = static_cast<std::uint32_t>(n) - a;
  if (a < 4096 || b < 4096 || a > options_.max_batch ||
      b > options_.max_batch / 2 || b > n)
    return why(__LINE__);

  if (n_logits > b)
    return why(__LINE__);

  if (nA != nullptr)
    *nA = a;
  if (nB != nullptr)
    *nB = b;
  return true;
}

bool Executor::EnsureBankBScratch(std::string* error_msg) {
  if (bank_b_allocated_)
    return true;
  const std::size_t T = options_.max_batch / 2;
  if (T == 0) {
    AssignError(error_msg, "two-bank scratch requires max_batch >= 2");
    return false;
  }
  if (!AllocateScratch(T, &bank_b_scratch_, &s_, error_msg))
    return false;

  void* control = nullptr;
  void* tokens = nullptr;
  if (!Check(host_allocations_.Allocate(&control, sizeof(Session::Control)),
             "pinned bank B control buffer", error_msg) ||
      !Check(host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
             "pinned bank B token buffer", error_msg))
    return false;
  bank_b_control_host_ = static_cast<Session::Control*>(control);
  bank_b_tokens_host_ = static_cast<std::int32_t*>(tokens);
  bank_b_allocated_ = true;
  return true;
}

bool Executor::ForwardPair(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t n_logits, float* logits,
                           std::string* error_msg) {
  std::uint32_t nA = 0;
  std::uint32_t nB = 0;
  if (!CanForwardPair(session, tokens.size(), n_logits, &nA, &nB, error_msg))
    return false;
  if (!EnsureKv(session,
                session.position_ + static_cast<std::uint32_t>(tokens.size()),
                session.mtp_enabled()
                    ? session.mtp_.position +
                          static_cast<std::uint32_t>(tokens.size())
                    : 0,
                error_msg))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!EnsureBankBScratch(error_msg))
    return false;

  PrefillPhase phase(true);
  Scratch saved_scratch = s_;
  Session::Control* saved_control_host = control_host_;
  std::int32_t* saved_tokens_host = tokens_host_;
  BankCache saved_cache;
  SaveCache(&saved_cache);

  struct PinnedInputGuard {
    hipStream_t stream;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed)
        (void)hipStreamSynchronize(stream);
    }
  } pinned_inputs{stream_};

  DropReadyQ8();
  selected_logits_ = nullptr;

  const Config& c = config();
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t start_pos = session.position_;
  // Same protocol as Forward: start the continuation-cache rows and protect
  // retained checkpoints before the chunk overwrites session state.
  if (session.continuation_hooks_) {
    const std::uint32_t end = start_pos + n;
    session.continuation_hooks_->BeforeWrite(
        false, start_pos, end, session.blocks_,
        end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
  }
  session.PreserveSnapshots(start_pos, session.mtp_.position);
  ++session.mutation_epoch_;
  const std::uint32_t b_start = start_pos + nA;
  const std::uint32_t end_pos = start_pos + n;

  auto compute = [&](std::uint32_t start, std::uint32_t count,
                     std::uint32_t prev_blocks, bool* sparse,
                     std::uint32_t* complete, std::uint32_t* pool_grid) {
    *sparse = c.compress_ratio > 0 && start + count > c.indexer_top_k;
    *complete = c.compress_ratio > 0 ? (start + count) / c.compress_ratio : 0;
    *pool_grid =
        *sparse && *complete > prev_blocks ? *complete - prev_blocks : 0;
  };

  bool a_sparse = false;
  bool b_sparse = false;
  std::uint32_t a_complete = 0;
  std::uint32_t b_complete = 0;
  std::uint32_t a_pool = 0;
  std::uint32_t b_pool = 0;
  compute(start_pos, nA, session.blocks_, &a_sparse, &a_complete, &a_pool);
  const std::uint32_t blocks_after_a = a_sparse ? a_complete : session.blocks_;
  compute(b_start, nB, blocks_after_a, &b_sparse, &b_complete, &b_pool);
  const std::uint32_t blocks_after_b = b_sparse ? b_complete : blocks_after_a;

  const std::span<const std::int32_t> tokensA = tokens.first(nA);
  const std::span<const std::int32_t> tokensB = tokens.subspan(nA);

  // Everything the launched work reads from the host sits in pinned buffers
  // the graph nodes point at: tokens and the control block, one set per bank.
  std::copy(tokensA.begin(), tokensA.end(), saved_tokens_host);
  saved_control_host->position = start_pos;
  saved_control_host->blocks = session.blocks_;
  saved_control_host->mtp_position = session.mtp_.position;
  saved_control_host->mtp_blocks = session.mtp_.blocks;
  saved_control_host->hidden_row = -1;
  std::copy(tokensB.begin(), tokensB.end(), bank_b_tokens_host_);
  bank_b_control_host_->position = b_start;
  bank_b_control_host_->blocks = blocks_after_a;
  bank_b_control_host_->mtp_position = session.mtp_.position;
  bank_b_control_host_->mtp_blocks = session.mtp_.blocks;
  bank_b_control_host_->hidden_row = -1;

  BankCache a_cache{};
  BankCache b_cache{};
  bool a_normed = false;
  bool a_res_half = false;
  bool b_normed = false;
  bool b_res_half = false;

  const std::uint32_t first_last =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) + 1 : 1;

  auto run = [&](const Scratch& scratch, Session::Control* control,
                 std::int32_t* host_tokens, std::uint32_t start,
                 std::uint32_t count, std::uint32_t pool_grid,
                 std::uint32_t first, std::uint32_t last,
                 std::uint32_t out_logits, bool download, bool* normed,
                 bool* res_half) -> bool {
    SetScratchHost(scratch, control, host_tokens);
    LoadCache(&scratch == &bank_b_scratch_ ? b_cache : a_cache);
    if (c.ple_layer >= 0 && first == 0) {
      const std::span<const std::int32_t> bank_tokens =
          start == start_pos ? tokensA : tokensB;
      if (!PleFetch(session, bank_tokens, false, error_msg))
        return false;
    }
    bool out_n = false;
    bool out_r = false;
    const bool ok = ForwardBodyRange(
        session, count, out_logits, download, false,
        start == start_pos ? a_sparse : b_sparse, start, pool_grid, first, last,
        error_msg, {}, *normed, first != 0, &out_n, &out_r);
    *normed = out_n;
    *res_half = out_r;
    // Only the prefix range consumes the single-buffered PLE staging rows.
    if (first == 0 &&
        !Check(hipStreamSynchronize(stream_), "two-bank range", error_msg))
      return false;
    return ok;
  };

  try {
    // Bank A prefix.
    a_normed = false;
    a_res_half = false;
    if (!run(saved_scratch, saved_control_host, saved_tokens_host, start_pos,
             nA, a_pool, 0, first_last, 0, false, &a_normed, &a_res_half))
      return false;
    SaveCache(&a_cache);
    a_cache.normed = a_normed;
    a_cache.res_is_half = a_res_half;

    // Bank B prefix.
    b_normed = false;
    b_res_half = false;
    if (!run(bank_b_scratch_, bank_b_control_host_, bank_b_tokens_host_,
             b_start, nB, b_pool, 0, first_last, n_logits, true, &b_normed,
             &b_res_half))
      return false;
    SaveCache(&b_cache);
    b_cache.normed = b_normed;
    b_cache.res_is_half = b_res_half;

    // Lock-step suffix.
#ifdef GUFO_NPU
    const auto& layers = model_->layers();
    NpuGemm* npu = model_->npu();
    bool whole = false;
    if (npu_whole_enabled_ && npu != nullptr && npu->Healthy() &&
        first_last < c.num_layers && NpuWarm()) {
      const std::uint32_t group_tokens = npu->tokens();
      const std::uint32_t a_groups = group_tokens == 0 ? 0 : nA / group_tokens;
      const std::uint32_t b_groups = group_tokens == 0 ? 0 : nB / group_tokens;
      const std::size_t max_half_cols = model_->max_half_cols();
      whole = group_tokens != 0 && npu->k() != 0 && npu->n() != 0 &&
              nA % group_tokens == 0 && nB % group_tokens == 0 &&
              a_groups != 0 && b_groups != 0 && a_groups <= npu_whole_groups_ &&
              b_groups <= npu_whole_groups_ &&
              max_half_cols >= static_cast<std::size_t>(npu->k());
      if (whole) {
        for (std::uint32_t il = first_last; il < c.num_layers; ++il) {
          const DeviceLayer& l = layers[il];
          if (l.linear) {
            if (l.npu_ssm_all.empty() || l.ssm_in.cols != npu->k() ||
                static_cast<std::size_t>(l.ssm_in.cols) > max_half_cols ||
                l.ssm_alpha_beta.empty() ||
                l.ssm_alpha_beta.cols != l.ssm_in.cols) {
              whole = false;
              break;
            }
          } else {
            if (l.npu_qkv_all.empty() || l.attn_qkv.cols != npu->k() ||
                static_cast<std::size_t>(l.attn_qkv.cols) > max_half_cols) {
              whole = false;
              break;
            }
          }
        }
      }
    }
    if (whole) {
      PreparedNpu preparedA{};
      PreparedNpu preparedB{};
      BankCache a_prepared = a_cache;
      BankCache b_prepared = b_cache;

      auto prefetch = [&](const Scratch& scratch, Session::Control* control,
                          std::int32_t* host_tokens, const BankCache& cache,
                          bool normed, bool res_half, std::uint32_t rows,
                          std::uint32_t il, int bank, BankCache* out_cache,
                          PreparedNpu* prepared) -> bool {
        prepared->valid = false;
        SetScratchHost(scratch, control, host_tokens);
        LoadCache(cache);
        if (dflash_mixed_input_ &&
            std::find(dflash_taps_.begin(), dflash_taps_.end(), il) !=
                dflash_taps_.end())
          return false;
        const DeviceLayer& l = layers[il];
        const bool linear = l.linear;
        const DeviceTensor& w = linear ? l.ssm_in : l.attn_qkv;
        if (w.empty() || w.cols != npu->k() ||
            static_cast<std::size_t>(w.cols) > model_->max_half_cols() ||
            (linear ? (l.npu_ssm_all.empty() || l.ssm_alpha_beta.empty() ||
                       l.ssm_alpha_beta.cols != l.ssm_in.cols)
                    : l.npu_qkv_all.empty())) {
          return false;
        }
        const std::uint32_t group_tokens = npu->tokens();
        if (group_tokens == 0 || rows % group_tokens != 0)
          return false;
        const std::uint32_t groups = rows / group_tokens;
        if (groups == 0 || groups > npu_whole_groups_)
          return false;
        const std::uint32_t slices = static_cast<std::uint32_t>(
            linear ? l.npu_ssm_all.size() : l.npu_qkv_all.size());
        const int* weight_ids =
            linear ? l.npu_ssm_all.data() : l.npu_qkv_all.data();
        const int* a_ids = npu_whole_a_[bank].data();
        const int* c_ids = npu_whole_c_[bank].data();
        if (weight_ids == nullptr || a_ids == nullptr || c_ids == nullptr)
          return false;
        const bool half_only = prefill_phase && rows >= 1024 &&
                               rows <= options_.max_batch && linear &&
                               DenseF16Route(l.ssm_in, rows) &&
                               l.ssm_alpha_beta.type == GgmlType::kF16 &&
                               l.ssm_alpha_beta.cols == l.ssm_in.cols;
        if (!HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, rows,
                   error_msg, half_only))
          return false;
        PrepareHalfInput(s_.mixed, rows, w.cols);
        for (std::uint32_t g = 0; g < groups; ++g) {
          NpuEncodeActivations(
              static_cast<const __half*>(s_.x_half) +
                  static_cast<std::size_t>(g) * group_tokens * w.cols,
              w.cols, group_tokens, npu->k(), 0, npu->k(),
              npu->Device(a_ids[g]), stream_);
          if (!npu->Submit(stream_, a_ids[g], weight_ids,
                           c_ids + static_cast<std::size_t>(g) * slices,
                           static_cast<int>(slices))) {
            AssignError(error_msg, "NPU whole projection submit failed");
            return false;
          }
        }
        prepared->valid = true;
        prepared->linear = linear;
        prepared->groups = groups;
        prepared->slices = slices;
        prepared->c_ids = c_ids;
        prepared->ticket = npu->Ticket();
        SaveCache(out_cache);
        (*out_cache).normed = normed;
        (*out_cache).res_is_half = res_half;
        return true;
      };

      if (!prefetch(saved_scratch, saved_control_host, saved_tokens_host,
                    a_cache, a_normed, a_res_half, nA, first_last, 0,
                    &a_prepared, &preparedA))
        return false;
      if (!prefetch(bank_b_scratch_, bank_b_control_host_, bank_b_tokens_host_,
                    b_cache, b_normed, b_res_half, nB, first_last, 1,
                    &b_prepared, &preparedB))
        return false;

      for (std::uint32_t il = first_last; il < c.num_layers; ++il) {
        a_normed = a_prepared.normed;
        a_res_half = a_prepared.res_is_half;
        SetScratchHost(saved_scratch, saved_control_host, saved_tokens_host);
        LoadCache(a_prepared);
        bool out_n = false;
        bool out_r = false;
        if (!ForwardBodyRange(session, nA, 0, false, false, a_sparse, start_pos,
                              a_pool, il, il + 1, error_msg, {}, a_normed, true,
                              &out_n, &out_r, preparedA.valid, &preparedA))
          return false;
        SaveCache(&a_cache);
        a_cache.normed = out_n;
        a_cache.res_is_half = out_r;
        if (il + 1 < c.num_layers) {
          if (!prefetch(saved_scratch, saved_control_host, saved_tokens_host,
                        a_cache, out_n, out_r, nA, il + 1, 0, &a_prepared,
                        &preparedA))
            return false;
        }

        b_normed = b_prepared.normed;
        b_res_half = b_prepared.res_is_half;
        SetScratchHost(bank_b_scratch_, bank_b_control_host_,
                       bank_b_tokens_host_);
        LoadCache(b_prepared);
        bool out_nb = false;
        bool out_rb = false;
        if (!ForwardBodyRange(session, nB, n_logits, true, false, b_sparse,
                              b_start, b_pool, il, il + 1, error_msg, {},
                              b_normed, true, &out_nb, &out_rb, preparedB.valid,
                              &preparedB))
          return false;
        SaveCache(&b_cache);
        b_cache.normed = out_nb;
        b_cache.res_is_half = out_rb;
        if (il + 1 < c.num_layers) {
          if (!prefetch(bank_b_scratch_, bank_b_control_host_,
                        bank_b_tokens_host_, b_cache, out_nb, out_rb, nB,
                        il + 1, 1, &b_prepared, &preparedB))
            return false;
        }
      }
    } else
#endif  // GUFO_NPU
    {
      for (std::uint32_t il = first_last; il < c.num_layers; ++il) {
        a_normed = a_cache.normed;
        a_res_half = a_cache.res_is_half;
        if (!run(saved_scratch, saved_control_host, saved_tokens_host,
                 start_pos, nA, a_pool, il, il + 1, 0, false, &a_normed,
                 &a_res_half))
          return false;
        SaveCache(&a_cache);
        a_cache.normed = a_normed;
        a_cache.res_is_half = a_res_half;

        b_normed = b_cache.normed;
        b_res_half = b_cache.res_is_half;
        if (!run(bank_b_scratch_, bank_b_control_host_, bank_b_tokens_host_,
                 b_start, nB, b_pool, il, il + 1, n_logits, true, &b_normed,
                 &b_res_half))
          return false;
        SaveCache(&b_cache);
        b_cache.normed = b_normed;
        b_cache.res_is_half = b_res_half;
      }
    }

    if (!Check(hipStreamSynchronize(stream_), "two-bank trunk", error_msg))
      return false;
    if (const NpuGemm* npu = model_->npu(); npu != nullptr && !npu->Healthy()) {
      AssignError(error_msg,
                  "NPU run timed out; the batch result is discarded");
      return false;
    }

    if (n_logits > 0 && logits != nullptr) {
      if (NpuLogitsCorrupt(model_->npu(), logits_host_,
                           static_cast<std::size_t>(n_logits) * c.vocab_size)) {
        AssignError(error_msg,
                    "NPU prefill returned non-finite logits; the batch result "
                    "is discarded and the NPU is disabled");
        return false;
      }
      std::copy_n(logits_host_,
                  static_cast<std::size_t>(n_logits) * c.vocab_size, logits);
    }

    if (session.mtp_enabled()) {
      PrefillPhase draft_phase(false);

      session.position_ = b_start;
      session.blocks_ = blocks_after_a;
      a_normed = a_cache.normed;
      a_res_half = a_cache.res_is_half;
      SetScratchHost(saved_scratch, saved_control_host, saved_tokens_host);
      LoadCache(a_cache);
      if (!MtpForward(session, tokensA.subspan(1), 0, {.kv_only = true},
                      error_msg, saved_scratch.res))
        return false;

      session.position_ = end_pos;
      session.blocks_ = blocks_after_b;
      b_normed = b_cache.normed;
      b_res_half = b_cache.res_is_half;
      SetScratchHost(bank_b_scratch_, bank_b_control_host_,
                     bank_b_tokens_host_);
      LoadCache(b_cache);
      if (!MtpForward(session, tokensB.subspan(1), 0, {.kv_only = true},
                      error_msg, bank_b_scratch_.res))
        return false;
    }

    session.position_ = end_pos;
    session.blocks_ = blocks_after_b;
    session.spec_base_ = b_start;
    session.spec_tokens_ = 0;
    pinned_inputs.completed = true;
    SetScratchHost(saved_scratch, saved_control_host, saved_tokens_host);
    LoadCache(saved_cache);
    return true;
  } catch (...) {
    SetScratchHost(saved_scratch, saved_control_host, saved_tokens_host);
    LoadCache(saved_cache);
    throw;
  }
}

}  // namespace gufo::models::qwen4exp::rocm
