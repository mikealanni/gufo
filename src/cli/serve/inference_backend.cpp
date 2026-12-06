#include "src/cli/serve/inference_backend.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/core/hip/hip_utils.hpp"
#include "src/core/platform/pages.hpp"
#include "src/core/speculative/prompt_lookup.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/flint/chat_template.hpp"
#include "src/models/flint/gpu/engine.hpp"
#include "src/models/glm53_flash/chat_template.hpp"
#include "src/models/glm53_flash/engine.hpp"
#include "src/models/inkling/chat_template.hpp"
#include "src/models/inkling/gpu/engine.hpp"
#include "src/models/laguna/chat_template.hpp"
#include "src/models/laguna/gpu/engine.hpp"
#include "src/models/ling32/chat_template.hpp"
#include "src/models/ling32/gpu/engine.hpp"
#include "src/models/qwen/hip/auto_draft.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/jev_model.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/raon1/engine.hpp"
#if defined(GUFO_NPU)
#include "src/models/qwen38_flash_next/jev_npu.hpp"
#endif
#endif

namespace gufo::server {

namespace {
/// Path of the GGUF being loaded, for the page-cache drop before the sessions.
std::string g_loading_model_path;
}  // namespace

// A selected token ends the turn only when the request admits EOS and the token
// is one of the model's stop tokens. The engine stops there itself and the stop
// is reported by the engine, so this stays per-request state.
template<typename State, typename Tokens>
bool EndsTurn(const State& state, const Tokens& tokens, int token) {
  return state.stop_at_eos() && tokens.IsStopToken(token);
}

namespace {

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

#if defined(ENGINE_ENABLE_HIP)

struct QwenImageContext final : TextPromptContext {
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
};

tokenization::ChatTemplateOptions QwenChatOptions(const ChatRequest& request,
                                                  std::uint32_t max_context) {
  auto options = tokenization::ResolveQwenChatOptions(request.reasoning,
                                                      request.add_vision_id);
  options.require_tool_call =
      request.tool_choice == ChatRequest::ToolChoice::kRequired;
  // gufo #285: the rendered prompt may be as long as the context can hold.
  options.max_output_bytes =
      tokenization::RenderedPromptBoundBytes(max_context);
  return options;
}

std::optional<std::size_t> CountQwenPromptTokens(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context) {
  const auto options = QwenChatOptions(request, max_context);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  if (std::ranges::none_of(request.messages,
                           [](const auto& m) { return !m.images.empty(); })) {
    const auto tokens = tokenization::QwenChatTemplate::RenderAndTokenize(
        tokenizer, request.messages, tools, options);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }
  // Reuse generation's CPU image preparation, including resize, token
  // expansion and projector validation. Counting does not encode images on
  // the GPU or admit the prompt to an execution context. Keep only the shared
  // layout's signed position limit so oversized prompts can still be sized.
  return models::qwen::vision::Prepare(
             tokenizer, request.messages, tools, options,
             encoder ? encoder->identity() : std::string_view{},
             std::numeric_limits<std::int32_t>::max())
      .tokens.size();
}

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context) {
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context);
  auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, request.messages,
          request.tool_choice == ChatRequest::ToolChoice::kNone
              ? std::span<const tokenization::ChatTool>{}
              : std::span<const tokenization::ChatTool>{request.tools},
          options,
          encoder && has_images ? encoder->identity() : std::string_view{},
          max_context));
  const auto cache_prefix = prompt->stable_prefix_tokens;
  if (prompt->images.empty())
    return {std::move(prompt->tokens), {}, cache_prefix};
  if (!encoder)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  auto context = std::make_shared<QwenImageContext>();
  context->cache_identity = prompt->cache_identity;
  for (const auto& image : prompt->images) {
    const auto identity = prompt->IdentityForPrefix(image.grid.offset);
    context->cache_prefixes.push_back(
        {image.grid.offset, {identity.begin(), identity.end()}});
  }
  context->prompt = prompt;
  return {prompt->tokens, std::move(context), cache_prefix};
}

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return {};
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  if (!image)
    throw std::invalid_argument("invalid Qwen prompt context");
  return image->prompt;
}

// Hash the sidecar and upload its weights while the model loads, before the
// runner claims state capacity and the RAM cache is sized. Otherwise the first
// image request hashes the whole sidecar in its queue time and uploads the
// weights in its prefill, after admission and the cache were sized without
// them.
void PrepareVision(
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder) {
  if (!encoder)
    return;
  const auto started = Clock::now();
  (void)encoder->identity();
  const auto hashed = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  Logger::Info("loader",
               "event=vision_prepared resident_bytes=" +
                   std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
                   std::to_string(Milliseconds(hashed - started).count()) +
                   " upload_ms=" +
                   std::to_string(Milliseconds(uploaded - hashed).count()) +
                   " device_heap_free_bytes=" + std::to_string(heap_free) +
                   " " + Logger::MemoryStatus());
}

constexpr std::string_view kDeepSeekStateAbi =
    "deepseek-v4-flash-gfx1151-state-v4";
constexpr std::array<std::uint8_t, 8> kQwenPersistentSnapshotMagic = {
    'G', 'Q', 'W', 'R', 'U', 'N', '0', '1'};
constexpr std::uint32_t kQwenPersistentPayloadVersion = 3;
constexpr std::size_t kQwenMaxResumeTokens = 9;
constexpr std::size_t kFlashNextGridTokens = 8192;
// A step that keeps more rows than an ordinary verification (a wide copy)
// leaves the draft caught up and cannot rewind (FinishSpeculativeDecode).
static_assert(kQwenMaxResumeTokens ==
              hip::QwenDFlashGpuDraftBackend::kMaxPendingRows + 1);
constexpr std::size_t kQwenPersistentSnapshotHeaderBytes = 112;
constexpr std::uint32_t kQwenPersistentSpeculativeFlag = 1U << 0U;
constexpr std::uint32_t kQwenPersistentPendingTokenFlag = 1U << 1U;

constexpr std::string_view QwenStateAbi(bool speculative,
                                        bool fp16_attention_kv,
                                        bool bf16_recurrent_state) noexcept {
  if (bf16_recurrent_state) {
    if (speculative) {
      return fp16_attention_kv
                 ? "qwen-gfx1151-dflash-state-v4-fp16-kv-bf16-recurrent"
                 : "qwen-gfx1151-dflash-state-v4-fp32-kv-bf16-recurrent";
    }
    return fp16_attention_kv ? "qwen-gfx1151-state-v3-fp16-kv-bf16-recurrent"
                             : "qwen-gfx1151-state-v3-fp32-kv-bf16-recurrent";
  }
  if (speculative) {
    return fp16_attention_kv ? "qwen-gfx1151-dflash-state-v3-fp16-kv"
                             : "qwen-gfx1151-dflash-state-v3-fp32-kv";
  }
  return fp16_attention_kv ? "qwen-gfx1151-state-v2-fp16-kv"
                           : "qwen-gfx1151-state-v2-fp32-kv";
}

/// Embedded heads have no artifact of their own: they inherit the target's.
bool DiscardEmbeddedDraftFingerprint(
    const TextDiskCacheConfig& config) noexcept {
  return !config.directory.empty() &&
         config.draft_model_artifact_fingerprint.empty();
}

bool DiskCacheEnabled(const TextDiskCacheConfig& config) noexcept {
  return !config.directory.empty();
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::vector<std::uint8_t> DeepSeekCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view support_fingerprint,
    std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "DeepSeek disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=deepseek4\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=joyai-byte-bpe-v1\n"
           << "chat_template=" << models::deepseek_v4_flash::ChatTemplateId()
           << '\n'
           << "chat_template_reference_sha256="
           << models::deepseek_v4_flash::EncoderReferenceSha256() << '\n'
           << "state_abi=" << kDeepSeekStateAbi << '\n'
           << "payload_layout=ds4-rocm-v4-window128-continuation\n"
           // Cached frontiers also depend on the compiled numerical routes.
           << "numerics=ds4-scalar-verifier-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=deepseek4-compiled-v1\n"
           << "adapters=none\n";
  identity << "support_id=" << core::kGgufIdentityScheme << ':'
           << support_fingerprint << '\n'
           << "max_draft_tokens=" << max_draft_tokens << '\n'
           << "draft_policy=dspark-cost-v5-window128\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> QwenFlashNextCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view mtp_fingerprint,
    bool has_mtp, std::uint32_t max_context, std::uint32_t max_draft_tokens,
    std::uint32_t decode_concurrency) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen3.8-Flash-Next disk cache requires an artifact fingerprint");
  }
  if (has_mtp && !IsSha256Hex(mtp_fingerprint)) {
    throw std::invalid_argument(
        "Qwen3.8-Flash-Next MTP disk cache requires a draft artifact "
        "fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=qwen38-flash-next\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen38-reasoning-compiled-v3\n"
           << "chat_template_reference_sha256="
           << tokenization::QwenChatTemplate::OfficialTemplateSha256() << '\n'
           << "state_abi=qwen38-flash-next-rocm-session-v1\n"
           << "payload_layout=qfn-rocm-session-snapshot-v"
           << models::qwen38_flash_next::Session::kSnapshotPayloadVersion
           << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (has_mtp) {
    identity << "draft_backend=qfn-mtp-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << mtp_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n'
             << "draft_cost_concurrency=" << decode_concurrency << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> QwenCompatibilityIdentity(
    std::string_view artifact_fingerprint,
    std::string_view draft_artifact_fingerprint, std::uint32_t max_context,
    const hip::QwenExecutionPolicy& execution_policy, bool speculative,
    const speculative::SpeculativeOptions& speculative_options,
    std::string_view draft_kind = "dflash2") {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen disk cache requires an artifact fingerprint");
  }
  if (speculative && !IsSha256Hex(draft_artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen DFlash disk cache requires a draft artifact fingerprint");
  }
  const std::string_view state_abi =
      QwenStateAbi(speculative, execution_policy.UsesFp16AttentionKv(),
                   execution_policy.UsesBf16RecurrentState());
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=qwen3.8\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen38-reasoning-compiled-v3\n"
           << "chat_template_reference_sha256="
           << tokenization::QwenChatTemplate::OfficialTemplateSha256() << '\n'
           << "state_abi=" << state_abi << '\n'
           << "payload_layout=qwen-gfx1151-live-prefix-v3\n"
           // Older learned boundaries could keep logits from an earlier
           // prefix. Their payload has no readiness tag to distinguish them.
           << "checkpoint_frontier=complete-prefix-v1\n"
           << "numerics=qwen-bf16-fp32-prefill-v1\n"
           << "rmsnorm=fused-square-sum-v1\n"
           << "prefill_attention=visible-causal-tail-v1\n"
           << "attention_split_min_context="
           << hip::detail::kSplitKDecodeAttentionMinContext << '\n'
           << "attention_split_count="
           << hip::detail::kSplitKDecodeAttentionMaxSplits << '\n'
           << "kv_storage="
           << (execution_policy.UsesFp16AttentionKv() ? "fp16" : "fp32") << '\n'
           << "recurrent_storage="
           << (execution_policy.UsesBf16RecurrentState() ? "bf16" : "fp32")
           << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=qwen-gguf-config-v1\n"
           << "adapters=none\n";
  if (speculative && draft_kind != "dflash2") {
    identity << "draft_backend=qwen-" << draft_kind << "-gfx1151-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << draft_artifact_fingerprint << '\n'
             << "draft_max_tokens=" << speculative_options.max_draft_tokens
             << '\n';
  }
  if (speculative && draft_kind == "dflash2") {
    identity
        << "draft_backend=dflash2-gfx1151-v1\n"
        << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
        << draft_artifact_fingerprint << '\n'
        << "draft_state_layout=dflash-window-kv-and-frontier-v4\n"
        << "draft_policy="
        << speculative::DFlashDraftPolicyName(speculative_options.dflash_policy)
        << "-v3\n"
        << "draft_max_tokens=" << speculative_options.max_draft_tokens << '\n'
        << "draft_min_tokens=" << speculative_options.min_draft_tokens << '\n'
        << "draft_initial_tokens=" << speculative_options.initial_draft_tokens
        << '\n'
        << "draft_rolling_window=" << speculative_options.rolling_window << '\n'
        << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "draft_target_acceptance="
        << speculative_options.target_acceptance_rate << '\n'
        << "draft_adaptive="
        << (speculative_options.enable_adaptive_draft_length ? "true" : "false")
        << '\n'
        << "draft_batched_verification="
        << (speculative_options.use_batched_verification ? "true" : "false")
        << '\n'
        << "draft_target_verification=decode-equivalent-v1\n";
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("Qwen persistent snapshot header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
T GetLittleEndian(std::span<const std::uint8_t> source, std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("Qwen persistent snapshot header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

std::size_t CheckedPersistentAdd(std::size_t left, std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("Qwen persistent snapshot size overflows");
  }
  return left + right;
}

std::size_t PersistentSizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("Qwen persistent snapshot size overflows");
  }
  return static_cast<std::size_t>(value);
}

struct QwenDraftModels {
  std::shared_ptr<const hip::QwenDFlashGpuModel> dflash;
  std::shared_ptr<const hip::QwenMtpGpuModel> mtp;

  [[nodiscard]] bool Enabled() const noexcept {
    return dflash != nullptr || mtp != nullptr;
  }
  [[nodiscard]] std::string_view Kind() const noexcept {
    return dflash != nullptr && mtp != nullptr ? "auto"
           : mtp != nullptr                    ? "mtp"
                                               : "dflash2";
  }
};

class QwenTextRunnerState final : public TextRunnerState {
public:
  QwenTextRunnerState(std::shared_ptr<const hip::QwenGpuModel> model,
                      std::uint32_t max_context, QwenDraftModels drafts,
                      speculative::SpeculativeOptions speculative_options,
                      hip::QwenExecutionPolicy execution_policy,
                      std::uint32_t copy_rows = 0)
      : model_(std::move(model)) {
    resume_tokens_.reserve(kQwenMaxResumeTokens);
    rollback_tokens_.reserve(kQwenMaxResumeTokens);
    std::string error;
    executor_ = hip::QwenGpuExecutor::Create(model_, &error, max_context,
                                             execution_policy);
    if (executor_ == nullptr) {
      throw std::runtime_error("Failed to create GPU session: " + error);
    }
    if (drafts.Enabled()) {
      // The DFlash block sets its own draft width, wider than the shared
      // --draft-tokens bound that the other drafters keep.
      auto verifier_options = speculative_options;
      if (drafts.dflash != nullptr) {
        verifier_options.max_draft_tokens =
            std::max(speculative_options.max_draft_tokens,
                     std::min<std::uint32_t>(
                         drafts.dflash->GetDFlashConfig().block_size - 1U,
                         speculative::DFlashLengthController::kMaxDraftTokens));
        verifier_options.initial_draft_tokens =
            std::max(verifier_options.initial_draft_tokens,
                     verifier_options.max_draft_tokens);
      }
      std::unique_ptr<hip::QwenDFlashGpuDraftBackend> dflash_backend;
      if (drafts.dflash != nullptr) {
        dflash_backend = hip::QwenDFlashGpuDraftBackend::Create(
            drafts.dflash,
            hip::QwenDFlashGpuDraftConfig{
                .max_context = max_context,
                .max_draft_tokens = speculative_options.max_draft_tokens,
                .policy = speculative_options.dflash_policy,
                .max_copy_rows = copy_rows,
            },
            &error);
        if (dflash_backend == nullptr) {
          throw std::runtime_error("Failed to create DFlash session: " + error);
        }
      }
      std::unique_ptr<hip::QwenMtpGpuDraftBackend> mtp_backend;
      if (drafts.mtp != nullptr) {
        mtp_backend = hip::QwenMtpGpuDraftBackend::Create(
            drafts.mtp,
            hip::QwenMtpGpuDraftConfig{
                .max_context = max_context,
                .max_draft_tokens = std::min<std::uint32_t>(
                    speculative_options.max_draft_tokens,
                    speculative::DFlashLengthController::kMaxCohortDraftTokens),
                .vision_input = &executor_->VisionInput(),
            },
            &error);
        if (mtp_backend == nullptr) {
          throw std::runtime_error("Failed to create MTP session: " + error);
        }
      }
      std::unique_ptr<speculative::IDraftBackend> draft_backend;
      if (dflash_backend != nullptr && mtp_backend != nullptr) {
        draft_backend = hip::QwenAutoDraftBackend::Create(
            std::move(dflash_backend), std::move(mtp_backend),
            model_->GetConfig().num_layers, &error);
        if (draft_backend == nullptr) {
          throw std::runtime_error("Failed to create auto draft: " + error);
        }
      } else if (dflash_backend != nullptr) {
        draft_backend = std::move(dflash_backend);
      } else {
        draft_backend = std::move(mtp_backend);
      }
      draft_backend_ = draft_backend.get();
      verifier_ = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, std::move(draft_backend), verifier_options);
    }
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    executor_->SetCancellationCheck(check);
  }

  void Invalidate() noexcept override {
    if (verifier_ != nullptr) {
      verifier_->Reset();
    }
    executor_->Reset();
    sequence_.clear();
    position_ = 0;
    frontier_.reset();
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
    rollback_tokens_.clear();
    rollback_logits_.clear();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    try {
      auto usage = executor_->GetMemoryUsage();
      if (draft_backend_ != nullptr) {
        const auto [state_bytes, scratch_bytes] =
            draft_backend_->RequestMemoryBytes();
        usage.request_state_bytes += state_bytes;
        usage.temporary_scratch_bytes += scratch_bytes;
      }
      return {
          .per_request_state_bytes = usage.request_state_bytes,
          .temporary_scratch_bytes = usage.temporary_scratch_bytes,
      };
    } catch (...) {
      return {};
    }
  }

  [[nodiscard]] bool speculative() const noexcept {
    return verifier_ != nullptr;
  }

  void PrimeSpeculative(std::span<const TextRunnerToken> prompt,
                        bool decode_ready) {
    if (verifier_ == nullptr) {
      throw std::logic_error("Qwen state has no speculative verifier");
    }
    frontier_ = verifier_->Prime(prompt, decode_ready);
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    sequence_.assign(prompt.begin(), prompt.end());
    position_ = prompt.size();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
  }

  void PreparePrefixReuse(std::span<const TextRunnerToken> prefix) {
    if (position_ != prefix.size() || !frontier_.has_value()) {
      throw std::logic_error(
          "Qwen retained prefix does not match its target state");
    }
    if (verifier_ != nullptr) {
      verifier_->BeginRequest();
      sequence_.assign(prefix.begin(), prefix.end());
      // Verification's frontier may be a sampled draw. A new request must
      // select from its distribution again, including when it switches to
      // greedy sampling or omits the previously published pending token.
      if (!resume_tokens_.empty() && !frontier_logits_.empty()) {
        sampling::SamplerState greedy;
        frontier_ = greedy.Sample(frontier_logits_);
      }
    }
    frontier_published_ = false;
    rollback_position_.reset();
  }

  bool ResumeGeneratedToken(TextRunnerToken token, bool decode_ready) {
    if (resume_tokens_.empty())
      return false;
    if (resume_tokens_.front() != token) {
      resume_tokens_.clear();
      return false;
    }
    resume_tokens_.erase(resume_tokens_.begin());
    // This token was already published by the previous request. Consume it
    // with decode arithmetic, exactly as AR did, before chunking the new
    // prompt suffix. Including it in a prefill chunk changes recurrent state.
    const auto position = static_cast<std::uint32_t>(position_);
    frontier_ = verifier_ != nullptr
                    ? verifier_->AdvanceCommittedToken(token, position)
                    : executor_->ForwardToken(token, position);
    if (verifier_ != nullptr)
      sequence_.push_back(token);
    ++position_;
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = executor_->CopyLastLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    return true;
  }

  void ExtendSpeculative(std::span<const TextRunnerToken> suffix,
                         bool decode_ready) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative prefix is not initialized");
    }
    if (sequence_.size() != position_) {
      throw std::logic_error(
          "Qwen speculative sequence does not match retained position");
    }
    frontier_ = verifier_->ExtendPrompt(
        suffix, static_cast<std::uint32_t>(position_), decode_ready);
    sequence_.insert(sequence_.end(), suffix.begin(), suffix.end());
    position_ += suffix.size();
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    frontier_published_ = false;
  }

  [[nodiscard]] TextRunnerToken SelectFrontier(
      sampling::SamplerState& sampler) const {
    if (!frontier_.has_value()) {
      throw std::logic_error("Qwen state has no next-token frontier");
    }
    if (sampler.config().can_use_unmodified_argmax() ||
        (verifier_ == nullptr && sampler.CanSelectArgmax(*frontier_))) {
      return *frontier_;
    }
    if (frontier_logits_.empty()) {
      return executor_->SampleLastLogits(sampler);
    }
    return executor_->SampleCachedLogits(frontier_logits_, sampler);
  }

  [[nodiscard]] bool PrepareSpeculativeDecode(std::size_t max_tokens,
                                              sampling::SamplerState& sampler,
                                              TextDecodeStep& result) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative state has no frontier");
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen speculative decode budget must be at least one token");
    }
    resume_tokens_.clear();
    if (!frontier_published_) {
      if (!sampler.config().can_use_unmodified_argmax())
        frontier_ = SelectFrontier(sampler);
      const auto logprobs =
          sampler.config().logprobs
              ? sampling::CollectLogprobs(CopyFrontierLogits(), *frontier_,
                                          sampler.config().logprobs)
              : std::nullopt;
      if (!AppendSpeculativeSelection(*frontier_, sampler, result, logprobs))
        return false;
      frontier_published_ = true;
    }
    return result.selections.size() < max_tokens;
  }

  [[nodiscard]] speculative::SpeculativeVerifier::StepRequest
  VerificationRequest(std::size_t remaining, sampling::SamplerState& sampler) {
    rollback_position_ = position_;
    rollback_tokens_.assign(1, *frontier_);
    rollback_logits_ = std::move(frontier_logits_);
    // Verification keeps its own EOS handling: the tokenizer stop set already
    // covers EOS, so a sentinel id here would change nothing. An ignore-EOS
    // request instead publishes the stop token in AppendSpeculativeSelection
    // and continues, at the cost of a window clipped on every EOS crossing.
    return {*verifier_,
            sequence_,
            static_cast<std::uint32_t>(position_),
            *frontier_,
            model_->GetTokenizer().GetEosTokenId(),
            static_cast<std::uint32_t>(std::min<std::size_t>(
                remaining, std::numeric_limits<std::uint32_t>::max())),
            sampler};
  }

  void FinishSpeculativeDecode(
      speculative::SpeculativeVerifier::StepResult verification,
      sampling::SamplerState& sampler, TextDecodeStep& result) {
    result.draft_rounds = verification.draft_count > 0 ? 1 : 0;
    result.draft_tokens = verification.draft_count;
    result.draft_accepted_tokens = verification.accepted_count;
    result.lookup_tokens = verification.lookup_tokens;
    result.lookup_accepted_tokens = verification.lookup_accepted_tokens;
    result.execution_plan = {
        .kind = verification.physical_width > 1
                    ? TextExecutionPlanKind::kBatched
                    : TextExecutionPlanKind::kSerial,
        .physical_width = verification.physical_width,
    };
    std::size_t index = 0;
    for (const TextRunnerToken token : verification.emitted_tokens) {
      auto logprobs = verification.logprobs.empty()
                          ? std::nullopt
                          : std::optional(verification.logprobs.at(index++));
      // Each prediction consumes one input, including a terminal prediction.
      // EOS itself remains the unconsumed frontier and is not published.
      ++position_;
      if (!AppendSpeculativeSelection(token, sampler, result,
                                      std::move(logprobs)))
        break;
      rollback_tokens_.push_back(token);
    }
    frontier_ = verification.next_token;
    frontier_logits_ = std::move(verification.next_token_logits);
    frontier_published_ = !result.stop;
    set_pending_token(frontier_published_ ? frontier_ : std::nullopt);
    // A wide copy that kept more rows than the draft may leave pending has
    // already injected them (CatchUpPendingFeatures): its state is final, like
    // a target-only step's.
    if (verification.draft_count == 0 ||
        verification.emitted_tokens.size() >
            hip::QwenDFlashGpuDraftBackend::kMaxPendingRows)
      rollback_position_.reset();
  }

  void PrepareCancellation() {
    if (!rollback_position_)
      return;
    if (rollback_tokens_.empty() ||
        rollback_tokens_.size() > kQwenMaxResumeTokens ||
        rollback_logits_.empty())
      throw std::logic_error(
          "Qwen cancelled verification has no exact frontier");
    // Verification already saved the target state. Its target features are
    // still pending in the draft, so rewinding needs no new per-step copy.
    draft_backend_->DiscardPendingTargetContext(
        static_cast<std::uint32_t>(*rollback_position_));
    executor_->RestoreState();
    position_ = *rollback_position_;
    sequence_.resize(position_);
    frontier_logits_ = std::move(rollback_logits_);
    sampling::SamplerState greedy;
    frontier_ = greedy.Sample(frontier_logits_);
    frontier_published_ = false;
    resume_tokens_ = std::move(rollback_tokens_);
    rollback_position_.reset();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculative(
      std::size_t max_tokens, sampling::SamplerState& sampler) {
    TextDecodeStep result;
    sampling::SamplerState working_sampler = sampler;
    if (PrepareSpeculativeDecode(max_tokens, working_sampler, result)) {
      const auto request = VerificationRequest(
          max_tokens - result.selections.size(), working_sampler);
      auto verification = verifier_->VerifyStep(
          sequence_, request.position, request.current_token, request.eos_id,
          request.max_emitted_tokens, working_sampler);
      FinishSpeculativeDecode(std::move(verification), working_sampler, result);
    }
    sampler.SetRngState(working_sampler.rng_state());
    return result;
  }

  [[nodiscard]] hip::QwenGpuExecutor& executor() const { return *executor_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] const std::optional<TextRunnerToken>& frontier()
      const noexcept {
    return frontier_;
  }
  void set_frontier(TextRunnerToken frontier) noexcept {
    frontier_ = frontier;
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
  }
  [[nodiscard]] std::vector<float> CopyFrontierLogits() const {
    if (!frontier_logits_.empty()) {
      return frontier_logits_;
    }
    const auto logits = executor_->CopyLastLogits();
    return {logits.begin(), logits.end()};
  }
  void RestoreFrontierLogits(std::vector<float> logits) {
    frontier_logits_ = std::move(logits);
  }
  [[nodiscard]] const std::vector<TextRunnerToken>& pending_tokens()
      const noexcept {
    return resume_tokens_;
  }
  void set_pending_token(std::optional<TextRunnerToken> token) {
    resume_tokens_.clear();
    if (token)
      resume_tokens_.push_back(*token);
  }
  void RestorePendingTokens(std::span<const TextRunnerToken> tokens) {
    resume_tokens_.assign(tokens.begin(), tokens.end());
    rollback_position_.reset();
  }
  [[nodiscard]] std::unique_ptr<speculative::SpeculativeVerifierSnapshot>
  SaveVerifierSnapshot() const {
    return verifier_ != nullptr ? verifier_->Snapshot() : nullptr;
  }
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const {
    std::size_t bytes = executor_->SnapshotPayloadBytes(position_);
    const auto checked_add = [&bytes](std::size_t value) {
      if (value > std::numeric_limits<std::size_t>::max() - bytes) {
        throw std::overflow_error("Qwen snapshot size overflows");
      }
      bytes += value;
    };
    const std::size_t logits_count = frontier_logits_.empty()
                                         ? model_->GetConfig().vocab_size
                                         : frontier_logits_.size();
    if (logits_count >
        std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      throw std::overflow_error("Qwen snapshot size overflows");
    }
    checked_add(logits_count * sizeof(float));
    checked_add(resume_tokens_.size() * sizeof(TextRunnerToken));
    checked_add(std::ranges::count_if(executor_->VisionLayout().images,
                                      [this](const auto& image) {
                                        return image.offset < position_;
                                      }) *
                sizeof(models::qwen::vision::ImageGrid));
    if (verifier_ != nullptr) {
      checked_add(verifier_->SnapshotPayloadBytes());
    }
    return bytes;
  }
  void RestoreVerifierSnapshot(
      const speculative::SpeculativeVerifierSnapshot& snapshot) {
    if (verifier_ == nullptr) {
      throw std::invalid_argument(
          "cannot restore speculative state into a plain Qwen session");
    }
    verifier_->RestoreSnapshot(snapshot);
  }
  void RestoreVerifierPersistentSnapshot(
      std::span<const std::uint8_t> payload) {
    if (verifier_ == nullptr) {
      throw std::invalid_argument(
          "cannot restore speculative persistent state into a plain Qwen "
          "session");
    }
    verifier_->RestorePersistentSnapshot(payload);
  }

private:
  bool AppendSpeculativeSelection(
      TextRunnerToken token, sampling::SamplerState& sampler,
      TextDecodeStep& result,
      std::optional<sampling::TokenLogprobs> logprobs = {}) {
    if (stop_at_eos() && model_->GetTokenizer().IsStopToken(token)) {
      result.terminal_logprobs = std::move(logprobs);
      result.stop = true;
      return false;
    }
    result.selections.push_back({
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    });
    sequence_.push_back(token);
    set_pending_token(token);
    sampler.Accept(token);
    return true;
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::unique_ptr<hip::QwenGpuExecutor> executor_;
  std::unique_ptr<speculative::SpeculativeVerifier> verifier_;
  // Owned by verifier_; used only to account the session's draft allocations.
  speculative::IDraftBackend* draft_backend_{nullptr};
  std::vector<TextRunnerToken> sequence_;
  std::size_t position_{0};
  std::optional<TextRunnerToken> frontier_;
  std::vector<float> frontier_logits_;
  bool frontier_published_{false};
  std::vector<TextRunnerToken> resume_tokens_;
  std::optional<std::size_t> rollback_position_;
  std::vector<TextRunnerToken> rollback_tokens_;
  std::vector<float> rollback_logits_;
};

class QwenTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  QwenTextRunnerSnapshot(
      std::shared_ptr<const hip::QwenGpuModel> model,
      std::unique_ptr<hip::QwenGpuSnapshot> snapshot, std::size_t position,
      std::optional<TextRunnerToken> frontier,
      std::vector<float> frontier_logits,
      std::vector<TextRunnerToken> pending_tokens,
      std::unique_ptr<speculative::SpeculativeVerifierSnapshot>
          verifier_snapshot)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position),
        frontier(frontier),
        frontier_logits(std::move(frontier_logits)),
        pending_tokens(std::move(pending_tokens)),
        verifier_snapshot(std::move(verifier_snapshot)) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return (snapshot != nullptr ? snapshot->PayloadBytes() : 0) +
           frontier_logits.size() * sizeof(float) +
           pending_tokens.size() * sizeof(TextRunnerToken) +
           (verifier_snapshot != nullptr ? verifier_snapshot->PayloadBytes()
                                         : 0);
  }

  std::shared_ptr<const hip::QwenGpuModel> model;
  std::unique_ptr<hip::QwenGpuSnapshot> snapshot;
  std::size_t position;
  std::optional<TextRunnerToken> frontier;
  std::vector<float> frontier_logits;
  std::vector<TextRunnerToken> pending_tokens;
  std::unique_ptr<speculative::SpeculativeVerifierSnapshot> verifier_snapshot;
};

QwenTextRunnerState& RequireQwenState(TextRunnerState& state) {
  auto* qwen = dynamic_cast<QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

const QwenTextRunnerState& RequireQwenState(const TextRunnerState& state) {
  const auto* qwen = dynamic_cast<const QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

// Owns a four-byte device buffer and a private stream from load, so probing
// a lost context needs no allocation. HIP context loss is sticky: after a GPU
// reset even this memset fails with a hard error. Only such an error marks the
// device lost; a memset still pending at the deadline may be queued behind
// long kernels on the shared hardware queues, so it counts as usable.
class HipTextModelRunner : public TextModelRunner {
public:
  HipTextModelRunner() {
    HIP_CHECK(hipStreamCreateWithFlags(&probe_stream_, hipStreamNonBlocking));
    if (const auto error = hipMalloc(&probe_buffer_, sizeof(std::uint32_t));
        error != hipSuccess) {
      hip::LogCleanupError(hipStreamDestroy(probe_stream_));
      throw std::runtime_error(std::string("device probe allocation: ") +
                               hipGetErrorString(error));
    }
  }
  ~HipTextModelRunner() override {
    hip::LogCleanupError(hipFree(probe_buffer_));
    hip::LogCleanupError(hipStreamDestroy(probe_stream_));
  }
  HipTextModelRunner(const HipTextModelRunner&) = delete;
  HipTextModelRunner& operator=(const HipTextModelRunner&) = delete;
  HipTextModelRunner(HipTextModelRunner&&) = delete;
  HipTextModelRunner& operator=(HipTextModelRunner&&) = delete;

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    if (!probe_pending_) {
      // Clear the failed work unit's thread-local error before probing.
      (void)hipGetLastError();
      if (hipMemsetAsync(probe_buffer_, 0, sizeof(std::uint32_t),
                         probe_stream_) != hipSuccess ||
          hipGetLastError() != hipSuccess)
        return DeviceProbeStatus::kLost;
      probe_pending_ = true;
    }
    const auto status = hipStreamQuery(probe_stream_);
    if (status == hipErrorNotReady)
      return DeviceProbeStatus::kPending;
    probe_pending_ = false;
    return status == hipSuccess ? DeviceProbeStatus::kUsable
                                : DeviceProbeStatus::kLost;
  }

  [[nodiscard]] bool DeviceUsable() const override {
    constexpr auto kTimeout = std::chrono::seconds(5);
    const auto deadline = Clock::now() + kTimeout;
    for (;;) {
      const auto status = PollDevice();
      if (status == DeviceProbeStatus::kUsable)
        return true;
      if (status == DeviceProbeStatus::kLost)
        return false;
      if (Clock::now() >= deadline) {
        Logger::Warn("scheduler", "event=device_probe_timeout timeout_s=" +
                                      std::to_string(kTimeout.count()));
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

private:
  hipStream_t probe_stream_{};
  void* probe_buffer_{};
  mutable bool probe_pending_{false};
};

class QwenTextRunner final : public HipTextModelRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  QwenTextRunner(std::shared_ptr<const hip::QwenGpuModel> model,
                 std::uint32_t max_context, QwenDraftModels drafts = {},
                 speculative::SpeculativeOptions speculative_options = {},
                 std::string artifact_fingerprint = {},
                 std::string draft_artifact_fingerprint = {})
      : model_(std::move(model)),
        drafts_(std::move(drafts)),
        max_context_(max_context),
        speculative_options_(speculative_options),
        execution_policy_(hip::QwenExecutionPolicy::Production()) {
    // Each session's wide copies need a larger SSM replay ring (ResourceClaim).
    // Narrow the width until the configured sessions fit, rather than refusing
    // a session count the ordinary verifier width fits.
    if (drafts_.dflash != nullptr) {
      auto resource_claim = [&](std::uint32_t rows) {
        copy_rows_ = rows;
        return ResourceClaim();
      };
      for (auto rows = static_cast<std::uint32_t>(
               hip::QwenGpuExecutor::kMaxWideVerificationRows);
           rows > hip::kSsmReplayCapacity; rows /= 2) {
        const auto claim = resource_claim(rows);
        if (claim.state_capacity_bytes.has_value() &&
            claim.per_request_state_bytes.has_value() &&
            claim.temporary_scratch_bytes.has_value() &&
            *claim.per_request_state_bytes + *claim.temporary_scratch_bytes <=
                *claim.state_capacity_bytes) {
          break;
        }
      }
    }
    if (!artifact_fingerprint.empty()) {
      const bool speculative = drafts_.Enabled();
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenCompatibilityIdentity(
              artifact_fingerprint, draft_artifact_fingerprint, max_context_,
              execution_policy_, speculative, speculative_options_,
              drafts_.Kind()),
          .payload_version = kQwenPersistentPayloadVersion,
      };
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool speculative_enabled = drafts_.Enabled();
    return {
        .model_id = model_->GetConfig().model_name,
        .state_abi = std::string(QwenStateAbi(
            speculative_enabled, execution_policy_.UsesFp16AttentionKv(),
            execution_policy_.UsesBf16RecurrentState())),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = !speculative_enabled,
                .incremental_text_is_exact = true,
                .multi_token_decode = speculative_enabled,
                .batched_multi_token_decode =
                    speculative_enabled && MaximumDecodeBatchWidth() > 1,
                .batched_multi_token_decode_max_width =
                    speculative_enabled ? MaximumDecodeBatchWidth() : 0,
                .prefix_reuse = true,
                // Checkpoints on whole NPU-paired calls keep every prefill
                // pass paired instead of ending each segment on a lone chunk.
                .prefill_grid_tokens =
                    model_->NpuFfn() != nullptr ? 8192u : 2048u,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    auto usage = hip::QwenGpuExecutor::EstimateMemoryUsage(
        model_->GetConfig(), max_context_, execution_policy_);
    std::size_t resident_weights = model_->GetResidentBytes();
    if (drafts_.dflash != nullptr) {
      const auto draft = hip::QwenDFlashGpuExecutor::EstimateMemoryUsage(
          *drafts_.dflash, max_context_, MaximumDecodeBatchWidth());
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      resident_weights += drafts_.dflash->GetPackedWeightBytes();
      // A wide copy grows the session's SSM replay ring to every one of its
      // rows (QwenGpuArena::EnsureSsmReplayCapacity).
      if (const auto ring = std::bit_ceil(std::size_t{copy_rows_});
          ring > hip::kSsmReplayCapacity)
        usage.temporary_scratch_bytes +=
            hip::QwenGpuArena::SsmReplayLogBytes(model_->GetConfig(), ring) -
            hip::QwenGpuArena::SsmReplayLogBytes(model_->GetConfig(),
                                                 hip::kSsmReplayCapacity);
    }
    if (drafts_.mtp != nullptr) {
      const auto draft = hip::QwenMtpGpuExecutor::EstimateMemoryUsage(
          *drafts_.mtp, max_context_);
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      resident_weights += drafts_.mtp->GetPackedWeightBytes();
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    // Snapshot buffers are device allocations, but on a unified-memory APU
    // they are carved from the same RAM as every host allocation, and HIP's
    // free figure does not see host pressure. Cap them by the host budget too.
    std::size_t snapshot_capacity = HostSnapshotBudgetBytes();
    std::size_t snapshot_ceiling = HostSnapshotCeilingBytes();
    if (capacity.has_value()) {
      snapshot_capacity = std::min(snapshot_capacity, *capacity);
      snapshot_ceiling = std::min(snapshot_ceiling, *capacity);
    }
    return {
        .resident_weights_bytes = resident_weights,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = usage.request_state_bytes,
        .temporary_scratch_bytes = usage.temporary_scratch_bytes,
        .retained_snapshot_capacity_bytes = snapshot_capacity,
        .retained_snapshot_ceiling_bytes = snapshot_ceiling,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    // Report actual session widths, including C6. Speculation reserves up to
    // eight token rows per session in the coordinator's existing scratch.
    for (std::size_t width = 2; width <= MaximumDecodeBatchWidth(); ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->GetTokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->GetTokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->GetTokenizer().GetVocabSize());
  }

  // llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
  // reasoning at a tool call.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "\n</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->GetTokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->GetTokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return PrepareQwenPrompt(request, model_->GetTokenizer(),
                             model_->VisionEncoder(), max_context_);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return CountQwenPromptTokens(request, model_->GetTokenizer(),
                                 model_->VisionEncoder(), max_context_);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    RequireQwenState(state).executor().ConfigureVision(QwenPrompt(context),
                                                       model_->VisionEncoder());
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->GetTokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<QwenTextRunnerState>(model_, max_context_, drafts_,
                                                 speculative_options_,
                                                 execution_policy_, copy_rows_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& qwen = RequireQwenState(state);
    qwen.PreparePrefixReuse(prefix);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qwen = RequireQwenState(state);
    if (offset != qwen.position()) {
      throw std::logic_error(
          "Qwen prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Qwen prefill has no remaining input");
    }
    max_input_tokens = std::min<std::size_t>(
        max_input_tokens, qwen.executor().GetMaxPromptCall());
    if (max_input_tokens != 0 && offset != 0 &&
        qwen.ResumeGeneratedToken(prompt[offset],
                                  offset + 1 == prompt.size())) {
      return {.consumed_tokens = 1,
              .decode_ready = offset + 1 == prompt.size()};
    }
    if (qwen.speculative()) {
      if (offset == 0) {
        const auto consumed = std::min(max_input_tokens, prompt.size());
        if (consumed == 0) {
          throw std::logic_error(
              "Qwen prefill requires a nonzero token budget");
        }
        qwen.PrimeSpeculative(prompt.first(consumed),
                              consumed == prompt.size());
        return {.consumed_tokens = consumed,
                .decode_ready = consumed == prompt.size()};
      }
      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      if (consumed == 0) {
        throw std::logic_error(
            "Qwen DFlash retained prefix has no suffix to prefill");
      }
      qwen.ExtendSpeculative(prompt.subspan(offset, consumed),
                             offset + consumed == prompt.size());
      return {
          .consumed_tokens = consumed,
          .decode_ready = offset + consumed == prompt.size(),
      };
    }

    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const bool decode_ready = offset + consumed == prompt.size();
    const auto frontier = qwen.executor().ForwardPromptBatch(
        prompt.subspan(offset, consumed), static_cast<std::uint32_t>(offset),
        decode_ready);
    qwen.set_position(offset + consumed);
    if (decode_ready) {
      qwen.set_frontier(frontier);
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = decode_ready,
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    const TextRunnerToken token = qwen.SelectFrontier(sampler);
    auto logprobs =
        sampler.config().logprobs
            ? sampling::CollectLogprobs(qwen.CopyFrontierLogits(), token,
                                        sampler.config().logprobs)
            : std::nullopt;
    if (EndsTurn(qwen, model_->GetTokenizer(), token))
      return {.stop = true,
              .token = token,
              .piece = {},
              .logprobs = std::move(logprobs)};
    // Keep the selected token separate from the argmax frontier: sampled
    // cancellation and prompt snapshot restore must not replace that argmax.
    qwen.set_pending_token(token);
    return {
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& qwen = RequireQwenState(state);
    if (qwen.speculative()) {
      throw std::logic_error(
          "Qwen DFlash decoding requires a multi-token decode step");
    }
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen decode state has no retained frontier");
    }
    const auto frontier = qwen.executor().ForwardToken(
        token, static_cast<std::uint32_t>(qwen.position()));
    qwen.set_position(qwen.position() + 1);
    qwen.set_frontier(frontier);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    if (!qwen.speculative()) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    return qwen.DecodeSpeculative(max_tokens, sampler);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (!drafts_.Enabled() || decodes.size() < 2 ||
        decodes.size() > MaximumDecodeBatchWidth()) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<QwenTextRunnerState*> states;
    std::vector<sampling::SamplerState> samplers;
    std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
    std::vector<std::size_t> indices;
    states.reserve(decodes.size());
    samplers.reserve(decodes.size());
    requests.reserve(decodes.size());
    indices.reserve(decodes.size());
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      const auto& decode = decodes[index];
      auto& state = RequireQwenState(decode.state.get());
      states.push_back(&state);
      auto& sampler = samplers.emplace_back(decode.sampler.get());
      if (state.PrepareSpeculativeDecode(decode.max_tokens, sampler,
                                         steps[index])) {
        requests.push_back(state.VerificationRequest(
            decode.max_tokens - steps[index].selections.size(), sampler));
        indices.push_back(index);
      }
    }
    auto verified = speculative::SpeculativeVerifier::VerifyBatch(requests);
    for (std::size_t item = 0; item < indices.size(); ++item) {
      const std::size_t index = indices[item];
      states[index]->FinishSpeculativeDecode(std::move(verified[item]),
                                             samplers[index], steps[index]);
    }
    for (std::size_t index = 0; index < decodes.size(); ++index)
      decodes[index].sampler.get().SetRngState(samplers[index].rng_state());
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (drafts_.Enabled()) {
      throw std::logic_error(
          "Qwen speculative sessions do not support batch advance");
    }
    if (advances.size() < 2 || advances.size() > 8) {
      throw std::invalid_argument(
          "Qwen batched decode requires two to eight sessions");
    }

    std::vector<hip::QwenGpuBatchItem> items;
    std::vector<QwenTextRunnerState*> states;
    items.reserve(advances.size());
    states.reserve(advances.size());
    for (const auto& advance : advances) {
      auto& qwen = RequireQwenState(advance.state.get());
      if (!qwen.frontier().has_value()) {
        throw std::logic_error("Qwen batched state has no retained frontier");
      }
      states.push_back(&qwen);
      items.push_back({
          .executor = &qwen.executor(),
          .token_id = advance.token,
          .position = static_cast<std::uint32_t>(qwen.position()),
      });
    }

    const auto frontiers = hip::QwenGpuExecutor::ForwardTokenBatch(items);
    if (frontiers.size() != states.size()) {
      throw std::runtime_error(
          "Qwen batched decode returned an invalid frontier count");
    }
    for (std::size_t index = 0; index < states.size(); ++index) {
      states[index]->set_position(states[index]->position() + 1);
      states[index]->set_frontier(frontiers[index]);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).position();
  }
  void PrepareCancellation(TextRunnerState& state) const override {
    RequireQwenState(state).PrepareCancellation();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).SnapshotPayloadBytes();
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& qwen = RequireQwenState(state);
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen state has no exact frontier to snapshot");
    }
    return std::make_unique<QwenTextRunnerSnapshot>(
        model_,
        qwen.executor().SaveSnapshot(
            static_cast<std::uint32_t>(qwen.position())),
        qwen.position(), qwen.frontier(), qwen.CopyFrontierLogits(),
        qwen.pending_tokens(), qwen.SaveVerifierSnapshot());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* qwen_snapshot =
        dynamic_cast<const QwenTextRunnerSnapshot*>(&snapshot);
    if (qwen_snapshot == nullptr ||
        qwen_snapshot->model.get() != model_.get() ||
        qwen_snapshot->snapshot == nullptr ||
        !qwen_snapshot->frontier.has_value()) {
      throw std::invalid_argument(
          "Qwen snapshot does not belong to this model");
    }
    auto& restored = RequireQwenState(state);
    if (restored.speculative() !=
        (qwen_snapshot->verifier_snapshot != nullptr)) {
      throw std::invalid_argument(
          "Qwen snapshot speculative mode does not match the destination");
    }
    restored.executor().RestoreSnapshot(*qwen_snapshot->snapshot);
    restored.set_position(qwen_snapshot->position);
    restored.set_frontier(*qwen_snapshot->frontier);
    restored.RestoreFrontierLogits(qwen_snapshot->frontier_logits);
    restored.RestorePendingTokens(qwen_snapshot->pending_tokens);
    if (qwen_snapshot->verifier_snapshot != nullptr) {
      restored.RestoreVerifierSnapshot(*qwen_snapshot->verifier_snapshot);
    }
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* qwen_snapshot =
        dynamic_cast<const QwenTextRunnerSnapshot*>(&snapshot);
    const bool speculative = drafts_.Enabled();
    if (qwen_snapshot == nullptr ||
        qwen_snapshot->model.get() != model_.get() ||
        qwen_snapshot->snapshot == nullptr ||
        !qwen_snapshot->frontier.has_value() ||
        (qwen_snapshot->verifier_snapshot != nullptr) != speculative ||
        qwen_snapshot->position != qwen_snapshot->snapshot->ValidContext() ||
        qwen_snapshot->pending_tokens.size() > kQwenMaxResumeTokens ||
        qwen_snapshot->frontier_logits.size() !=
            model_->GetConfig().vocab_size) {
      throw std::invalid_argument(
          "Qwen persistent snapshot does not belong to this runner");
    }
    const std::size_t logits_bytes = CheckedPersistentAdd(
        0, qwen_snapshot->frontier_logits.size() * sizeof(float));
    const std::size_t verifier_payload_bytes =
        qwen_snapshot->verifier_snapshot != nullptr
            ? qwen_snapshot->verifier_snapshot->PersistentPayloadBytes()
            : 0;
    return CheckedPersistentAdd(
        CheckedPersistentAdd(
            CheckedPersistentAdd(
                kQwenPersistentSnapshotHeaderBytes,
                qwen_snapshot->snapshot->CompactPayloadBytes()),
            logits_bytes),
        verifier_payload_bytes);
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* qwen_snapshot =
        dynamic_cast<const QwenTextRunnerSnapshot*>(&snapshot);
    const std::size_t expected_bytes = PersistentSnapshotPayloadBytes(snapshot);
    if (qwen_snapshot == nullptr || destination.size() != expected_bytes) {
      throw std::invalid_argument(
          "Qwen persistent snapshot destination size is invalid");
    }
    const std::size_t gpu_payload_bytes =
        qwen_snapshot->snapshot->CompactPayloadBytes();
    const std::size_t logits_bytes =
        qwen_snapshot->frontier_logits.size() * sizeof(float);
    const std::size_t verifier_payload_bytes =
        qwen_snapshot->verifier_snapshot != nullptr
            ? qwen_snapshot->verifier_snapshot->PersistentPayloadBytes()
            : 0;
    // Preserve zeroed reserved fields and unused pending-token slots without
    // clearing the large payload that the serializers below overwrite.
    std::fill_n(destination.begin(), kQwenPersistentSnapshotHeaderBytes,
                std::uint8_t{0});
    std::copy(kQwenPersistentSnapshotMagic.begin(),
              kQwenPersistentSnapshotMagic.end(), destination.begin());
    PutLittleEndian<std::uint32_t>(destination, 8,
                                   kQwenPersistentPayloadVersion);
    PutLittleEndian<std::uint32_t>(
        destination, 12,
        static_cast<std::uint32_t>(kQwenPersistentSnapshotHeaderBytes));
    PutLittleEndian<std::uint64_t>(
        destination, 16, static_cast<std::uint64_t>(qwen_snapshot->position));
    PutLittleEndian<std::uint32_t>(destination, 24, *qwen_snapshot->frontier);
    PutLittleEndian<std::uint32_t>(destination, 28,
                                   (qwen_snapshot->verifier_snapshot != nullptr
                                        ? kQwenPersistentSpeculativeFlag
                                        : 0U) |
                                       (!qwen_snapshot->pending_tokens.empty()
                                            ? kQwenPersistentPendingTokenFlag
                                            : 0U));
    PutLittleEndian<std::uint64_t>(
        destination, 32,
        static_cast<std::uint64_t>(qwen_snapshot->frontier_logits.size()));
    PutLittleEndian<std::uint64_t>(
        destination, 40, static_cast<std::uint64_t>(gpu_payload_bytes));
    PutLittleEndian<std::uint64_t>(destination, 48,
                                   static_cast<std::uint64_t>(expected_bytes));
    PutLittleEndian<std::uint64_t>(
        destination, 56, static_cast<std::uint64_t>(verifier_payload_bytes));
    PutLittleEndian<std::uint32_t>(
        destination, 64,
        static_cast<std::uint32_t>(qwen_snapshot->pending_tokens.size()));
    for (std::size_t i = 0; i < qwen_snapshot->pending_tokens.size(); ++i)
      PutLittleEndian<std::uint32_t>(destination,
                                     72 + i * sizeof(std::uint32_t),
                                     qwen_snapshot->pending_tokens[i]);
    const std::size_t gpu_offset = kQwenPersistentSnapshotHeaderBytes;
    const std::size_t logits_offset =
        CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
    const std::size_t verifier_offset =
        CheckedPersistentAdd(logits_offset, logits_bytes);
    const std::size_t written = qwen_snapshot->snapshot->SerializeCompact(
        destination.subspan(gpu_offset, gpu_payload_bytes));
    if (written != gpu_payload_bytes) {
      throw std::runtime_error(
          "Qwen compact snapshot serializer returned the wrong byte count");
    }
    std::memcpy(destination.data() + logits_offset,
                qwen_snapshot->frontier_logits.data(), logits_bytes);
    if (qwen_snapshot->verifier_snapshot != nullptr) {
      const std::size_t verifier_written =
          qwen_snapshot->verifier_snapshot->SerializePersistent(
              destination.subspan(verifier_offset, verifier_payload_bytes));
      if (verifier_written != verifier_payload_bytes) {
        throw std::runtime_error(
            "Qwen verifier serializer returned the wrong byte count");
      }
    }
    return destination.size();
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireQwenState(state);
    if (payload.size() < kQwenPersistentSnapshotHeaderBytes ||
        !std::equal(kQwenPersistentSnapshotMagic.begin(),
                    kQwenPersistentSnapshotMagic.end(), payload.begin()) ||
        GetLittleEndian<std::uint32_t>(payload, 8) !=
            kQwenPersistentPayloadVersion ||
        GetLittleEndian<std::uint32_t>(payload, 12) !=
            kQwenPersistentSnapshotHeaderBytes) {
      throw std::invalid_argument("Qwen persistent snapshot header is invalid");
    }
    const std::size_t position =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 16));
    const TextRunnerToken frontier =
        GetLittleEndian<std::uint32_t>(payload, 24);
    const std::uint32_t flags = GetLittleEndian<std::uint32_t>(payload, 28);
    const std::size_t logits_count =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 32));
    const std::size_t gpu_payload_bytes =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
    const std::size_t total_bytes =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 48));
    const std::size_t verifier_payload_bytes =
        PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 56));
    const bool speculative = (flags & kQwenPersistentSpeculativeFlag) != 0;
    const bool has_pending_token =
        (flags & kQwenPersistentPendingTokenFlag) != 0;
    const std::uint32_t pending_count =
        GetLittleEndian<std::uint32_t>(payload, 64);
    if (position == 0 || position > max_context_ ||
        position > std::numeric_limits<std::uint32_t>::max() ||
        (flags & ~(kQwenPersistentSpeculativeFlag |
                   kQwenPersistentPendingTokenFlag)) != 0 ||
        has_pending_token != (pending_count != 0) ||
        pending_count > kQwenMaxResumeTokens ||
        GetLittleEndian<std::uint32_t>(payload, 68) != 0 ||
        GetLittleEndian<std::uint32_t>(payload, 108) != 0 ||
        speculative != restored.speculative() ||
        frontier >= model_->GetConfig().vocab_size ||
        logits_count != model_->GetConfig().vocab_size ||
        logits_count >
            std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        gpu_payload_bytes == 0 ||
        speculative != (verifier_payload_bytes != 0) ||
        total_bytes != payload.size()) {
      throw std::invalid_argument(
          "Qwen persistent snapshot metadata is invalid");
    }
    std::vector<TextRunnerToken> pending_tokens;
    for (std::size_t i = 0; i < kQwenMaxResumeTokens; ++i) {
      const auto token = GetLittleEndian<std::uint32_t>(
          payload, 72 + i * sizeof(std::uint32_t));
      if (i < pending_count) {
        if (token >= model_->GetConfig().vocab_size)
          throw std::invalid_argument("Qwen snapshot pending token is invalid");
        pending_tokens.push_back(token);
      } else if (token != 0) {
        throw std::invalid_argument(
            "Qwen snapshot has nonzero reserved tokens");
      }
    }
    const std::size_t logits_bytes = logits_count * sizeof(float);
    const std::size_t gpu_offset = kQwenPersistentSnapshotHeaderBytes;
    const std::size_t logits_offset =
        CheckedPersistentAdd(gpu_offset, gpu_payload_bytes);
    const std::size_t verifier_offset =
        CheckedPersistentAdd(logits_offset, logits_bytes);
    if (CheckedPersistentAdd(verifier_offset, verifier_payload_bytes) !=
        payload.size()) {
      throw std::invalid_argument(
          "Qwen persistent snapshot payload size is invalid");
    }

    std::vector<float> frontier_logits(logits_count);
    std::memcpy(frontier_logits.data(), payload.data() + logits_offset,
                logits_bytes);
    restored.executor().RestoreCompactSnapshot(
        payload.subspan(gpu_offset, gpu_payload_bytes),
        static_cast<std::uint32_t>(position));
    if (speculative) {
      restored.RestoreVerifierPersistentSnapshot(
          payload.subspan(verifier_offset, verifier_payload_bytes));
    }
    restored.set_position(position);
    restored.set_frontier(frontier);
    restored.RestoreFrontierLogits(std::move(frontier_logits));
    restored.RestorePendingTokens(pending_tokens);
  }

private:
  [[nodiscard]] std::size_t MaximumDecodeBatchWidth() const noexcept {
    const std::size_t rows_per_session = drafts_.Enabled() ? 8 : 1;
    return std::clamp<std::size_t>(max_context_ / rows_per_session, 1, 8);
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  QwenDraftModels drafts_;
  /// Rows a lookup copy of a request decoding alone may verify (DFlash).
  mutable std::uint32_t copy_rows_{static_cast<std::uint32_t>(
      hip::QwenGpuExecutor::kMaxWideVerificationRows)};
  std::uint32_t max_context_;
  speculative::SpeculativeOptions speculative_options_;
  hip::QwenExecutionPolicy execution_policy_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

std::vector<TextRunnerToken> DeepSeekRunnerTokens(std::span<const int> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const int token : tokens) {
    if (token < 0) {
      throw std::invalid_argument("DeepSeek token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(token));
  }
  return converted;
}

std::vector<int> DeepSeekEngineTokens(std::span<const TextRunnerToken> tokens) {
  std::vector<int> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    converted.push_back(static_cast<int>(token));
  }
  return converted;
}

std::string_view ChatRoleName(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
      return "system";
    case tokenization::ChatRole::kDeveloper:
      return "developer";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
    case tokenization::ChatRole::kUser:
      return "user";
  }
  return "user";
}

class DeepSeekTextRunnerState final : public TextRunnerState {
public:
  DeepSeekTextRunnerState(
      const std::shared_ptr<models::deepseek_v4_flash::Model>& model,
      std::uint32_t max_context, bool use_dspark) {
    std::string error;
    session_ = model->CreateSession(
        use_dspark ? gufo::core::SessionMode::kSpeculative
                   : gufo::core::SessionMode::kAutoregressive,
        max_context, &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create DeepSeek session: " + error);
    }
  }

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    session_->SetCancellationCheck(is_cancelled);
  }

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    session_->Invalidate();
    position_ = 0;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    const std::uint64_t bytes = session_->PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      return {};
    }
    return {
        .per_request_state_bytes = static_cast<std::size_t>(bytes),
        .temporary_scratch_bytes = std::nullopt,
    };
  }

  [[nodiscard]] models::deepseek_v4_flash::Session& session() const {
    return *session_;
  }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<models::deepseek_v4_flash::Session> session_;
  std::size_t position_{0};
};

class DeepSeekTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  DeepSeekTextRunnerSnapshot(
      std::shared_ptr<models::deepseek_v4_flash::Model> model,
      std::unique_ptr<models::deepseek_v4_flash::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    if (snapshot == nullptr ||
        snapshot->SizeBytes() > static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
      return 0;
    }
    return static_cast<std::size_t>(snapshot->SizeBytes());
  }

  std::shared_ptr<models::deepseek_v4_flash::Model> model;
  std::unique_ptr<models::deepseek_v4_flash::SessionSnapshot> snapshot;
  std::size_t position;
};

DeepSeekTextRunnerState& RequireDeepSeekState(TextRunnerState& state) {
  auto* deepseek = dynamic_cast<DeepSeekTextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

const DeepSeekTextRunnerState& RequireDeepSeekState(
    const TextRunnerState& state) {
  const auto* deepseek = dynamic_cast<const DeepSeekTextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

class DeepSeekTextRunner final : public HipTextModelRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kDeepSeek;
  }
  DeepSeekTextRunner(std::shared_ptr<models::deepseek_v4_flash::Model> model,
                     std::uint32_t max_context, bool use_dspark,
                     std::uint32_t max_draft_tokens,
                     std::string artifact_fingerprint = {},
                     std::string support_fingerprint = {})
      : model_(std::move(model)),
        max_context_(max_context),
        use_dspark_(use_dspark),
        max_draft_tokens_(std::max(max_draft_tokens, 1u)) {
    if (!artifact_fingerprint.empty()) {
      if (use_dspark_ && !IsSha256Hex(support_fingerprint)) {
        throw std::invalid_argument(
            "DSpark disk cache requires a support SHA-256 fingerprint");
      }
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = DeepSeekCompatibilityIdentity(
              artifact_fingerprint,
              use_dspark_ ? support_fingerprint : std::string{}, max_context_,
              max_draft_tokens_),
          .payload_version = DS4_SESSION_PAYLOAD_VERSION,
      };
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool dspark = use_dspark_;
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kDeepSeekStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = dspark,
                .batched_multi_token_decode = dspark,
                .batched_multi_token_decode_max_width = 8u,
                .prefix_reuse = true,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              model_->DecodeToken(static_cast<int>(id)),
              model_->IsStopToken(static_cast<int>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->VocabSize());
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return DeepSeekRunnerTokens(model_->Tokenize(text));
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    return DeepSeekRunnerTokens(model_->Tokenize(text, true));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<models::deepseek_v4_flash::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      models::deepseek_v4_flash::ChatMessage converted{
          .role = std::string(ChatRoleName(message.role)),
          .content = message.content + message.framing_suffix,
          .reasoning_content = message.thought,
          .tool_calls = {},
          .tool_call_id = message.tool_call_id,
      };
      converted.tool_calls.reserve(message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        models::deepseek_v4_flash::ChatMessage::ToolCall converted_call{
            .name = call.name,
            .arguments = {},
            .id = call.id,
        };
        converted_call.arguments.reserve(call.arguments.size());
        for (const auto& argument : call.arguments) {
          converted_call.arguments.push_back({
              .name = argument.name,
              .value = argument.value,
              .is_string = argument.is_string,
          });
        }
        converted.tool_calls.push_back(std::move(converted_call));
      }
      messages.push_back(std::move(converted));
    }

    std::vector<models::deepseek_v4_flash::ChatTool> tools;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      tools.reserve(request.tools.size());
      for (const auto& tool : request.tools) {
        tools.push_back({
            .name = tool.name,
            .description = tool.description,
            .parameters_json = tool.parameters_json,
            .definition_json =
                tool.definition_json.empty()
                    ? std::string{}
                    : json::parse(tool.definition_json)["function"].dump(),
        });
      }
    }
    auto options = models::deepseek_v4_flash::ResolveDeepSeekChatOptions(
        request.reasoning);
    options.tools_present =
        !request.tools.empty() &&
        request.tool_choice != ChatRequest::ToolChoice::kNone;
    options.require_tool_call =
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
    auto tokens =
        DeepSeekRunnerTokens(model_->EncodeChat(messages, tools, options));
    if (tokens.empty()) {
      return std::nullopt;
    }
    return tokens;
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return models::deepseek_v4_flash::ResolveDeepSeekChatOptions(
               request.reasoning)
                   .enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto prepared = TextModelRunner::PreparePrompt(request);
    if (prepared) {
      // DeepSeek joins adjacent user/tool messages into one user block.
      // A new user turn after a discarded assistant can therefore also change
      // the final BPE token before the generation suffix (e.g. ">\n\n").
      // Find the exact stable frontier using the renderer/tokenizer instead
      // of assuming the suffix alone is the only changed part of the prompt.
      auto continuation = request;
      continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
      const auto continued = RenderAndTokenize(continuation);
      if (continued) {
        prepared->cache_prefix_tokens = static_cast<std::size_t>(
            std::mismatch(prepared->tokens.begin(), prepared->tokens.end(),
                          continued->begin(), continued->end())
                .first -
            prepared->tokens.begin());
      }
    }
    return prepared;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      text += model_->DecodeToken(static_cast<int>(token));
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<DeepSeekTextRunnerState>(model_, max_context_,
                                                     use_dspark_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() != prefix.size()) {
      throw std::logic_error(
          "DeepSeek reused prefix does not match checkpoint");
    }
    deepseek.session().BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (offset != deepseek.position()) {
      throw std::logic_error(
          "DeepSeek prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("DeepSeek prefill has no remaining input");
    }

    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                               deepseek.session().PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = DeepSeekEngineTokens(prompt.first(next_position));
    std::string error;
    if (!deepseek.session().Sync(prefix, &error)) {
      throw std::runtime_error("DeepSeek prefill failed: " + error);
    }
    deepseek.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return {.stop = true, .piece = {}};
    // A sampled DSpark cycle may have drawn the next token already.
    int token = deepseek.session().TakePendingDsparkToken();
    std::vector<float> logits;
    if (token < 0 || sampler.config().logprobs) {
      std::string error;
      logits = deepseek.session().CopyLogits(&error);
      if (logits.empty()) {
        throw std::runtime_error("DeepSeek token selection failed: " + error);
      }
      if (token < 0)
        token = static_cast<int>(sampler.Sample(logits));
    }
    const bool stop = deepseek.stop_at_eos() && model_->IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    auto& deepseek = RequireDeepSeekState(state);
    std::string error;
    if (!deepseek.session().Evaluate(static_cast<int>(token), &error)) {
      throw std::runtime_error("DeepSeek decode failed: " + error);
    }
    deepseek.set_position(deepseek.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return TextDecodeSelection{.stop = true, .piece = {}};
    std::string error;
    const auto logits = deepseek.session().CopyLogits(&error);
    if (logits.empty())
      throw std::runtime_error("DeepSeek token preview failed: " + error);
    const auto token = sampler.Sample(logits);
    return TextDecodeSelection{
        .stop = deepseek.stop_at_eos() &&
                model_->IsStopToken(static_cast<int>(token)),
        .token = token,
        .piece = model_->DecodeToken(static_cast<int>(token)),
        .logprobs =
            sampling::CollectLogprobs(logits, token, sampler.config().logprobs),
    };
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_dspark_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "DeepSeek DSpark decode budget must be at least one token");
    }

    auto& deepseek = RequireDeepSeekState(state);
    if (deepseek.position() >= max_context_)
      return {.selections = {}, .stop = true};
    const auto stats_before = deepseek.session().DsparkStatistics();
    std::optional<models::deepseek_v4_flash::DsparkSamplerBridge> bridge;
    if (!sampler.config().can_use_unmodified_argmax() ||
        sampler.config().logprobs) {
      bridge.emplace(sampler);
    }
    std::vector<int> emitted;
    std::string error;
    if (!deepseek.session().DsparkStep(
            max_tokens, max_draft_tokens_, &emitted, &error,
            bridge ? bridge->hook() : nullptr, deepseek.stop_at_eos())) {
      throw std::runtime_error("DeepSeek DSpark decode failed: " + error);
    }
    if (emitted.empty()) {
      throw std::runtime_error("DeepSeek DSpark decode produced no tokens");
    }
    if (bridge) {
      sampler.SetRngState(bridge->rng_state());
    }

    TextDecodeStep step;
    deepseek.set_position(deepseek.session().Position());
    step.selections.reserve(emitted.size());
    for (const int token : emitted) {
      auto logprobs =
          sampler.config().logprobs
              ? std::optional(bridge->logprobs().at(step.selections.size()))
              : std::nullopt;
      if (deepseek.stop_at_eos() && model_->IsStopToken(token)) {
        step.terminal_logprobs = std::move(logprobs);
        step.stop = true;
        break;
      }
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->DecodeToken(token),
          .logprobs = std::move(logprobs),
      });
    }
    const auto stats_after = deepseek.session().DsparkStatistics();
    step.draft_rounds = stats_after.steps - stats_before.steps;
    step.draft_tokens =
        stats_after.support_drafted - stats_before.support_drafted;
    step.draft_accepted_tokens =
        stats_after.support_accepted - stats_before.support_accepted;
    return step;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (!use_dspark_ || decodes.size() < 2 || decodes.size() > 8) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    if (std::any_of(decodes.begin(), decodes.end(), [&](const auto& item) {
          return RequireDeepSeekState(item.state.get()).position() >=
                 max_context_;
        })) {
      std::vector<TextRunnerDecode> active;
      std::vector<std::size_t> active_indices;
      std::vector<TextDecodeStep> steps(decodes.size());
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        if (RequireDeepSeekState(decodes[i].state.get()).position() >=
            max_context_) {
          steps[i].stop = true;
        } else {
          active.push_back(decodes[i]);
          active_indices.push_back(i);
        }
      }
      if (!active.empty()) {
        auto active_steps = DecodeBatch(active);
        for (std::size_t i = 0; i < active.size(); ++i)
          steps[active_indices[i]] = std::move(active_steps[i]);
      }
      return steps;
    }
    // Greedy and sampled requests share one DSpark cohort; the runtime keeps
    // the greedy verifier for items without a sampler.
    std::array<models::deepseek_v4_flash::SessionDsparkBatchItem, 8> items{};
    std::array<DeepSeekTextRunnerState*, 8> states{};
    std::array<models::deepseek_v4_flash::Session::DsparkStats, 8>
        stats_before{};
    std::array<std::vector<int>, 8> emitted{};
    std::array<std::optional<models::deepseek_v4_flash::DsparkSamplerBridge>, 8>
        bridges{};
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      auto& deepseek = RequireDeepSeekState(decodes[index].state.get());
      states[index] = &deepseek;
      stats_before[index] = deepseek.session().DsparkStatistics();
      auto& sampler = decodes[index].sampler.get();
      if (!sampler.config().can_use_unmodified_argmax() ||
          sampler.config().logprobs) {
        bridges[index].emplace(sampler);
      }
      items[index] = {
          .session = &deepseek.session(),
          .max_tokens = decodes[index].max_tokens,
          .max_draft_tokens = max_draft_tokens_,
          .emitted = &emitted[index],
          .sampler = bridges[index] ? bridges[index]->hook() : nullptr,
          .stop_at_eos = states[index]->stop_at_eos(),
      };
    }

    std::string error;
    bool interrupted = false;
    if (!model_->DsparkStepBatch(
            std::span<const models::deepseek_v4_flash::SessionDsparkBatchItem>(
                items.data(), decodes.size()),
            &error, &interrupted)) {
      // Cancellation is rejected before sampling or device-state mutation.
      // Isolate the cancelled row rather than failing every client in its
      // batch. Ordinary cycles retain the shared physical batch.
      if (interrupted)
        return TextModelRunner::DecodeBatch(decodes);
      throw std::runtime_error("DeepSeek DSpark batch decode failed: " + error);
    }

    std::vector<TextDecodeStep> steps(decodes.size());
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      if (emitted[index].empty()) {
        throw std::runtime_error("DeepSeek DSpark batch produced no tokens");
      }
      if (bridges[index]) {
        decodes[index].sampler.get().SetRngState(bridges[index]->rng_state());
      }
      auto& step = steps[index];
      step.execution_plan = {
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = decodes.size(),
      };
      states[index]->set_position(states[index]->session().Position());
      step.selections.reserve(emitted[index].size());
      for (const int token : emitted[index]) {
        auto logprobs = decodes[index].sampler.get().config().logprobs
                            ? std::optional(bridges[index]->logprobs().at(
                                  step.selections.size()))
                            : std::nullopt;
        if (states[index]->stop_at_eos() && model_->IsStopToken(token)) {
          step.terminal_logprobs = std::move(logprobs);
          step.stop = true;
          break;
        }
        step.selections.push_back({
            .stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = model_->DecodeToken(token),
            .logprobs = std::move(logprobs),
        });
      }
      const auto stats_after = states[index]->session().DsparkStatistics();
      step.draft_rounds = stats_after.steps - stats_before[index].steps;
      step.draft_tokens =
          stats_after.support_drafted - stats_before[index].support_drafted;
      step.draft_accepted_tokens =
          stats_after.support_accepted - stats_before[index].support_accepted;
    }
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 || advances.size() > 8) {
      throw std::invalid_argument(
          "DeepSeek batched decode requires two to eight sessions");
    }

    std::array<models::deepseek_v4_flash::SessionBatchItem, 8> items{};
    std::array<DeepSeekTextRunnerState*, 8> states{};
    std::size_t item_count = 0;
    for (const auto& advance : advances) {
      if (advance.token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      auto& deepseek = RequireDeepSeekState(advance.state.get());
      states[item_count] = &deepseek;
      items[item_count] = {
          .session = &deepseek.session(),
          .token = static_cast<int>(advance.token),
      };
      ++item_count;
    }

    std::string error;
    bool interrupted = false;
    if (!model_->EvaluateBatch(
            std::span<const models::deepseek_v4_flash::SessionBatchItem>(
                items.data(), item_count),
            &error, &interrupted)) {
      if (interrupted) {
        TextModelRunner::AdvanceBatch(advances);
        return;
      }
      throw std::runtime_error("DeepSeek batch decode failed: " + error);
    }
    for (std::size_t index = 0; index < item_count; ++index) {
      states[index]->set_position(states[index]->position() + 1);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireDeepSeekState(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& session = RequireDeepSeekState(state).session();
    if (use_dspark_ && session.DsparkStatistics().context_tokens !=
                           static_cast<uint32_t>(session.Position())) {
      throw std::runtime_error("DSpark prefix lacks complete support state");
    }
    const std::uint64_t bytes = session.PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("DeepSeek snapshot size is unavailable");
    }
    return static_cast<std::size_t>(bytes);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& deepseek = RequireDeepSeekState(state);
    std::string error;
    auto snapshot = deepseek.session().SaveSnapshot(&error);
    if (snapshot == nullptr) {
      throw std::runtime_error("DeepSeek snapshot failed: " + error);
    }
    return std::make_unique<DeepSeekTextRunnerSnapshot>(
        model_, std::move(snapshot), deepseek.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeekTextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "DeepSeek snapshot does not belong to this model");
    }
    auto& restored = RequireDeepSeekState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*deepseek_snapshot->snapshot,
                                            &error)) {
      throw std::runtime_error("DeepSeek snapshot restore failed: " + error);
    }
    restored.set_position(deepseek_snapshot->position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeekTextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "DeepSeek persistent snapshot does not belong to this model");
    }
    return deepseek_snapshot->PayloadBytes();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeekTextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr ||
        destination.size() != deepseek_snapshot->PayloadBytes() ||
        !deepseek_snapshot->snapshot->CopyTo(destination)) {
      throw std::invalid_argument(
          "DeepSeek persistent snapshot serialization failed");
    }
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    (void)PersistentSnapshotPayloadBytes(snapshot);
    sink(dynamic_cast<const DeepSeekTextRunnerSnapshot&>(snapshot)
             .snapshot->bytes());
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireDeepSeekState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      throw std::runtime_error("DeepSeek persistent snapshot restore failed: " +
                               error);
    }
    const int position = restored.session().Position();
    if (position <= 0 || static_cast<std::uint64_t>(position) > max_context_) {
      restored.session().Invalidate();
      throw std::runtime_error(
          "DeepSeek persistent snapshot restored an invalid position");
    }
    restored.set_position(static_cast<std::size_t>(position));
  }

private:
  std::shared_ptr<models::deepseek_v4_flash::Model> model_;
  std::uint32_t max_context_;
  bool use_dspark_;
  std::uint32_t max_draft_tokens_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

/// Derives the content identity that keys persistent continuations for one
/// GGUF artifact. Full digests are cached by the open file metadata.
bool FingerprintArtifact(std::string_view label, const core::GgufReader& reader,
                         std::string* fingerprint, std::string* error) {
  const auto start = std::chrono::steady_clock::now();
  Logger::Info("loader", "event=load_phase phase=artifact_identity model=" +
                             std::string(label));
  try {
    *fingerprint = core::GgufIdentityHex(reader);
  } catch (const std::exception& exception) {
    SetError(error, std::string("Failed to fingerprint ") + std::string(label) +
                        " GGUF: " + exception.what());
    return false;
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  std::ostringstream message;
  message << "Fingerprinted " << label << " artifact ("
          << core::kGgufIdentityScheme << ", " << reader.GetTensorCount()
          << " tensors) in " << std::fixed << std::setprecision(0) << elapsed_ms
          << " ms";
  Logger::Info("engine", message.str());
  return true;
}

bool FingerprintArtifactFile(std::string_view label,
                             const std::filesystem::path& path,
                             std::string* fingerprint, std::string* error) {
  std::string open_error;
  const auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (reader == nullptr) {
    SetError(error, std::string("Failed to open ") + std::string(label) +
                        " GGUF for fingerprinting: " + open_error);
    return false;
  }
  return FingerprintArtifact(label, *reader, fingerprint, error);
}

#endif

#if defined(ENGINE_ENABLE_HIP)
// Each Flash-Next request owns its recurrent/KV state and snapshots. Target
// projections share batches; sampling and rollback remain request-local.
constexpr std::string_view kQwenFlashNextStateAbi =
    "qwen38-flash-next-rocm-session-v1";

using QwenFlashNextModel = models::qwen38_flash_next::Model;
using QwenFlashNextSession = models::qwen38_flash_next::Session;

std::vector<std::int32_t> QwenFlashNextEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class QwenFlashNextTextRunnerState final : public TextRunnerState {
public:
  QwenFlashNextTextRunnerState(const std::shared_ptr<QwenFlashNextModel>& model,
                               std::uint32_t max_context, bool use_mtp) {
    std::string error;
    session_ =
        model->CreateSession(use_mtp ? gufo::core::SessionMode::kSpeculative
                                     : gufo::core::SessionMode::kAutoregressive,
                             max_context, &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Qwen3.8-Flash-Next session: " +
                               error);
    }
  }

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    session_->Reset();
    position_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] QwenFlashNextSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<QwenFlashNextSession> session_;
  std::size_t position_{0};
};

class QwenFlashNextTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  QwenFlashNextTextRunnerSnapshot(
      std::shared_ptr<QwenFlashNextModel> model,
      std::unique_ptr<models::qwen38_flash_next::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    if (snapshot == nullptr ||
        snapshot->SizeBytes() > static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
      return 0;
    }
    return static_cast<std::size_t>(snapshot->SizeBytes());
  }

  [[nodiscard]] bool PrefersState(
      const ContinuationState& state) const noexcept override {
    const auto* flash =
        dynamic_cast<const QwenFlashNextTextRunnerState*>(&state);
    return snapshot && flash && flash->session().OwnsSnapshot(*snapshot);
  }

  std::shared_ptr<QwenFlashNextModel> model;
  std::unique_ptr<models::qwen38_flash_next::SessionSnapshot> snapshot;
  std::size_t position;
};

QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    TextRunnerState& state) {
  auto* qfn = dynamic_cast<QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

const QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    const TextRunnerState& state) {
  const auto* qfn = dynamic_cast<const QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

class QwenFlashNextTextRunner final : public HipTextModelRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  QwenFlashNextTextRunner(std::shared_ptr<QwenFlashNextModel> model,
                          std::uint32_t max_context, bool use_mtp,
                          std::uint32_t max_draft_tokens,
                          std::string artifact_fingerprint = {},
                          std::string mtp_fingerprint = {})
      : model_(std::move(model)),
        max_context_(max_context),
        use_mtp_(use_mtp),
        max_draft_tokens_(max_draft_tokens) {
    if (!artifact_fingerprint.empty()) {
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenFlashNextCompatibilityIdentity(
              artifact_fingerprint, use_mtp_ ? mtp_fingerprint : std::string{},
              use_mtp_, max_context_, max_draft_tokens_,
              model_->DecodeConcurrency()),
          .payload_version =
              models::qwen38_flash_next::Session::kSnapshotPayloadVersion,
      };
    }
    Warmup();
  }

  /// Runs one throwaway prefill of more than a full chunk plus a few decode
  /// steps on a short-lived session, so the first real request does not pay
  /// for lazy kernel, scratch and NPU start-up. GUFO_WARMUP=0 skips it.
  void Warmup() const {
    const char* disabled = std::getenv("GUFO_WARMUP");
    if (disabled != nullptr && disabled[0] == '0')
      return;
    try {
      constexpr std::size_t kTail = 4096;
      const std::size_t room = max_context_ > 128 ? max_context_ - 128 : 0;
      const std::size_t length =
          std::min<std::size_t>(model_->PrefillCapacity() + kTail, room);
      if (length < kTail)
        return;
      const auto started = std::chrono::steady_clock::now();
      std::string error;
      auto session = model_->CreateSession(
          use_mtp_ ? gufo::core::SessionMode::kSpeculative
                   : gufo::core::SessionMode::kAutoregressive,
          static_cast<std::uint32_t>(length + 64), &error);
      if (session == nullptr) {
        Logger::Warn("loader", "event=warmup_skipped reason=" + error);
        return;
      }
      const auto unit = model_->Tokenize(
          "The quick brown fox jumps over the lazy dog while the engine warms "
          "its kernels. ");
      if (unit.empty())
        return;
      std::vector<std::int32_t> prompt;
      prompt.reserve(length);
      for (std::size_t i = 0; i < length; ++i)
        prompt.push_back(unit[i % unit.size()]);
      if (!session->Sync(prompt, &error)) {
        Logger::Warn("loader", "event=warmup_failed reason=" + error);
        return;
      }
      sampling::SamplerState sampler;
      for (int step = 0; step < 4; ++step) {
        QwenFlashNextSession::DecodeResult decoded;
        if (!session->DecodeStep(use_mtp_ ? max_draft_tokens_ + 1 : 1, sampler,
                                 &decoded, &error, false))
          break;
      }
      const auto elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
      Logger::Info("loader",
                   "event=warmup_completed tokens=" + std::to_string(length) +
                       " elapsed_s=" + std::to_string(elapsed));
    } catch (const std::exception& failure) {
      Logger::Warn("loader",
                   std::string("event=warmup_failed reason=") + failure.what());
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kQwenFlashNextStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = use_mtp_,
                .batched_multi_token_decode_max_width = use_mtp_ ? 8u : 0u,
                .prefix_reuse = true,
                .in_pass_checkpoint = true,
                .prefill_grid_tokens = std::min<std::size_t>(
                    model_->PrefillCapacity(), kFlashNextGridTokens),
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      const auto deferred = model_->DeferredScratchBytes();
      capacity = free_bytes > deferred ? free_bytes - deferred : 0;
    }
    // Admission charges complete snapshot payloads. Flash-Next can retain
    // mutable state and protected K/V rows in private device storage.
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(
            use_mtp_ ? gufo::core::SessionMode::kSpeculative
                     : gufo::core::SessionMode::kAutoregressive,
            max_context_),
        // Runtime scratch is shared and already allocated at model load;
        // reserve its remaining lazy buffers once from aggregate capacity.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->tokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->tokenizer().GetVocabSize());
  }

  // llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
  // reasoning at a tool call.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "\n</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->tokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return PrepareQwenPrompt(request, model_->tokenizer(),
                             model_->VisionEncoder(), max_context_);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return CountQwenPromptTokens(request, model_->tokenizer(),
                                 model_->VisionEncoder(), max_context_);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    RequireQwenFlashNextState(state).session().ConfigureVision(
        QwenPrompt(context));
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<QwenFlashNextTextRunnerState>(model_, max_context_,
                                                          use_mtp_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() != prefix.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next reused prefix does not match checkpoint");
    }
    qfn.session().ResetDraftPolicy();
  }

  /// Tokens one prefill step takes from `offset`. A step the pass capacity
  /// ends before the prompt stops on a selection block (the model's
  /// compress_ratio), as the serving runner ends budget-limited ones, so the
  /// next step continues the prompt exactly from an unaligned reused
  /// frontier too.
  [[nodiscard]] std::size_t StepTokens(std::size_t offset, std::size_t budget,
                                       std::size_t remaining,
                                       std::size_t capacity) const noexcept {
    auto count = std::min({budget, remaining, capacity});
    const std::size_t ratio =
        std::max<std::uint32_t>(1, model_->config().compress_ratio);
    if (const auto over = (offset + count) % ratio;
        count < remaining && count > over)
      count -= over;
    return count;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (offset != qfn.position()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill has no remaining input");
    }
    const std::size_t remaining = prompt.size() - offset;
    const std::size_t capacity = remaining <= model_->PrefillThroughCapacity()
                                     ? model_->PrefillThroughCapacity()
                                     : model_->PrefillCapacity();
    const std::size_t consumed =
        StepTokens(offset, max_input_tokens, remaining, capacity);
    const std::size_t next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    // The next step most likely takes the same budget; its n-gram rows are
    // read during this one and used only if it does.
    const std::size_t after = prompt.size() - next_position;
    const auto next = QwenFlashNextEngineTokens(prompt.subspan(
        next_position,
        std::min<std::size_t>({max_input_tokens, after,
                               after <= model_->PrefillThroughCapacity()
                                   ? model_->PrefillThroughCapacity()
                                   : model_->PrefillCapacity()})));
    std::string error;
    if (!qfn.session().Sync(prefix, &error, next)) {
      qfn.set_position(0);
      throw std::runtime_error("Qwen3.8-Flash-Next prefill failed: " + error);
    }
    qfn.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    const auto consumed = StepTokens(offset, budget, prompt.size() - offset,
                                     model_->PrefillThroughCapacity());
    if (boundary <= offset + 1 || boundary >= offset + consumed ||
        offset + consumed - boundary > 8)
      return std::nullopt;
    const auto bytes = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    return bytes ? std::optional<std::size_t>(bytes) : std::nullopt;
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      bool materialize) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (offset != qfn.position())
      throw std::logic_error("in-pass checkpoint offset does not match state");
    const auto consumed = StepTokens(offset, budget, prompt.size() - offset,
                                     model_->PrefillThroughCapacity());
    const auto next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    std::unique_ptr<models::qwen38_flash_next::SessionSnapshot> captured;
    std::string error;
    double capture_ms = 0;
    if (!qfn.session().SyncThrough(prefix, static_cast<std::uint32_t>(boundary),
                                   &captured, &error, &capture_ms,
                                   materialize)) {
      qfn.set_position(0);
      throw std::runtime_error("in-pass checkpoint failed: " + error);
    }
    qfn.set_position(next_position);
    *checkpoint = std::make_unique<QwenFlashNextTextRunnerSnapshot>(
        model_, std::move(captured), boundary);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // The engine stops before committing EOS when the request enables it.
  // Every returned token is committed work and is emitted exactly once.
  void ResolveStepTokens(
      QwenFlashNextTextRunnerState&, bool engine_stopped,
      std::span<const std::int32_t> tokens, TextDecodeStep* step,
      const QwenFlashNextSession::DecodeResult& decoded) const {
    step->stop = engine_stopped;
    step->terminal_logprobs = decoded.terminal_logprobs;
    step->selections.reserve(tokens.size());
    for (const std::int32_t token : tokens) {
      step->selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->TokenText(token),
          .logprobs =
              decoded.logprobs.empty()
                  ? std::nullopt
                  : std::optional(decoded.logprobs.at(step->selections.size())),
      });
    }
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = qfn.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error(
          "Qwen3.8-Flash-Next token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    const bool stop = EndsTurn(qfn, *model_, token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->TokenText(token),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    std::string error;
    if (!qfn.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Qwen3.8-Flash-Next decode failed: " + error);
    }
    qfn.set_position(qfn.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_mtp_ || max_tokens == 1) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next MTP decode budget must be at least one token");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto stats_before = qfn.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    QwenFlashNextSession::DecodeResult decoded;
    std::string error;
    const auto budget =
        std::min<std::size_t>(max_tokens, std::uint64_t{max_draft_tokens_} + 1);
    // Use the same request policy as SelectNext and the batched MTP path.
    // The engine stops before committing EOS or work beyond it.
    if (!qfn.session().DecodeStep(budget, working_sampler, &decoded, &error,
                                  qfn.stop_at_eos())) {
      throw std::runtime_error("Qwen3.8-Flash-Next MTP decode failed: " +
                               error);
    }
    // The pool accepts the returned tokens once. Publish the RNG and residual
    // draw so the next batch retains the rejection-conditioned distribution.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    ResolveStepTokens(qfn, decoded.stop, decoded.tokens, &step, decoded);
    qfn.set_position(qfn.session().Position());
    const auto stats_after = qfn.session().Statistics();
    step.draft_rounds = stats_after.cycles - stats_before.cycles;
    step.draft_tokens = stats_after.drafted - stats_before.drafted;
    step.draft_accepted_tokens = stats_after.accepted - stats_before.accepted;
    step.suffix_draft_tokens =
        stats_after.suffix_drafted - stats_before.suffix_drafted;
    step.suffix_accepted_tokens =
        stats_after.suffix_accepted - stats_before.suffix_accepted;
    return step;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      return TextModelRunner::AdvanceBatch(advances);
    }
    std::vector<QwenFlashNextSession::BatchOutcome> outcomes(advances.size());
    std::vector<QwenFlashNextSession::AdvanceRequest> requests;
    for (const auto& advance : advances) {
      if (advance.token > static_cast<TextRunnerToken>(
                              std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Flash-Next token exceeds engine range");
      }
      requests.push_back(
          {&RequireQwenFlashNextState(advance.state.get()).session(),
           static_cast<std::int32_t>(advance.token),
           &outcomes[requests.size()]});
    }
    std::string error;
    (void)QwenFlashNextSession::EvaluateBatch(requests, &error);
    for (std::size_t i = 0; i < advances.size(); ++i) {
      const auto& advance = advances[i];
      if (!outcomes[i].completed) {
        auto failure = std::make_exception_ptr(std::runtime_error(
            "Flash-Next advance failed: " + outcomes[i].error));
        if (!advance.failure)
          std::rethrow_exception(failure);
        *advance.failure = failure;
        continue;
      }
      auto& state = RequireQwenFlashNextState(advance.state.get());
      state.set_position(state.session().Position());
    }
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || !use_mtp_) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    const auto count = decodes.size();
    std::vector<sampling::SamplerState> samplers;
    std::vector<QwenFlashNextSession::DecodeResult> results(count);
    std::vector<QwenFlashNextSession::BatchOutcome> outcomes(count);
    std::vector<QwenFlashNextSession::SpeculativeStats> before;
    std::vector<QwenFlashNextSession::DecodeRequest> requests;
    samplers.reserve(count);
    before.reserve(count);
    requests.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      auto& state = RequireQwenFlashNextState(decodes[i].state.get());
      auto& session = state.session();
      auto& sampler = samplers.emplace_back(decodes[i].sampler.get());
      before.push_back(session.Statistics());
      requests.push_back(
          {&session,
           std::min<std::size_t>(decodes[i].max_tokens,
                                 std::uint64_t{max_draft_tokens_} + 1),
           &sampler, &results[i], state.stop_at_eos(), &outcomes[i]});
    }
    std::string error;
    (void)QwenFlashNextSession::DecodeBatch(requests, &error);
    const auto active_count = static_cast<std::size_t>(std::count_if(
        results.begin(), results.end(),
        [](const auto& result) { return !result.tokens.empty(); }));
    std::vector<TextDecodeStep> steps(count);
    for (std::size_t i = 0; i < count; ++i) {
      if (!outcomes[i].completed) {
        steps[i].failure = std::make_exception_ptr(
            std::runtime_error("Flash-Next MTP failed: " + outcomes[i].error));
        continue;
      }
      auto& state = RequireQwenFlashNextState(decodes[i].state.get());
      decodes[i].sampler.get().CopyDrawStateFrom(samplers[i]);
      state.set_position(state.session().Position());
      auto& step = steps[i];
      ResolveStepTokens(state, results[i].stop, results[i].tokens, &step,
                        results[i]);
      if (active_count > 1 && !results[i].tokens.empty()) {
        step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                               .physical_width = active_count};
      }
      const auto stats = state.session().Statistics();
      step.draft_rounds = stats.cycles - before[i].cycles;
      step.draft_tokens = stats.drafted - before[i].drafted;
      step.draft_accepted_tokens = stats.accepted - before[i].accepted;
      step.suffix_draft_tokens =
          stats.suffix_drafted - before[i].suffix_drafted;
      step.suffix_accepted_tokens =
          stats.suffix_accepted - before[i].suffix_accepted;
    }
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenFlashNextState(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const std::uint64_t bytes =
        RequireQwenFlashNextState(state).session().SnapshotBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error(
          "Qwen3.8-Flash-Next snapshot size is unavailable");
    }
    return static_cast<std::size_t>(bytes);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state,
                           QwenFlashNextSession::SnapshotMode::kBorrowed);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> SnapshotForPersistence(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state,
                           QwenFlashNextSession::SnapshotMode::kMaterialized);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state,
      QwenFlashNextSession::SnapshotMode mode) const {
    const auto& qfn = RequireQwenFlashNextState(state);
    std::string error;
    auto snapshot = qfn.session().SaveSnapshot(&error, mode);
    if (snapshot == nullptr) {
      throw std::runtime_error("Qwen3.8-Flash-Next snapshot failed: " + error);
    }
    return std::make_unique<QwenFlashNextTextRunnerSnapshot>(
        model_, std::move(snapshot), qfn.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* qfn_snapshot =
        dynamic_cast<const QwenFlashNextTextRunnerSnapshot*>(&snapshot);
    if (qfn_snapshot == nullptr || qfn_snapshot->model.get() != model_.get() ||
        qfn_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next snapshot does not belong to this model");
    }
    auto& restored = RequireQwenFlashNextState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*qfn_snapshot->snapshot, &error)) {
      restored.Invalidate();
      throw std::runtime_error("Qwen3.8-Flash-Next snapshot restore failed: " +
                               error);
    }
    restored.set_position(qfn_snapshot->position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* qfn_snapshot =
        dynamic_cast<const QwenFlashNextTextRunnerSnapshot*>(&snapshot);
    if (qfn_snapshot == nullptr || qfn_snapshot->model.get() != model_.get() ||
        qfn_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next persistent snapshot does not belong to this "
          "model");
    }
    return qfn_snapshot->PayloadBytes();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* qfn_snapshot =
        dynamic_cast<const QwenFlashNextTextRunnerSnapshot*>(&snapshot);
    if (qfn_snapshot == nullptr || qfn_snapshot->model.get() != model_.get() ||
        qfn_snapshot->snapshot == nullptr ||
        destination.size() != qfn_snapshot->PayloadBytes() ||
        !qfn_snapshot->snapshot->CopyTo(destination)) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next persistent snapshot serialization failed");
    }
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    (void)PersistentSnapshotPayloadBytes(snapshot);
    sink(dynamic_cast<const QwenFlashNextTextRunnerSnapshot&>(snapshot)
             .snapshot->bytes());
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireQwenFlashNextState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      restored.Invalidate();
      throw std::runtime_error(
          "Qwen3.8-Flash-Next persistent snapshot restore failed: " + error);
    }
    const std::uint32_t position = restored.session().Position();
    if (position == 0 || position > max_context_) {
      restored.Invalidate();
      throw std::runtime_error(
          "Qwen3.8-Flash-Next persistent snapshot restored an invalid "
          "position");
    }
    restored.set_position(position);
  }

private:
  std::shared_ptr<QwenFlashNextModel> model_;
  std::uint32_t max_context_;
  bool use_mtp_;
  std::uint32_t max_draft_tokens_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

constexpr std::string_view kFlintStateAbi = "flint-rocm-session-v1";

using FlintModel = models::flint::gpu::Model;
using FlintSession = models::flint::gpu::Session;
namespace qfn = models::qwen38_flash_next;

qfn::MtpProposal FlintDflashProposal(std::span<const sampling::TokenId> ids,
                                     std::span<const float> probabilities,
                                     sampling::TokenId token) {
  constexpr std::uint32_t kUnits = 1U << 24;
  qfn::MtpProposal proposal;
  if (ids.empty() || ids.size() > qfn::kMtpCandidates ||
      ids.size() != probabilities.size()) {
    return proposal;
  }
  double total = 0.0;
  std::size_t largest = 0;
  for (std::size_t i = 0; i < probabilities.size(); ++i) {
    if (!std::isfinite(probabilities[i]) || probabilities[i] < 0.0F) {
      return proposal;
    }
    total += probabilities[i];
    if (probabilities[i] > probabilities[largest]) {
      largest = i;
    }
  }
  if (!(total > 0.0)) {
    return proposal;
  }
  std::array<std::uint32_t, qfn::kMtpCandidates> mass{};
  std::uint32_t sum = 0;
  for (std::size_t i = 0; i < probabilities.size(); ++i) {
    mass[i] = static_cast<std::uint32_t>(
        std::floor(probabilities[i] / total * kUnits));
    sum += mass[i];
  }
  mass[largest] += kUnits - sum;
  proposal.size = ids.size();
  double selected = 0.0;
  bool found = false;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    proposal.ids[i] = ids[i];
    proposal.probabilities[i] = static_cast<float>(mass[i]) / kUnits;
    if (ids[i] == token) {
      selected += static_cast<double>(proposal.probabilities[i]);
      found = true;
    }
  }
  if (!found) {
    return {};
  }
  proposal.token = token;
  proposal.probability = static_cast<float>(selected);
  return proposal;
}

std::vector<std::uint8_t> FlintCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    bool has_draft, std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Flint disk cache requires an artifact fingerprint");
  }
  if (has_draft && !IsSha256Hex(draft_fingerprint)) {
    throw std::invalid_argument(
        "Flint DFlash disk cache requires a draft artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=flint\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=flint-glm-compiled-v1\n"
           << "state_abi=" << kFlintStateAbi << '\n'
           << "payload_layout=flint-rocm-session-snapshot-v"
           << FlintSession::kSnapshotPayloadVersion << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (has_draft) {
    identity << "draft_backend=flint-dflash2-history-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << draft_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::int32_t> FlintEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const auto token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Flint token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class FlintTextRunnerState final : public TextRunnerState {
public:
  FlintTextRunnerState(const std::shared_ptr<FlintModel>& model,
                       std::uint32_t max_context) {
    std::string error;
    session_ = model->CreateSession(max_context + FlintSession::kMaxVerifyRows,
                                    &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Flint session: " + error);
    }
  }

  void Invalidate() noexcept override {
    session_->Reset();
    position_ = 0;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] FlintSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<FlintSession> session_;
  std::size_t position_{0};
};

class FlintTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  FlintTextRunnerSnapshot(std::shared_ptr<FlintModel> model,
                          std::vector<std::uint8_t> bytes, std::size_t position)
      : model(std::move(model)), bytes(std::move(bytes)), position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size();
  }

  std::shared_ptr<FlintModel> model;
  std::vector<std::uint8_t> bytes;
  std::size_t position;
};

FlintTextRunnerState& RequireFlintState(TextRunnerState& state) {
  auto* flint = dynamic_cast<FlintTextRunnerState*>(&state);
  if (flint == nullptr)
    throw std::logic_error("text runner state is not Flint");
  return *flint;
}

const FlintTextRunnerState& RequireFlintState(const TextRunnerState& state) {
  const auto* flint = dynamic_cast<const FlintTextRunnerState*>(&state);
  if (flint == nullptr)
    throw std::logic_error("text runner state is not Flint");
  return *flint;
}

class FlintTextRunner final : public HipTextModelRunner {
public:
  static constexpr std::size_t kPrefillChunk = 8192;
  static constexpr std::size_t kWarmupTokens = 9000;
  static constexpr std::uint32_t kMaxDraftTokens =
      FlintSession::kMaxVerifyRows - 1;

  FlintTextRunner(std::shared_ptr<FlintModel> model,
                  std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                  std::vector<std::int32_t> stop_tokens,
                  std::uint32_t max_context,
                  std::string artifact_fingerprint = {},
                  TextSpeculativeConfig speculative_config = {},
                  std::string draft_fingerprint = {})
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        use_draft_(speculative_config.backend ==
                       TextSpeculativeBackend::kDFlash &&
                   model_->HasDflash()),
        max_draft_tokens_(
            use_draft_
                ? std::min(speculative_config.max_draft_tokens, kMaxDraftTokens)
                : 0) {
    if (!artifact_fingerprint.empty()) {
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = FlintCompatibilityIdentity(
              artifact_fingerprint,
              use_draft_ ? draft_fingerprint : std::string{}, use_draft_,
              max_context_, max_draft_tokens_),
          .payload_version = FlintSession::kSnapshotPayloadVersion,
      };
    }
    Warmup();
  }

  void Warmup() const {
    const char* disabled = std::getenv("GUFO_WARMUP");
    if (disabled != nullptr && disabled[0] == '0')
      return;
    try {
      const std::size_t room = max_context_ > 128 ? max_context_ - 128 : 0;
      const std::size_t length = std::min<std::size_t>(kWarmupTokens, room);
      if (length < 1024)
        return;
      const auto started = std::chrono::steady_clock::now();
      std::string error;
      auto session = model_->CreateSession(
          static_cast<std::uint32_t>(length + 16), &error);
      if (session == nullptr) {
        Logger::Warn("loader", "event=warmup_skipped reason=" + error);
        return;
      }
      const auto unit = tokenizer_->Encode(
          "The quick brown fox jumps over the lazy dog while the engine warms "
          "its kernels. ");
      if (unit.empty())
        return;
      std::vector<std::int32_t> prompt;
      prompt.reserve(length);
      for (std::size_t i = 0; i < length; ++i)
        prompt.push_back(static_cast<std::int32_t>(unit[i % unit.size()]));
      if (!session->Append(prompt, &error)) {
        Logger::Warn("loader", "event=warmup_failed reason=" + error);
        return;
      }
      for (int step = 0; step < 4; ++step) {
        const std::int32_t next = 1;
        if (!session->Append({&next, 1}, &error))
          break;
      }
      const auto elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
      Logger::Info("loader",
                   "event=warmup_completed tokens=" + std::to_string(length) +
                       " elapsed_s=" + std::to_string(elapsed));
    } catch (const std::exception& failure) {
      Logger::Warn("loader",
                   std::string("event=warmup_failed reason=") + failure.what());
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "Flint",
        .state_abi = std::string(kFlintStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_draft_,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 0,
                .prefix_reuse = true,
                .prefill_grid_tokens = 8192,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes =
            model_->SessionBytes(max_context_ + FlintSession::kMaxVerifyRows),
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id), IsStop(id)};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }

  [[nodiscard]] bool ToolsHandledByTemplate() const override { return true; }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<tokenization::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      if (!message.images.empty())
        throw std::invalid_argument("Flint does not support image input");
      messages.push_back(message);
    }
    models::flint::ChatTemplateOptions options;
    options.enable_thinking = request.reasoning.enabled.value_or(false);
    const auto text = models::flint::RenderChat(
        messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        options);
    tokenization::TokenizerOptions tokenize_options;
    tokenize_options.parse_special_tokens = true;
    return tokenizer_->Encode(text, tokenize_options);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<FlintTextRunnerState>(model_, max_context_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (RequireFlintState(state).position() != prefix.size())
      throw std::logic_error("Flint reused prefix does not match checkpoint");
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& flint = RequireFlintState(state);
    if (offset != flint.position())
      throw std::logic_error("Flint prefill offset does not match state");
    if (offset >= prompt.size())
      throw std::logic_error("Flint prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    const auto chunk = FlintEngineTokens(prompt.subspan(offset, consumed));
    std::string error;
    if (!flint.session().Append(chunk, &error)) {
      flint.Invalidate();
      throw std::runtime_error("Flint prefill failed: " + error);
    }
    flint.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& flint = RequireFlintState(state);
    if (flint.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = flint.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Flint token selection has no logits");
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto scores =
        sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
    if (flint.stop_at_eos() && IsStop(token))
      return {
          .stop = true, .token = 0, .piece = {}, .logprobs = std::move(scores)};
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = std::string(tokenizer_->DecodeToken(token)),
            .logprobs = std::move(scores)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& flint = RequireFlintState(state);
    const std::int32_t input = FlintEngineTokens({&token, 1}).front();
    std::string error;
    if (!flint.session().Append({&input, 1}, &error)) {
      flint.Invalidate();
      throw std::runtime_error("Flint decode failed: " + error);
    }
    flint.set_position(flint.position() + 1);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& flint = RequireFlintState(state);
    if (!use_draft_ || max_tokens == 1 || flint.position() >= max_context_)
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    if (max_tokens == 0)
      throw std::invalid_argument(
          "Flint decode budget must be at least one token");
    const std::size_t room = max_context_ - flint.position();
    const std::size_t cap = std::min<std::size_t>(
        {max_tokens, room, static_cast<std::size_t>(max_draft_tokens_) + 1,
         static_cast<std::size_t>(FlintSession::kMaxVerifyRows)});
    if (cap <= 1)
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);

    sampling::SamplerState working = sampler;
    const std::uint64_t rng_before = working.rng_state();
    const auto logits = flint.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Flint token selection has no logits");
    const auto is_stop = [&](std::int32_t token) {
      return flint.stop_at_eos() && IsStop(token);
    };
    const std::int32_t anchor =
        static_cast<std::int32_t>(working.Sample(logits));
    if (is_stop(anchor))
      return {.selections = {}, .stop = true};

    const auto base = static_cast<std::uint32_t>(flint.position());
    const bool sampled = working.config().uses_random_sampling();
    std::vector<std::int32_t> chain{anchor};
    std::vector<qfn::MtpProposal> proposals;
    bool speculative = false;
    auto* executor = flint.session().DflashExecutor();
    if (flint.session().DflashReady() && executor != nullptr) {
      const std::uint32_t want = static_cast<std::uint32_t>(cap - 1);
      const auto selector =
          model_->DflashModel()->GetDFlashConfig().selector_top_k;
      std::uint64_t draft_rng = rng_before;
      std::vector<float> uniforms;
      std::vector<sampling::TokenId> candidate_ids;
      std::vector<float> candidate_probabilities;
      if (sampled) {
        draft_rng = sampling::NextRandom(working.mutable_rng_state());
        uniforms.reserve(want);
        for (std::uint32_t row = 0; row < want; ++row)
          uniforms.push_back(static_cast<float>(sampling::Uniform(&draft_rng)));
      }
      std::vector<tokenization::TokenId> drafted;
      try {
        drafted = executor->ForwardBlock(
            static_cast<tokenization::TokenId>(anchor), base, want,
            sampled ? working.config().temperature : 0.0F, uniforms, nullptr,
            sampled ? &candidate_ids : nullptr,
            sampled ? &candidate_probabilities : nullptr);
      } catch (const std::exception&) {
        drafted.clear();
      }
      bool complete = !drafted.empty() && (!sampled || selector != 0);
      if (complete && sampled) {
        complete = drafted.size() * selector == candidate_ids.size() &&
                   candidate_ids.size() == candidate_probabilities.size();
        for (std::size_t row = 0; complete && row < drafted.size(); ++row) {
          auto proposal = FlintDflashProposal(
              std::span(candidate_ids).subspan(row * selector, selector),
              std::span(candidate_probabilities)
                  .subspan(row * selector, selector),
              static_cast<sampling::TokenId>(drafted[row]));
          complete =
              proposal.size != 0 &&
              proposal.token == static_cast<sampling::TokenId>(drafted[row]);
          if (complete)
            proposals.push_back(proposal);
        }
      }
      if (complete && drafted.size() <= cap - 1) {
        for (const auto token : drafted)
          chain.push_back(static_cast<std::int32_t>(token));
        speculative = true;
      }
    }
    if (!speculative) {
      working.SetRngState(rng_before);
      working.DeferSample(static_cast<sampling::TokenId>(anchor));
      sampler.CopyDrawStateFrom(working);
      Advance(state, static_cast<TextRunnerToken>(anchor));
      return {.selections = {{.stop = false,
                              .token = static_cast<TextRunnerToken>(anchor),
                              .piece = std::string(
                                  tokenizer_->DecodeToken(anchor))}},
              .stop = false};
    }

    std::string error;
    if (!flint.session().AppendAll(chain, &error)) {
      flint.Invalidate();
      throw std::runtime_error("Flint speculative decode failed: " + error);
    }
    working.Accept(static_cast<sampling::TokenId>(anchor));
    const auto k = static_cast<std::uint32_t>(chain.size());
    std::uint32_t keep = 1;
    std::optional<std::int32_t> correction;
    bool stop = false;
    while (keep < k) {
      const auto row = flint.session().Logits(keep - 1);
      if (sampled) {
        const auto verified =
            qfn::VerifyMtpProposal(row, proposals[keep - 1], working);
        const auto token = static_cast<std::int32_t>(verified.token);
        if (is_stop(token)) {
          stop = true;
          break;
        }
        if (!verified.accepted) {
          correction = token;
          break;
        }
        working.Accept(verified.token);
        ++keep;
        continue;
      }
      const auto decision =
          qfn::VerifyDraft(row, chain[keep], working, is_stop);
      if (decision != qfn::DraftDecision::kAccept) {
        stop = decision == qfn::DraftDecision::kStop;
        break;
      }
      ++keep;
    }
    if (!flint.session().CommitDflash(k, keep, &error)) {
      flint.Invalidate();
      throw std::runtime_error("Flint DFlash commit failed: " + error);
    }
    flint.set_position(flint.session().Position());
    if (correction.has_value() && !stop)
      working.DeferSample(static_cast<sampling::TokenId>(*correction));
    sampler.CopyDrawStateFrom(working);

    TextDecodeStep step;
    step.stop = stop;
    step.draft_rounds = 1;
    step.draft_tokens = k - 1;
    step.draft_accepted_tokens = keep - 1;
    step.selections.reserve(keep);
    for (std::uint32_t i = 0; i < keep; ++i) {
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(chain[i]),
          .piece = std::string(tokenizer_->DecodeToken(chain[i])),
      });
    }
    return step;
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireFlintState(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    return RequireFlintState(state).session().SnapshotBytes();
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& flint = RequireFlintState(state);
    std::vector<std::uint8_t> bytes(flint.session().SnapshotBytes());
    std::string error;
    if (!flint.session().SaveSnapshot(bytes, &error))
      throw std::runtime_error("Flint snapshot failed: " + error);
    return std::make_unique<FlintTextRunnerSnapshot>(model_, std::move(bytes),
                                                     flint.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto& flint_snapshot = RequireSnapshot(snapshot);
    auto& restored = RequireFlintState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(flint_snapshot.bytes, &error)) {
      restored.Invalidate();
      throw std::runtime_error("Flint snapshot restore failed: " + error);
    }
    restored.set_position(flint_snapshot.position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    return RequireSnapshot(snapshot).bytes.size();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto& bytes = RequireSnapshot(snapshot).bytes;
    if (destination.size() != bytes.size()) {
      throw std::invalid_argument(
          "Flint persistent snapshot serialization failed");
    }
    std::memcpy(destination.data(), bytes.data(), bytes.size());
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    sink(RequireSnapshot(snapshot).bytes);
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireFlintState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      restored.Invalidate();
      throw std::runtime_error("Flint persistent snapshot restore failed: " +
                               error);
    }
    const std::uint32_t position = restored.session().Position();
    if (position == 0 || position > max_context_) {
      restored.Invalidate();
      throw std::runtime_error(
          "Flint persistent snapshot restored an invalid position");
    }
    restored.set_position(position);
  }

private:
  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  [[nodiscard]] const FlintTextRunnerSnapshot& RequireSnapshot(
      const TextRunnerSnapshot& snapshot) const {
    const auto* flint = dynamic_cast<const FlintTextRunnerSnapshot*>(&snapshot);
    if (flint == nullptr || flint->model.get() != model_.get())
      throw std::invalid_argument(
          "Flint snapshot does not belong to this model");
    return *flint;
  }

  std::shared_ptr<FlintModel> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  bool use_draft_;
  std::uint32_t max_draft_tokens_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

constexpr std::string_view kLagunaStateAbi = "laguna-rocm-session-v1";

using LagunaModel = models::laguna::gpu::Model;
using LagunaSession = models::laguna::gpu::Session;

std::vector<std::int32_t> LagunaEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const auto token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Laguna token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class LagunaTextRunnerState final : public TextRunnerState {
public:
  LagunaTextRunnerState(const std::shared_ptr<LagunaModel>& model,
                        std::uint32_t max_context) {
    std::string error;
    session_ = model->CreateSession(max_context + LagunaSession::kMaxVerifyRows,
                                    &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Laguna session: " + error);
    }
  }

  void Invalidate() noexcept override {
    session_->Reset();
    position_ = 0;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] LagunaSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<LagunaSession> session_;
  std::size_t position_{0};
};

LagunaTextRunnerState& RequireLagunaState(TextRunnerState& state) {
  auto* laguna = dynamic_cast<LagunaTextRunnerState*>(&state);
  if (laguna == nullptr)
    throw std::logic_error("text runner state is not Laguna");
  return *laguna;
}

const LagunaTextRunnerState& RequireLagunaState(const TextRunnerState& state) {
  const auto* laguna = dynamic_cast<const LagunaTextRunnerState*>(&state);
  if (laguna == nullptr)
    throw std::logic_error("text runner state is not Laguna");
  return *laguna;
}

class LagunaTextRunner final : public HipTextModelRunner {
public:
  static constexpr std::size_t kPrefillChunk = 4096;
  static constexpr std::size_t kWarmupTokens = 4096;

  LagunaTextRunner(std::shared_ptr<LagunaModel> model,
                   std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                   std::vector<std::int32_t> stop_tokens,
                   std::uint32_t max_context)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context) {
    MeasureSessionBytes();
    Warmup();
  }

  // Resource admission needs an upfront per-request state estimate; the
  // engine has no closed-form size (KV plus banked NPU scratch vary with
  // config), so probe it once with a throwaway session of the real size.
  void MeasureSessionBytes() {
    std::string error;
    auto probe = model_->CreateSession(
        max_context_ + LagunaSession::kMaxVerifyRows, &error);
    if (probe == nullptr) {
      Logger::Warn("loader", "event=session_probe_failed reason=" + error);
      return;
    }
    session_bytes_ = probe->AllocatedBytes();
  }

  void Warmup() const {
    const char* disabled = std::getenv("GUFO_WARMUP");
    if (disabled != nullptr && disabled[0] == '0')
      return;
    try {
      const std::size_t room = max_context_ > 128 ? max_context_ - 128 : 0;
      const std::size_t length = std::min<std::size_t>(kWarmupTokens, room);
      if (length < 1024)
        return;
      const auto started = std::chrono::steady_clock::now();
      std::string error;
      auto session = model_->CreateSession(
          static_cast<std::uint32_t>(length + 16), &error);
      if (session == nullptr) {
        Logger::Warn("loader", "event=warmup_skipped reason=" + error);
        return;
      }
      const auto unit = tokenizer_->Encode(
          "The quick brown fox jumps over the lazy dog while the engine warms "
          "its kernels. ");
      if (unit.empty())
        return;
      std::vector<std::int32_t> prompt;
      prompt.reserve(length);
      for (std::size_t i = 0; i < length; ++i)
        prompt.push_back(static_cast<std::int32_t>(unit[i % unit.size()]));
      if (!session->Append(prompt, &error)) {
        Logger::Warn("loader", "event=warmup_failed reason=" + error);
        return;
      }
      for (int step = 0; step < 4; ++step) {
        const std::int32_t next = 1;
        if (!session->Append({&next, 1}, &error))
          break;
      }
      const auto elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
      Logger::Info("loader",
                   "event=warmup_completed tokens=" + std::to_string(length) +
                       " elapsed_s=" + std::to_string(elapsed));
    } catch (const std::exception& failure) {
      Logger::Warn("loader",
                   std::string("event=warmup_failed reason=") + failure.what());
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "Laguna S 2.1",
        .state_abi = std::string(kLagunaStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = false,
                .fork = false,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .prefix_reuse = true,
                .prefill_grid_tokens = 4096,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = session_bytes_,
        .temporary_scratch_bytes = 0,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id), IsStop(id)};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    // Laguna has no tool-call rendering yet. Reject only when the caller
    // actually requires a tool call (we cannot satisfy that); clients that
    // merely attach a tool list with tool_choice=auto (opencode does this
    // on every request) proceed with tools silently ignored.
    if (!request.tools.empty() &&
        request.tool_choice == ChatRequest::ToolChoice::kRequired) {
      throw std::invalid_argument("Laguna does not support tools yet");
    }
    std::vector<models::laguna::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      if (!message.images.empty())
        throw std::invalid_argument("Laguna does not support image input");
      messages.push_back({std::string(tokenization::ToString(message.role)),
                          message.content + message.framing_suffix,
                          message.thought});
      if (message.role == tokenization::ChatRole::kDeveloper)
        messages.back().role = "developer";
    }
    models::laguna::ChatTemplateOptions chat_options;
    chat_options.enable_thinking = request.reasoning.enabled.value_or(false);
    tokenization::TokenizerOptions options;
    options.parse_special_tokens = true;
    return tokenizer_->Encode(
        models::laguna::RenderPrompt(messages, chat_options), options);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<LagunaTextRunnerState>(model_, max_context_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (RequireLagunaState(state).position() != prefix.size())
      throw std::logic_error("Laguna reused prefix does not match checkpoint");
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& laguna = RequireLagunaState(state);
    if (offset != laguna.position())
      throw std::logic_error("Laguna prefill offset does not match state");
    if (offset >= prompt.size())
      throw std::logic_error("Laguna prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    const auto chunk = LagunaEngineTokens(prompt.subspan(offset, consumed));
    std::string error;
    if (!laguna.session().Append(chunk, &error)) {
      laguna.Invalidate();
      throw std::runtime_error("Laguna prefill failed: " + error);
    }
    laguna.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& laguna = RequireLagunaState(state);
    if (laguna.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = laguna.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Laguna token selection has no logits");
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto scores =
        sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
    if (IsStop(token))
      return {
          .stop = true, .token = 0, .piece = {}, .logprobs = std::move(scores)};
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = std::string(tokenizer_->DecodeToken(token)),
            .logprobs = std::move(scores)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& laguna = RequireLagunaState(state);
    const std::int32_t input = LagunaEngineTokens({&token, 1}).front();
    std::string error;
    if (!laguna.session().Append({&input, 1}, &error)) {
      laguna.Invalidate();
      throw std::runtime_error("Laguna decode failed: " + error);
    }
    laguna.set_position(laguna.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireLagunaState(state).position();
  }

private:
  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<LagunaModel> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  std::size_t session_bytes_{0};
};

constexpr std::string_view kRaon1StateAbi = "raon1-rocm-session-v1";
constexpr std::uint32_t kRaon1SnapshotPayloadVersion = 1;

std::vector<std::uint8_t> Raon1CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Raon-1 disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=raon1\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen-chat-v1\n"
           << "state_abi=" << kRaon1StateAbi << '\n'
           << "payload_layout=raon1-rocm-session-snapshot-v"
           << kRaon1SnapshotPayloadVersion << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

using Raon1Model = models::raon1::Model;
using Raon1Session = models::raon1::Session;

std::vector<std::int32_t> Raon1EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const auto token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Raon-1 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

// Snapshot buffers are recycled: a fresh multi-GB buffer pays first-touch page
// faults on every capture (~9 GB/s), a reused one is already resident.
class Raon1SnapshotPool {
public:
  static Raon1SnapshotPool& Instance() {
    static Raon1SnapshotPool pool;
    return pool;
  }
  struct HostFree {
    void operator()(std::uint8_t* p) const noexcept {
      if (p != nullptr)
        (void)hipHostFree(p);
    }
  };
  using Buffer = std::unique_ptr<std::uint8_t[], HostFree>;
  Buffer Get(std::size_t size, std::size_t* capacity) {
    {
      const std::lock_guard lock(mutex_);
      for (std::size_t i = 0; i < free_.size(); ++i) {
        if (free_[i].second >= size) {
          auto buffer = std::move(free_[i].first);
          *capacity = free_[i].second;
          free_.erase(free_.begin() + static_cast<std::ptrdiff_t>(i));
          return buffer;
        }
      }
    }
    // headroom: the next turn's snapshot is a little larger and must still fit
    constexpr std::size_t kRound = std::size_t{64} << 20;
    const std::size_t want = size + size / 4;
    const std::size_t cap = (want + kRound - 1) / kRound * kRound;
    // pinned once, then reused: device-to-host copies into it run at DMA speed
    void* mem = nullptr;
    if (hipHostMalloc(&mem, cap, hipHostMallocDefault) != hipSuccess)
      throw std::bad_alloc();
    *capacity = cap;
    return Buffer(static_cast<std::uint8_t*>(mem));
  }
  void Put(Buffer buffer, std::size_t capacity) {
    constexpr std::size_t kMaxPooled = 3;
    const std::lock_guard lock(mutex_);
    if (free_.size() < kMaxPooled)
      free_.emplace_back(std::move(buffer), capacity);
  }

private:
  std::mutex mutex_;
  std::vector<std::pair<Buffer, std::size_t>> free_;
};

class Raon1SnapshotBytes {
public:
  explicit Raon1SnapshotBytes(std::size_t size) : size_(size) {
    data_ = Raon1SnapshotPool::Instance().Get(size, &capacity_);
  }
  ~Raon1SnapshotBytes() {
    if (data_ != nullptr)
      Raon1SnapshotPool::Instance().Put(std::move(data_), capacity_);
  }
  Raon1SnapshotBytes(const Raon1SnapshotBytes&) = delete;
  Raon1SnapshotBytes& operator=(const Raon1SnapshotBytes&) = delete;
  Raon1SnapshotBytes(Raon1SnapshotBytes&&) noexcept = default;
  Raon1SnapshotBytes& operator=(Raon1SnapshotBytes&&) noexcept = default;
  [[nodiscard]] std::uint8_t* data() noexcept { return data_.get(); }
  [[nodiscard]] const std::uint8_t* data() const noexcept {
    return data_.get();
  }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::span<std::uint8_t> span() noexcept {
    return {data_.get(), size_};
  }
  [[nodiscard]] std::span<const std::uint8_t> span() const noexcept {
    return {data_.get(), size_};
  }

private:
  Raon1SnapshotPool::Buffer data_;
  std::size_t capacity_{0};
  std::size_t size_{0};
};

class Raon1TextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  Raon1TextRunnerSnapshot(std::shared_ptr<Raon1Model> model,
                          Raon1SnapshotBytes bytes, std::size_t position)
      : model(std::move(model)), bytes(std::move(bytes)), position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return bytes.size();
  }

  std::shared_ptr<Raon1Model> model;
  Raon1SnapshotBytes bytes;
  std::size_t position;
};

class Raon1TextRunnerState final : public TextRunnerState {
public:
  Raon1TextRunnerState(const std::shared_ptr<Raon1Model>& model,
                       std::uint32_t max_context, bool draft) {
    (void)max_context;
    std::string error;
    session_ = model->CreateSession(&error, draft);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Raon-1 session: " + error);
    }
  }

  void Invalidate() noexcept override {
    session_->Reset();
    position_ = 0;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = 0, .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] Raon1Session& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<Raon1Session> session_;
  std::size_t position_{0};
};

Raon1TextRunnerState& RequireRaon1State(TextRunnerState& state) {
  auto* raon1 = dynamic_cast<Raon1TextRunnerState*>(&state);
  if (raon1 == nullptr)
    throw std::logic_error("text runner state is not Raon-1");
  return *raon1;
}

const Raon1TextRunnerState& RequireRaon1State(const TextRunnerState& state) {
  const auto* raon1 = dynamic_cast<const Raon1TextRunnerState*>(&state);
  if (raon1 == nullptr)
    throw std::logic_error("text runner state is not Raon-1");
  return *raon1;
}

class Raon1TextRunner final : public HipTextModelRunner {
public:
  static constexpr std::size_t kPrefillChunk = 8192;

  Raon1TextRunner(std::shared_ptr<Raon1Model> model,
                  std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                  std::vector<std::int32_t> stop_tokens,
                  std::uint32_t max_context, bool draft,
                  std::string artifact_fingerprint = {})
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        draft_(draft),
        chat_(tokenization::QwenChatTemplate::CreateDefault()) {
    if (!artifact_fingerprint.empty() && model_->SnapshotSupported()) {
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity =
              Raon1CompatibilityIdentity(artifact_fingerprint, max_context_),
          .payload_version = kRaon1SnapshotPayloadVersion,
      };
    }
    // Both banks exist before any decode runs concurrently, so a bank is
    // never added while another thread reads the list.
    std::string banks_error;
    if (draft_)
      (void)model_->EnsureBanks(kMaxConcurrentDecodes, &banks_error);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "KRAON Raon-1 mini",
        .state_abi = std::string(kRaon1StateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = model_->SnapshotSupported(),
                .fork = model_->SnapshotSupported(),
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = draft_,
                .batched_multi_token_decode = draft_,
                .batched_multi_token_decode_max_width =
                    draft_ ? kMaxConcurrentDecodes : 0,
                .prefix_reuse = true,
                .prefill_grid_tokens = 8192,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = 0,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id), IsStop(id)};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        *tokenizer_, request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_));
  }

  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>", "<tool_call>"}};
  }

  /// Raon's template has only a thinking switch, so the effort jev (or the
  /// client) picks scales the reasoning budget: low is a short plan, high a
  /// long one, and minimal/xhigh/max leave thinking uncapped.
  [[nodiscard]] std::optional<std::size_t> DefaultReasoningBudget(
      ReasoningEffort effort) const override {
    switch (effort) {
      case ReasoningEffort::kLow:
        return 1024;
      case ReasoningEffort::kMedium:
        return 4096;
      case ReasoningEffort::kHigh:
        return 16384;
      case ReasoningEffort::kMinimal:
      case ReasoningEffort::kXHigh:
      case ReasoningEffort::kMax:
        return std::nullopt;
    }
    return std::nullopt;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<Raon1TextRunnerState>(model_, max_context_, draft_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (RequireRaon1State(state).position() != prefix.size())
      throw std::logic_error("Raon-1 reused prefix does not match checkpoint");
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& raon1 = RequireRaon1State(state);
    if (offset != raon1.position())
      throw std::logic_error("Raon-1 prefill offset does not match state");
    if (offset >= prompt.size())
      throw std::logic_error("Raon-1 prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    const auto chunk = Raon1EngineTokens(prompt.subspan(offset, consumed));
    std::string error;
    raon1.session().SetPromptEnd(static_cast<std::uint32_t>(prompt.size()));
    if (!raon1.session().Sync(chunk, &error)) {
      raon1.Invalidate();
      throw std::runtime_error("Raon-1 prefill failed: " + error);
    }
    raon1.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& raon1 = RequireRaon1State(state);
    if (raon1.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = raon1.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Raon-1 token selection has no logits");
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (IsStop(token))
      return {.stop = true, .token = 0, .piece = {}};
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = std::string(tokenizer_->DecodeToken(token))};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& raon1 = RequireRaon1State(state);
    const std::int32_t input = Raon1EngineTokens({&token, 1}).front();
    std::string error;
    if (!raon1.session().Evaluate(input, &error)) {
      raon1.Invalidate();
      throw std::runtime_error("Raon-1 decode failed: " + error);
    }
    raon1.set_position(raon1.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 1 || !draft_)
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    if (max_tokens == 0)
      throw std::invalid_argument(
          "Raon-1 decode budget must be at least one token");
    auto& raon1 = RequireRaon1State(state);
    if (raon1.position() >= max_context_)
      return {.selections = {}, .stop = true};
    const auto before = raon1.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    Raon1Session::DecodeResult decoded;
    std::string error;
    const auto budget = std::min<std::size_t>(
        max_tokens, std::uint64_t{models::raon1::kMaxDraftTokens} + 1);
    if (!raon1.session().DecodeStep(
            budget, working_sampler, &decoded,
            [this](std::int32_t token) { return IsStop(token); }, &error)) {
      raon1.Invalidate();
      throw std::runtime_error("Raon-1 decode failed: " + error);
    }
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    step.stop = decoded.stop;
    for (const std::int32_t token : decoded.tokens) {
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = std::string(tokenizer_->DecodeToken(token)),
      });
    }
    raon1.set_position(raon1.session().Position());
    const auto after = raon1.session().Statistics();
    step.draft_rounds = after.cycles - before.cycles;
    step.draft_tokens = after.drafted - before.drafted;
    step.draft_accepted_tokens = after.accepted - before.accepted;
    step.suffix_draft_tokens = after.history_drafted - before.history_drafted;
    step.suffix_accepted_tokens =
        after.history_accepted - before.history_accepted;
    return step;
  }

  // Two agents dispatched at once decode at the same time: each request runs on
  // its own executor bank from its own host thread. The two banks are the ones
  // the two-bank prefill already owns, so this costs no extra memory.
  static constexpr std::size_t kMaxConcurrentDecodes = 2;

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= kMaxConcurrentDecodes; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  /// Runs `work(index)` for each request on its own thread bound to bank
  /// `index`. False, with nothing run, when the banks cannot be provided.
  template<typename Work>
  [[nodiscard]] bool RunOnBanks(std::size_t count, Work&& work) const {
    std::string error;
    if (count < 2 || count > kMaxConcurrentDecodes ||
        !model_->EnsureBanks(static_cast<int>(count), &error)) {
      return false;
    }
    std::vector<std::thread> workers;
    workers.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
      workers.emplace_back([&work, index] { work(index); });
    for (auto& worker : workers)
      worker.join();
    return true;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    std::vector<TextDecodeStep> steps(decodes.size());
    const bool ran = RunOnBanks(decodes.size(), [&](std::size_t index) {
      auto& session = RequireRaon1State(decodes[index].state.get()).session();
      session.BindBank(static_cast<int>(index));
      try {
        steps[index] =
            DecodeStep(decodes[index].state.get(), decodes[index].max_tokens,
                       decodes[index].sampler.get());
      } catch (...) {
        steps[index] = {};
        steps[index].failure = std::current_exception();
      }
      session.BindBank(-1);
    });
    if (!ran)
      return TextModelRunner::DecodeBatch(decodes);
    for (auto& step : steps) {
      if (!step.failure) {
        step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                               .physical_width = decodes.size()};
      }
    }
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<std::exception_ptr> errors(advances.size());
    const bool ran = RunOnBanks(advances.size(), [&](std::size_t index) {
      const auto& advance = advances[index];
      auto& session = RequireRaon1State(advance.state.get()).session();
      session.BindBank(static_cast<int>(index));
      try {
        Advance(advance.state.get(), advance.token);
      } catch (...) {
        errors[index] = std::current_exception();
        if (advance.failure)
          *advance.failure = errors[index];
      }
      session.BindBank(-1);
    });
    if (!ran) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    for (std::size_t index = 0; index < advances.size(); ++index) {
      if (errors[index] && !advances[index].failure)
        std::rethrow_exception(errors[index]);
    }
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    return RequireRaon1State(state).session().SnapshotBytes();
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& raon1 = RequireRaon1State(state);
    const auto snap_t0 = std::chrono::steady_clock::now();
    Raon1SnapshotBytes bytes(raon1.session().SnapshotBytes());
    std::string error;
    if (!raon1.session().SaveSnapshot(bytes.span(), &error))
      throw std::runtime_error("Raon-1 snapshot failed: " + error);
    if (std::getenv("RAON1_SNAP_LOG") != nullptr)
      std::fprintf(stderr, "raon1: snapshot %.2f GB in %.1f ms\n",
                   static_cast<double>(bytes.size()) / 1e9,
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - snap_t0)
                       .count());
    return std::make_unique<Raon1TextRunnerSnapshot>(model_, std::move(bytes),
                                                     raon1.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* raon1_snapshot =
        dynamic_cast<const Raon1TextRunnerSnapshot*>(&snapshot);
    if (raon1_snapshot == nullptr ||
        raon1_snapshot->model.get() != model_.get())
      throw std::invalid_argument(
          "Raon-1 snapshot does not belong to this model");
    auto& restored = RequireRaon1State(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(raon1_snapshot->bytes.span(),
                                            &error)) {
      restored.Invalidate();
      throw std::runtime_error("Raon-1 snapshot restore failed: " + error);
    }
    restored.set_position(raon1_snapshot->position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    return RequireRaon1Snapshot(snapshot).bytes.size();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto& bytes = RequireRaon1Snapshot(snapshot).bytes;
    if (destination.size() != bytes.size()) {
      throw std::invalid_argument(
          "Raon-1 persistent snapshot serialization failed");
    }
    std::memcpy(destination.data(), bytes.data(), bytes.size());
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    sink(RequireRaon1Snapshot(snapshot).bytes.span());
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireRaon1State(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      restored.Invalidate();
      throw std::runtime_error("Raon-1 persistent snapshot restore failed: " +
                               error);
    }
    const std::uint32_t position = restored.session().Position();
    if (position == 0 || position > max_context_) {
      restored.Invalidate();
      throw std::runtime_error(
          "Raon-1 persistent snapshot restored an invalid position");
    }
    restored.set_position(position);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireRaon1State(state).position();
  }

private:
  [[nodiscard]] const Raon1TextRunnerSnapshot& RequireRaon1Snapshot(
      const TextRunnerSnapshot& snapshot) const {
    const auto* raon1 = dynamic_cast<const Raon1TextRunnerSnapshot*>(&snapshot);
    if (raon1 == nullptr || raon1->model.get() != model_.get())
      throw std::invalid_argument(
          "Raon-1 snapshot does not belong to this model");
    return *raon1;
  }

  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<Raon1Model> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  std::uint32_t max_context_;
  bool draft_{false};
  std::unique_ptr<tokenization::QwenChatTemplate> chat_;
};

constexpr std::string_view kLing32StateAbi = "ling32-rocm-session-v1";

using Ling32Model = models::ling32::gpu::Model;
using Ling32Session = models::ling32::gpu::Session;

std::vector<std::int32_t> Ling32EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const auto token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Ling-3.2 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class Ling32TextRunnerState final : public TextRunnerState {
public:
  Ling32TextRunnerState(const std::shared_ptr<Ling32Model>& model,
                        std::uint32_t max_context, bool mtp) {
    std::string error;
    session_ = model->CreateSession(max_context, &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Ling-3.2 session: " + error);
    }
    mtp_ = mtp;
    if (mtp)
      session_->EnableMtp();
  }

  void Invalidate() noexcept override {
    session_->Reset();
    if (mtp_)
      session_->EnableMtp();
  }

  [[nodiscard]] Ling32Session& session() const noexcept { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept {
    return session_->Position();
  }

private:
  std::unique_ptr<Ling32Session> session_;
  bool mtp_{false};
};

Ling32TextRunnerState& RequireLing32State(TextRunnerState& state) {
  auto* ling = dynamic_cast<Ling32TextRunnerState*>(&state);
  if (ling == nullptr)
    throw std::logic_error("text runner state is not Ling-3.2");
  return *ling;
}

const Ling32TextRunnerState& RequireLing32State(const TextRunnerState& state) {
  const auto* ling = dynamic_cast<const Ling32TextRunnerState*>(&state);
  if (ling == nullptr)
    throw std::logic_error("text runner state is not Ling-3.2");
  return *ling;
}

class Ling32TextRunner final : public HipTextModelRunner {
public:
  static constexpr std::size_t kPrefillChunk = 16384;

  Ling32TextRunner(std::shared_ptr<Ling32Model> model,
                   std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                   std::vector<std::int32_t> stop_tokens,
                   std::uint32_t max_context, bool mtp = false,
                   std::uint32_t mtp_drafts = 2)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        mtp_(mtp),
        mtp_drafts_(std::clamp<std::uint32_t>(mtp_drafts, 1, 7)) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "Ling-3.2-Air",
        .state_abi = std::string(kLing32StateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = false,
                .fork = false,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = mtp_,
                .prefix_reuse = true,
                .prefill_grid_tokens = kPrefillChunk,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = 0,
        .temporary_scratch_bytes = 0,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id), IsStop(id)};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<models::ling32::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      if (!message.images.empty())
        throw std::invalid_argument("Ling-3.2 does not support image input");
      messages.push_back({std::string(tokenization::ToString(message.role)),
                          message.content + message.framing_suffix,
                          message.thought,
                          {}});
      if (message.role == tokenization::ChatRole::kDeveloper)
        messages.back().role = "system";
      for (const auto& call : message.tool_calls) {
        models::ling32::ChatToolCall converted;
        converted.name = call.name;
        for (const auto& argument : call.arguments)
          converted.arguments.emplace_back(argument.name, argument.value);
        messages.back().tool_calls.push_back(std::move(converted));
      }
    }
    models::ling32::ChatTemplateOptions chat_options;
    chat_options.enable_thinking = ThinkingEnabled(request);
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      for (const auto& tool : request.tools)
        chat_options.tools.push_back({tool.name, tool.description,
                                      tool.parameters_json,
                                      tool.definition_json});
    }
    chat_options.require_tool_call =
        !chat_options.tools.empty() &&
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
    tokenization::TokenizerOptions options;
    options.parse_special_tokens = true;
    const std::string prompt =
        models::ling32::RenderPrompt(messages, chat_options);
    if (const char* dump = std::getenv("LING_DUMP_PROMPT")) {
      std::ofstream out(dump, std::ios::trunc);
      out << prompt;
    }
    return tokenizer_->Encode(prompt, options);
  }

  /// The server parses and constrains the Qwen XML call dialect.
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
  }

  /// Reasoning ends at `</think>` and also at a tool call.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>", "<tool_call>"}};
  }

  /// Ling's template has only a thinking switch, so effort scales the budget.
  [[nodiscard]] std::optional<std::size_t> DefaultReasoningBudget(
      ReasoningEffort effort) const override {
    switch (effort) {
      case ReasoningEffort::kLow:
        return 1024;
      case ReasoningEffort::kMedium:
        return 4096;
      case ReasoningEffort::kHigh:
        return 16384;
      case ReasoningEffort::kMinimal:
      case ReasoningEffort::kXHigh:
      case ReasoningEffort::kMax:
        return std::nullopt;
    }
    return std::nullopt;
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ThinkingEnabled(request)
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<Ling32TextRunnerState>(model_, max_context_, mtp_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (RequireLing32State(state).position() != prefix.size())
      throw std::logic_error(
          "Ling-3.2 reused prefix does not match checkpoint");
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& ling = RequireLing32State(state);
    if (offset != ling.position())
      throw std::logic_error("Ling-3.2 prefill offset does not match state");
    if (offset >= prompt.size())
      throw std::logic_error("Ling-3.2 prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    const auto chunk = Ling32EngineTokens(prompt.subspan(offset, consumed));
    std::string error;
    if (!ling.session().Append(chunk, &error)) {
      ling.Invalidate();
      throw std::runtime_error("Ling-3.2 prefill failed: " + error);
    }
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& ling = RequireLing32State(state);
    if (ling.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto& logits = ling.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Ling-3.2 token selection has no logits");
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (IsStop(token))
      return {.stop = true, .token = 0, .piece = {}};
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = std::string(tokenizer_->DecodeToken(token))};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& ling = RequireLing32State(state);
    const std::int32_t input = Ling32EngineTokens({&token, 1}).front();
    std::string error;
    if (!ling.session().Append({&input, 1}, &error)) {
      ling.Invalidate();
      throw std::runtime_error("Ling-3.2 decode failed: " + error);
    }
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  /// One MTP round: the frontier token, the model's own draft tokens, one
  /// verification pass over all of them, and the accepted prefix. Only plain
  /// greedy requests (no sampling, penalties or grammar) are speculated, so
  /// every emitted token is the argmax a plain decode would have chosen.
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& ling = RequireLing32State(state);
    if (!mtp_ || max_tokens < 2 ||
        !sampler.config().can_use_unmodified_argmax() ||
        ling.position() + mtp_drafts_ + 2 > max_context_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    auto first = SelectNext(state, sampler);
    if (first.stop)
      return {.selections = {}, .stop = true};
    auto& session = ling.session();
    std::string error;
    std::vector<std::int32_t> tokens{static_cast<std::int32_t>(first.token)};
    session.BeginDraft();
    std::int32_t seed = tokens.front();
    for (std::uint32_t draft = 0; draft < mtp_drafts_; ++draft) {
      if (!session.MtpAppend(seed, &error)) {
        ling.Invalidate();
        throw std::runtime_error("Ling-3.2 MTP draft failed: " + error);
      }
      const auto& draft_logits = session.MtpLogits();
      seed = static_cast<std::int32_t>(
          std::max_element(draft_logits.begin(), draft_logits.end()) -
          draft_logits.begin());
      tokens.push_back(seed);
    }
    std::vector<float> rows;
    if (!session.Verify(tokens, &rows, &error)) {
      ling.Invalidate();
      throw std::runtime_error("Ling-3.2 verify failed: " + error);
    }
    const std::size_t vocab = session.Logits().size();
    std::uint32_t keep = 0;
    while (keep < mtp_drafts_ && keep + 1 < max_tokens) {
      const float* row = rows.data() + static_cast<std::size_t>(keep) * vocab;
      const auto best =
          static_cast<std::int32_t>(std::max_element(row, row + vocab) - row);
      if (best != tokens[keep + 1] || IsStop(best))
        break;
      ++keep;
    }
    if (!session.Commit(keep, &error)) {
      ling.Invalidate();
      throw std::runtime_error("Ling-3.2 commit failed: " + error);
    }
    TextDecodeStep step;
    step.selections.push_back(std::move(first));
    for (std::uint32_t index = 1; index <= keep; ++index) {
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<TextRunnerToken>(tokens[index]),
           .piece = std::string(tokenizer_->DecodeToken(tokens[index]))});
    }
    step.draft_rounds = 1;
    step.draft_tokens = mtp_drafts_;
    step.draft_accepted_tokens = keep;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireLing32State(state).position();
  }

private:
  /// The official template thinks by default; the minimal effort turns it off.
  [[nodiscard]] static bool ThinkingEnabled(const ChatRequest& request) {
    if (request.reasoning.effort == ReasoningEffort::kMinimal)
      return false;
    return request.reasoning.enabled.value_or(true);
  }

  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<Ling32Model> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  bool mtp_;
  std::uint32_t mtp_drafts_;
};

constexpr std::string_view kInklingStateAbi = "inkling-rocm-session-v1";

using InklingModel = models::inkling::gpu::Model;
using InklingSession = models::inkling::gpu::Session;
using InklingSessionSnapshot = models::inkling::gpu::SessionSnapshot;

std::vector<std::int32_t> InklingEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const auto token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Inkling token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

// Maps the model's channel tokens to the reasoning and tool-call framing the
// shared response parsers read: `<|content_thinking|>` ... `<|end_message|>`
// becomes `<think>` ... `</think>`, and `<|content_invoke_tool_json|>{"name":
// ..,"args":{..}}<|end_message|>` becomes a native tool call.
class InklingOutputTranslator {
public:
  std::string Feed(std::string_view piece) {
    if (piece == "<|content_thinking|>") {
      phase_ = Phase::kThinking;
      return "<think>\n";
    }
    if (piece == "<|content_text|>") {
      phase_ = Phase::kText;
      return {};
    }
    if (piece == "<|content_invoke_tool_json|>") {
      phase_ = Phase::kTool;
      tool_.clear();
      return {};
    }
    if (piece == "<|end_message|>") {
      const Phase ended = phase_;
      phase_ = Phase::kNone;
      if (ended == Phase::kThinking) {
        // the model sometimes writes the closing tag itself
        const bool closed = think_closed_;
        think_closed_ = false;
        think_tail_.clear();
        return closed ? std::string() : std::string("\n</think>\n\n");
      }
      if (ended == Phase::kTool)
        return NativeCall();
      return {};
    }
    if (piece == "<|message_model|>" || piece == "<|message_tool|>") {
      phase_ = Phase::kHeader;
      return {};
    }
    if (piece.size() > 4 && piece.starts_with("<|") && piece.ends_with("|>"))
      return {};
    if (phase_ == Phase::kHeader)
      return {};
    if (phase_ == Phase::kTool) {
      tool_ += piece;
      return {};
    }
    if (phase_ == Phase::kThinking) {
      think_tail_ += piece;
      if (think_tail_.find("</think>") != std::string::npos)
        think_closed_ = true;
      if (think_tail_.size() > 8)
        think_tail_.erase(0, think_tail_.size() - 8);
    }
    return std::string(piece);
  }

private:
  enum class Phase : std::uint8_t { kNone, kHeader, kThinking, kText, kTool };

  [[nodiscard]] std::string NativeCall() const {
    try {
      const auto call = gufo::json::parse(tool_);
      const auto* name = call.find("name");
      if (name == nullptr || !name->is_string())
        return tool_;
      std::string out = "<tool_call>\n<function=" + name->get_str() + ">\n";
      if (const auto* args = call.find("args");
          args != nullptr && args->is_object()) {
        for (const auto& [key, value] : args->members()) {
          out += "<parameter=" + key + ">\n";
          out += value.is_string() ? value.get_str() : value.dump();
          out += "\n</parameter>\n";
        }
      }
      return out + "</function>\n</tool_call>";
    } catch (const std::exception&) {
      return tool_;
    }
  }

  Phase phase_{Phase::kNone};
  std::string tool_;
  std::string think_tail_;
  bool think_closed_{false};
};

std::vector<std::uint8_t> InklingCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    bool has_draft, std::uint32_t max_context, bool expert_nvfp4) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Inkling disk cache requires an artifact fingerprint");
  }
  if (has_draft && !IsSha256Hex(draft_fingerprint)) {
    throw std::invalid_argument(
        "Inkling DSpark disk cache requires a draft artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=inkling2\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact-inkling2-v1\n"
           << "chat_template=inkling-channels-v1\n"
           << "state_abi=" << kInklingStateAbi << '\n'
           << "payload_layout=inkling-session-snapshot-v"
           << models::inkling::gpu::SessionSnapshot::kPayloadVersion << '\n'
           << "context_tokens=" << max_context << '\n'
           << "expert_layers=" << (expert_nvfp4 ? "nvfp4" : "source") << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (has_draft) {
    identity << "draft_backend=inkling-dspark-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << draft_fingerprint << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

class InklingTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  InklingTextRunnerSnapshot(std::shared_ptr<InklingModel> model,
                            std::unique_ptr<InklingSessionSnapshot> snapshot,
                            std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr
               ? 0
               : static_cast<std::size_t>(snapshot->SizeBytes());
  }

  std::shared_ptr<InklingModel> model;
  std::unique_ptr<InklingSessionSnapshot> snapshot;
  std::size_t position;
};

class InklingTextRunnerState final : public TextRunnerState {
public:
  InklingTextRunnerState(const std::shared_ptr<InklingModel>& model,
                         std::uint32_t max_context) {
    std::string error;
    session_ = model->CreateSession(max_context + 0, &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Inkling session: " + error);
    }
  }

  void Invalidate() noexcept override {
    session_->Reset();
    position_ = 0;
    ClearLookup();
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] InklingSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  /// Running mean of tokens produced per drafted step; steers drafting.
  double draft_yield{2.0};
  std::size_t plain_steps{0};
  InklingOutputTranslator translator;
  /// Prompt lookup: copies of earlier text in this session are proposed as
  /// drafts. `committed` holds the engine tokens whose state is in the
  /// session (empty after a restore until the next prefill supplies them).
  speculative::PromptLookup<std::int32_t> lookup;
  std::vector<std::int32_t> committed;
  std::size_t lookup_start{0};
  std::size_t lookup_proposed{0};
  bool lookup_active{false};
  void ClearLookup() {
    lookup.Clear();
    committed.clear();
    lookup_active = false;
  }

private:
  std::unique_ptr<InklingSession> session_;
  std::size_t position_{0};
};

InklingTextRunnerState& RequireInklingState(TextRunnerState& state) {
  auto* inkling = dynamic_cast<InklingTextRunnerState*>(&state);
  if (inkling == nullptr)
    throw std::logic_error("text runner state is not Inkling");
  return *inkling;
}

const InklingTextRunnerState& RequireInklingState(
    const TextRunnerState& state) {
  const auto* inkling = dynamic_cast<const InklingTextRunnerState*>(&state);
  if (inkling == nullptr)
    throw std::logic_error("text runner state is not Inkling");
  return *inkling;
}

class InklingTextRunner final : public HipTextModelRunner {
public:
  static constexpr std::size_t kPrefillChunk = 8192;
  static constexpr std::size_t kWarmupTokens = 8192;

  // Drafted steps verify keep + 1 rows, where keep is the leading run of draft
  // slots whose top-1 probability reaches kDraftConfidence (about 94% of those
  // are accepted; each extra verify row costs about 7 ms).
  static constexpr std::size_t kMaxDraftWidth = 7;
  static constexpr float kDraftConfidence = 0.75F;
  // Below this many tokens per drafted step plain decode is faster.
  static constexpr double kMinDraftYield = 1.2;
  static constexpr double kYieldSmoothing = 0.25;
  static constexpr std::size_t kProbeInterval = 8;

  InklingTextRunner(std::shared_ptr<InklingModel> model,
                    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                    std::vector<std::int32_t> stop_tokens,
                    std::uint32_t max_context, std::size_t draft_width = 0,
                    std::string artifact_fingerprint = {},
                    std::string draft_fingerprint = {})
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        draft_width_(std::min(draft_width, kMaxDraftWidth)) {
    if (!artifact_fingerprint.empty()) {
      const char* source = std::getenv("INKLING_EXPERT_NVFP4");
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = InklingCompatibilityIdentity(
              artifact_fingerprint, draft_width_ > 0 ? draft_fingerprint : "",
              draft_width_ > 0, max_context_,
              source == nullptr || source[0] != '0'),
          .payload_version =
              models::inkling::gpu::SessionSnapshot::kPayloadVersion,
      };
    }
    MeasureSessionBytes();
    Warmup();
  }

  // Resource admission needs an upfront per-request state estimate; the
  // engine has no closed-form size (KV plus banked NPU scratch vary with
  // config), so probe it once with a throwaway session of the real size.
  void MeasureSessionBytes() {
    std::string error;
    auto probe = model_->CreateSession(max_context_ + 0, &error);
    if (probe == nullptr) {
      Logger::Warn("loader", "event=session_probe_failed reason=" + error);
      return;
    }
    if (draft_width_ > 0)
      probe->PrepareDraft();
    session_bytes_ = probe->AllocatedBytes();
  }

  void Warmup() const {
    // The first prefill repacks every layer's experts to int4 (about 12 GB):
    // doing it at load keeps the footprint fixed and the first request fast.
    // GUFO_WARMUP=0 skips it.
    const char* disabled = std::getenv("GUFO_WARMUP");
    if (disabled != nullptr && disabled[0] == '0')
      return;
    try {
      const std::size_t room = max_context_ > 128 ? max_context_ - 128 : 0;
      const std::size_t length = std::min<std::size_t>(kWarmupTokens, room);
      if (length < 1024)
        return;
      const auto started = std::chrono::steady_clock::now();
      std::string error;
      auto session = model_->CreateSession(
          static_cast<std::uint32_t>(length + 16), &error);
      if (session == nullptr) {
        Logger::Warn("loader", "event=warmup_skipped reason=" + error);
        return;
      }
      const auto unit = tokenizer_->Encode(
          "The quick brown fox jumps over the lazy dog while the engine warms "
          "its kernels. ");
      if (unit.empty())
        return;
      std::vector<std::int32_t> prompt;
      prompt.reserve(length);
      for (std::size_t i = 0; i < length; ++i)
        prompt.push_back(static_cast<std::int32_t>(unit[i % unit.size()]));
      if (!session->Append(prompt, &error)) {
        Logger::Warn("loader", "event=warmup_failed reason=" + error);
        return;
      }
      for (int step = 0; step < 4; ++step) {
        const std::int32_t next = 1;
        if (!session->Append({&next, 1}, &error))
          break;
      }
      const auto elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
      Logger::Info("loader",
                   "event=warmup_completed tokens=" + std::to_string(length) +
                       " elapsed_s=" + std::to_string(elapsed));
    } catch (const std::exception& failure) {
      Logger::Warn("loader",
                   std::string("event=warmup_failed reason=") + failure.what());
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "Inkling 2 Mini",
        .state_abi = std::string(kInklingStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = draft_width_ > 0,
                .batched_multi_token_decode = draft_width_ > 0,
                .batched_multi_token_decode_max_width =
                    draft_width_ > 0 ? InklingModel::kMaxDecodeBatch : 0,
                .prefix_reuse = true,
                .prefill_grid_tokens = 8192,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = session_bytes_,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] bool ToolsHandledByTemplate() const override { return true; }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    // Inkling engine rows for separate conversations share one forward pass:
    // the weights are read once and each row keeps its own cache, positions
    // and histories. With a drafter, DecodeBatch verifies every lane's draft
    // in that same pass.
    for (std::size_t width = 2; width <= InklingModel::kMaxDecodeBatch;
         ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id), IsStop(id)};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return tokenizer_->Encode(text);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<models::inkling::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      if (!message.images.empty())
        throw std::invalid_argument("Inkling does not support image input");
      messages.push_back({std::string(tokenization::ToString(message.role)),
                          message.content + message.framing_suffix,
                          message.thought,
                          message.name,
                          message.tool_call_id,
                          {}});
      if (message.role == tokenization::ChatRole::kDeveloper)
        messages.back().role = "developer";
      for (const auto& call : message.tool_calls) {
        auto args = gufo::json::Value::object();
        for (const auto& argument : call.arguments) {
          if (argument.is_string) {
            args[argument.name] = argument.value;
            continue;
          }
          try {
            args[argument.name] = gufo::json::parse(argument.value);
          } catch (const std::exception&) {
            args[argument.name] = argument.value;
          }
        }
        messages.back().tool_calls.push_back({call.id, call.name, args.dump()});
      }
    }
    models::inkling::ChatTemplateOptions chat_options;
    chat_options.enable_thinking = request.reasoning.enabled.value_or(true);
    if (request.reasoning.effort) {
      switch (*request.reasoning.effort) {
        case ReasoningEffort::kMinimal:
          chat_options.effort = "0.1";
          break;
        case ReasoningEffort::kLow:
          chat_options.effort = "0.2";
          break;
        case ReasoningEffort::kMedium:
          chat_options.effort = "0.7";
          break;
        case ReasoningEffort::kHigh:
          chat_options.effort = "0.9";
          break;
        case ReasoningEffort::kXHigh:
        case ReasoningEffort::kMax:
          chat_options.effort = "0.99";
          break;
      }
    }
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      for (const auto& tool : request.tools)
        chat_options.tools.push_back(
            {tool.name, tool.description, tool.parameters_json});
    }
    tokenization::TokenizerOptions options;
    options.parse_special_tokens = true;
    return tokenizer_->Encode(
        models::inkling::RenderPrompt(messages, chat_options), options);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<InklingTextRunnerState>(model_, max_context_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (RequireInklingState(state).position() != prefix.size())
      throw std::logic_error("Inkling reused prefix does not match checkpoint");
    RequireInklingState(state).translator = {};
    RequireInklingState(state).lookup.BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& inkling = RequireInklingState(state);
    if (offset != inkling.position())
      throw std::logic_error("Inkling prefill offset does not match state");
    inkling.translator = {};
    if (offset >= prompt.size())
      throw std::logic_error("Inkling prefill has no remaining input");
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, kPrefillChunk});
    const auto chunk = InklingEngineTokens(prompt.subspan(offset, consumed));
    if (offset == 0)
      inkling.lookup.BeginRequest();
    if (inkling.committed.size() != offset) {
      // after a restore the session's tokens are the prompt's cached prefix
      inkling.committed = InklingEngineTokens(prompt.first(offset));
      inkling.lookup.Clear();
      inkling.lookup.BeginRequest();
    }
    std::string error;
    if (!inkling.session().Append(chunk, &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling prefill failed: " + error);
    }
    inkling.committed.insert(inkling.committed.end(), chunk.begin(),
                             chunk.end());
    inkling.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& inkling = RequireInklingState(state);
    if (inkling.position() >= max_context_)
      return {.stop = true, .piece = {}};
    std::int32_t token = inkling.session().Argmax();
    if (!sampler.CanSelectArgmax(static_cast<sampling::TokenId>(token))) {
      const auto logits = inkling.session().Logits();
      if (logits.empty())
        throw std::runtime_error("Inkling token selection has no logits");
      token = static_cast<std::int32_t>(sampler.Sample(logits));
    }
    if (IsStop(token))
      return {.stop = true, .token = 0, .piece = {}};
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = [&] {
              auto peek = inkling.translator;
              return peek.Feed(tokenizer_->DecodeToken(token));
            }()};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& inkling = RequireInklingState(state);
    const std::int32_t input = InklingEngineTokens({&token, 1}).front();
    std::string error;
    if (!inkling.session().Append({&input, 1}, &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling decode failed: " + error);
    }
    inkling.set_position(inkling.position() + 1);
    if (inkling.committed.size() + 1 == inkling.position())
      inkling.committed.push_back(input);
    inkling.translator.Feed(tokenizer_->DecodeToken(token));
  }

  /// Plain decode for several conversations in one forward pass. The
  /// scheduler has already sampled each lane's token; this appends them
  /// together, so the model reads every weight once for all lanes.
  void AdvanceBatch(std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 ||
        advances.size() > InklingModel::kMaxDecodeBatch) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    struct Lane {
      const TextRunnerAdvance* advance;
      InklingTextRunnerState* inkling;
      std::int32_t input;
    };
    std::vector<Lane> lanes;
    lanes.reserve(advances.size());
    for (const auto& advance : advances) {
      try {
        auto& inkling = RequireInklingState(advance.state.get());
        const std::int32_t input =
            InklingEngineTokens({&advance.token, 1}).front();
        lanes.push_back({&advance, &inkling, input});
      } catch (...) {
        if (advance.failure == nullptr)
          throw;
        *advance.failure = std::current_exception();
      }
    }
    if (lanes.size() < 2) {
      AdvanceLanesIndividually(lanes);
      return;
    }
    std::vector<InklingSession*> sessions;
    std::vector<std::int32_t> inputs;
    sessions.reserve(lanes.size());
    inputs.reserve(lanes.size());
    for (const auto& lane : lanes) {
      sessions.push_back(&lane.inkling->session());
      inputs.push_back(lane.input);
    }
    std::string error;
    if (!model_->DecodeBatch(sessions, inputs, &error)) {
      // Validation runs before any state changes, so falling back lane by
      // lane here cannot double-append.
      if (std::getenv("INKLING_BATCH_DEBUG") != nullptr)
        std::fprintf(stderr, "[inkling-batch] rejected %zu lanes: %s\n",
                     lanes.size(), error.c_str());
      AdvanceLanesIndividually(lanes);
      return;
    }
    for (const auto& lane : lanes) {
      lane.inkling->set_position(lane.inkling->position() + 1);
      lane.inkling->translator.Feed(
          tokenizer_->DecodeToken(lane.advance->token));
    }
  }

  template <typename LaneRange>
  void AdvanceLanesIndividually(const LaneRange& lanes) const {
    for (const auto& lane : lanes) {
      try {
        Advance(*lane.inkling, lane.advance->token);
      } catch (const std::exception& e) {
        if (std::getenv("INKLING_BATCH_DEBUG") != nullptr)
          std::fprintf(stderr, "[inkling-batch] lane failed: %s\n", e.what());
        if (lane.advance->failure == nullptr)
          throw;
        *lane.advance->failure = std::current_exception();
      } catch (...) {
        if (std::getenv("INKLING_BATCH_DEBUG") != nullptr)
          std::fprintf(stderr, "[inkling-batch] lane failed: unknown\n");
        if (lane.advance->failure == nullptr)
          throw;
        *lane.advance->failure = std::current_exception();
      }
    }
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& inkling = RequireInklingState(state);
    if (draft_width_ == 0 || max_tokens < 2 ||
        inkling.position() + 2 > max_context_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    const bool lookup_ready = inkling.committed.size() == inkling.position();
    const bool plain_turn = inkling.draft_yield < kMinDraftYield &&
                            ++inkling.plain_steps % kProbeInterval != 0;
    if (plain_turn && !lookup_ready) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    std::size_t width = std::min<std::size_t>(
        {draft_width_, max_tokens - 1, max_context_ - inkling.position() - 1});
    auto& session = inkling.session();
    sampling::SamplerState working = sampler;
    const auto pick = [&](std::int32_t greedy, std::uint32_t row,
                          bool last) -> std::int32_t {
      if (working.CanSelectArgmax(static_cast<sampling::TokenId>(greedy)))
        return greedy;
      return static_cast<std::int32_t>(
          working.Sample(last ? session.Logits() : session.Logits(row)));
    };
    const std::int32_t anchor = pick(session.Argmax(), 0, true);
    if (IsStop(anchor))
      return {.selections = {}, .stop = true};
    std::vector<std::int32_t> block(width + 1, anchor);
    std::vector<float> confidence(width);
    std::string error;
    std::size_t keep = 0;
    inkling.lookup_active = false;
    if (lookup_ready) {
      keep = TryCopy(inkling, anchor, sampler.config().temperature > 0.0F,
                     {block.data() + 1, width});
      inkling.lookup_active = keep > 0;
    }
    if (keep == 0) {
      if (plain_turn)
        return TextModelRunner::DecodeStep(state, max_tokens, sampler);
      if (!session.Draft(anchor, {block.data() + 1, width}, confidence,
                         kDraftConfidence)) {
        return TextModelRunner::DecodeStep(state, max_tokens, sampler);
      }
      while (keep < width && confidence[keep] >= kDraftConfidence)
        ++keep;
      if (keep == 0) {
        inkling.draft_yield += kYieldSmoothing * (1.0 - inkling.draft_yield);
        return TextModelRunner::DecodeStep(state, max_tokens, sampler);
      }
    }
    width = keep;
    block.resize(width + 1);
    if (!session.AppendAll(block, &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling verification failed: " + error);
    }
    TextDecodeStep step;
    step.selections.push_back(
        {.stop = false,
         .token = static_cast<TextRunnerToken>(anchor),
         .piece = inkling.translator.Feed(tokenizer_->DecodeToken(anchor))});
    working.Accept(static_cast<sampling::TokenId>(anchor));
    std::size_t kept = 1;
    bool stopped = false;
    for (std::size_t i = 0; i < width; ++i) {
      const std::int32_t sampled =
          pick(session.Argmax(static_cast<std::uint32_t>(i)),
               static_cast<std::uint32_t>(i), false);
      if (sampled != block[i + 1]) {
        stopped = IsStop(sampled);
        break;
      }
      if (IsStop(sampled)) {
        stopped = true;
        break;
      }
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<TextRunnerToken>(sampled),
           .piece = inkling.translator.Feed(tokenizer_->DecodeToken(sampled))});
      working.Accept(static_cast<sampling::TokenId>(sampled));
      ++kept;
    }
    session.KeepRows(static_cast<std::uint32_t>(kept));
    inkling.set_position(inkling.position() + kept);
    if (inkling.committed.size() + kept == inkling.position()) {
      inkling.committed.insert(
          inkling.committed.end(), block.begin(),
          block.begin() + static_cast<std::ptrdiff_t>(kept));
    } else {
      inkling.committed.clear();
    }
    if (inkling.lookup_active) {
      inkling.lookup.Observe(inkling.lookup_start, inkling.lookup_proposed,
                             kept - 1);
      step.suffix_draft_tokens = width;
      step.suffix_accepted_tokens = kept - 1;
    }
    sampler.CopyDrawStateFrom(working);
    step.stop = stopped;
    step.draft_rounds = 1;
    step.draft_tokens = width;
    step.draft_accepted_tokens = kept - 1;
    inkling.draft_yield +=
        kYieldSmoothing * (static_cast<double>(kept) - inkling.draft_yield);
    return step;
  }

  /// Proposes a copy of earlier session text when the end of the context
  /// (committed tokens plus the anchor) matches it; returns the tokens written.
  [[nodiscard]] std::size_t TryCopy(InklingTextRunnerState& inkling,
                                    std::int32_t anchor, bool sampled,
                                    std::span<std::int32_t> out) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    static const bool enabled = std::getenv("INKLING_LOOKUP") == nullptr ||
                                std::getenv("INKLING_LOOKUP")[0] != '0';
    const std::size_t size = inkling.committed.size();
    if (!enabled || out.empty() || size != inkling.position() ||
        !inkling.lookup.Step(size))
      return 0;
    const std::size_t minimum =
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch;
    inkling.lookup.Extend(inkling.committed, sampled);
    const std::int32_t tail[1] = {anchor};
    const auto match = inkling.lookup.Find(inkling.committed, tail, minimum);
    if (match.length == 0)
      return 0;
    const auto vocab =
        static_cast<std::int32_t>(model_->config().vocab_unpadded);
    std::size_t count = 0;
    for (std::size_t source = match.start; count < out.size(); ++source) {
      const std::int32_t token = source < size    ? inkling.committed[source]
                                 : source == size ? anchor
                                                  : out[source - size - 1];
      if (token < 0 || token >= vocab || IsStop(token))
        break;
      out[count++] = token;
    }
    if (count == 0)
      return 0;
    inkling.lookup_start = match.start;
    inkling.lookup_proposed = count;
    return count;
  }

  /// Speculative decode for several conversations: each lane drafts on its
  /// own, then every lane's anchor + draft rows are verified in one forward
  /// pass. Lane decisions (plain vs drafted, sampling, acceptance) mirror
  /// DecodeStep exactly, so a batched lane emits what it would alone.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (draft_width_ == 0 || decodes.size() < 2 ||
        decodes.size() > InklingModel::kMaxDecodeBatch)
      return TextModelRunner::DecodeBatch(decodes);
    struct Lane {
      std::size_t index;
      InklingTextRunnerState* inkling;
      sampling::SamplerState* sampler;
      std::optional<sampling::SamplerState> working;  // drafted lanes only
      std::optional<TextDecodeSelection> plain;       // plain lanes only
      std::vector<std::int32_t> block;
    };
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<Lane> lanes;
    lanes.reserve(decodes.size());
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        auto& inkling = RequireInklingState(decodes[i].state.get());
        auto& sampler = decodes[i].sampler.get();
        const std::size_t max_tokens = decodes[i].max_tokens;
        if (max_tokens == 0)
          throw std::invalid_argument(
              "text runner decode step budget must be at least one token");
        const auto plain_lane = [&]() {
          auto selection = SelectNext(inkling, sampler);
          if (selection.stop) {
            steps[i].stop = true;
            return;
          }
          const std::int32_t input =
              InklingEngineTokens({&selection.token, 1}).front();
          lanes.push_back({i, &inkling, &sampler, std::nullopt,
                           std::move(selection), {input}});
        };
        if (max_tokens < 2 || inkling.position() + 2 > max_context_) {
          plain_lane();
          continue;
        }
        if (inkling.draft_yield < kMinDraftYield &&
            ++inkling.plain_steps % kProbeInterval != 0) {
          plain_lane();
          continue;
        }
        std::size_t width = std::min<std::size_t>(
            {draft_width_, max_tokens - 1,
             max_context_ - inkling.position() - 1});
        auto& session = inkling.session();
        sampling::SamplerState working = sampler;
        std::int32_t anchor = session.Argmax();
        if (!working.CanSelectArgmax(static_cast<sampling::TokenId>(anchor)))
          anchor = static_cast<std::int32_t>(working.Sample(session.Logits()));
        if (IsStop(anchor)) {
          steps[i].stop = true;
          continue;
        }
        std::vector<std::int32_t> block(width + 1, anchor);
        std::vector<float> confidence(width);
        if (!session.Draft(anchor, {block.data() + 1, width}, confidence,
                           kDraftConfidence)) {
          plain_lane();
          continue;
        }
        std::size_t keep = 0;
        while (keep < width && confidence[keep] >= kDraftConfidence)
          ++keep;
        if (keep == 0) {
          inkling.draft_yield += kYieldSmoothing * (1.0 - inkling.draft_yield);
          plain_lane();
          continue;
        }
        block.resize(keep + 1);
        lanes.push_back({i, &inkling, &sampler, std::move(working),
                         std::nullopt, std::move(block)});
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    if (lanes.empty())
      return steps;

    std::string error;
    bool ok = true;
    if (lanes.size() == 1) {
      ok = lanes[0].inkling->session().AppendAll(lanes[0].block, &error);
    } else {
      std::vector<InklingSession*> sessions;
      std::vector<std::uint32_t> rows;
      std::vector<std::int32_t> tokens;
      for (const auto& lane : lanes) {
        sessions.push_back(&lane.inkling->session());
        rows.push_back(static_cast<std::uint32_t>(lane.block.size()));
        tokens.insert(tokens.end(), lane.block.begin(), lane.block.end());
      }
      ok = model_->StepBatch(sessions, rows, tokens, &error);
    }
    if (!ok) {
      if (std::getenv("INKLING_BATCH_DEBUG") != nullptr)
        std::fprintf(stderr, "[inkling-batch] verify batch of %zu failed: %s\n",
                     lanes.size(), error.c_str());
      for (auto& lane : lanes) {
        lane.inkling->Invalidate();
        steps[lane.index].failure = std::make_exception_ptr(
            std::runtime_error("Inkling batched verification failed: " + error));
      }
      return steps;
    }

    for (auto& lane : lanes) {
      auto& step = steps[lane.index];
      auto& inkling = *lane.inkling;
      step.execution_plan = {
          .kind = lanes.size() > 1 ? TextExecutionPlanKind::kBatched
                                   : TextExecutionPlanKind::kSerial,
          .physical_width = lanes.size(),
      };
      if (lane.plain) {
        inkling.set_position(inkling.position() + 1);
        inkling.translator.Feed(tokenizer_->DecodeToken(lane.block[0]));
        step.selections.push_back(std::move(*lane.plain));
        continue;
      }
      auto& session = inkling.session();
      auto& working = *lane.working;
      const std::size_t width = lane.block.size() - 1;
      const std::int32_t anchor = lane.block[0];
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<TextRunnerToken>(anchor),
           .piece = inkling.translator.Feed(tokenizer_->DecodeToken(anchor))});
      working.Accept(static_cast<sampling::TokenId>(anchor));
      std::size_t kept = 1;
      bool stopped = false;
      for (std::size_t r = 0; r < width; ++r) {
        const auto row = static_cast<std::uint32_t>(r);
        std::int32_t sampled = session.Argmax(row);
        if (!working.CanSelectArgmax(static_cast<sampling::TokenId>(sampled)))
          sampled = static_cast<std::int32_t>(working.Sample(session.Logits(row)));
        if (sampled != lane.block[r + 1]) {
          stopped = IsStop(sampled);
          break;
        }
        if (IsStop(sampled)) {
          stopped = true;
          break;
        }
        step.selections.push_back(
            {.stop = false,
             .token = static_cast<TextRunnerToken>(sampled),
             .piece = inkling.translator.Feed(tokenizer_->DecodeToken(sampled))});
        working.Accept(static_cast<sampling::TokenId>(sampled));
        ++kept;
      }
      session.KeepRows(static_cast<std::uint32_t>(kept));
      inkling.set_position(inkling.position() + kept);
      lane.sampler->CopyDrawStateFrom(working);
      step.stop = stopped;
      step.draft_rounds = 1;
      step.draft_tokens = width;
      step.draft_accepted_tokens = kept - 1;
      inkling.draft_yield +=
          kYieldSmoothing * (static_cast<double>(kept) - inkling.draft_yield);
    }
    return steps;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    return static_cast<std::size_t>(
        RequireInklingState(state).session().SnapshotBytes());
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& inkling = RequireInklingState(state);
    std::string error;
    auto snapshot = inkling.session().SaveSnapshot(&error);
    if (snapshot == nullptr)
      throw std::runtime_error("Inkling snapshot failed: " + error);
    return std::make_unique<InklingTextRunnerSnapshot>(
        model_, std::move(snapshot), inkling.position());
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> SnapshotForPersistence(
      const TextRunnerState& state) const override {
    return Snapshot(state);
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* restored =
        dynamic_cast<const InklingTextRunnerSnapshot*>(&snapshot);
    if (restored == nullptr || restored->model.get() != model_.get() ||
        restored->snapshot == nullptr) {
      throw std::invalid_argument(
          "Inkling snapshot does not belong to this model");
    }
    auto& inkling = RequireInklingState(state);
    std::string error;
    if (!inkling.session().RestoreSnapshot(*restored->snapshot, &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling snapshot restore failed: " + error);
    }
    inkling.set_position(restored->position);
    inkling.translator = {};
    inkling.ClearLookup();
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    return static_cast<std::size_t>(
        RequireInklingSnapshot(snapshot).snapshot->PayloadBytes());
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto& inkling = RequireInklingSnapshot(snapshot);
    if (destination.size() != inkling.snapshot->PayloadBytes() ||
        !inkling.snapshot->CopyPayloadTo(destination)) {
      throw std::invalid_argument(
          "Inkling persistent snapshot serialization failed");
    }
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    RequireInklingSnapshot(snapshot).snapshot->StreamPayload(sink);
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& inkling = RequireInklingState(state);
    std::string error;
    if (!inkling.session().RestoreSnapshot(payload, &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling persistent restore failed: " + error);
    }
    inkling.set_position(inkling.session().Position());
    inkling.translator = {};
    inkling.ClearLookup();
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireInklingState(state).position();
  }

private:
  [[nodiscard]] const InklingTextRunnerSnapshot& RequireInklingSnapshot(
      const TextRunnerSnapshot& snapshot) const {
    const auto* inkling =
        dynamic_cast<const InklingTextRunnerSnapshot*>(&snapshot);
    if (inkling == nullptr || inkling->model.get() != model_.get() ||
        inkling->snapshot == nullptr) {
      throw std::invalid_argument(
          "Inkling snapshot does not belong to this model");
    }
    return *inkling;
  }

  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<InklingModel> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  std::size_t draft_width_{0};
  std::size_t session_bytes_{0};
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

constexpr std::string_view kGlmStateAbi = "glm53-flash-rocm-session-v1";
// Context served when none is requested; a session needs about 12 KB per token.
constexpr std::uint32_t kGlmDefaultContext = 131072;

using GlmModel = models::glm53_flash::Model;
using GlmSession = models::glm53_flash::Session;

std::vector<std::int32_t> GlmEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("GLM-5.3 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

std::vector<std::uint8_t> GlmCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    bool has_draft, std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "GLM-5.3 disk cache requires an artifact fingerprint");
  }
  if (has_draft && !IsSha256Hex(draft_fingerprint)) {
    throw std::invalid_argument(
        "GLM-5.3 DFlash disk cache requires a draft artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=glm53-flash\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact-glm-control-tokens-v1\n"
           << "chat_template=glm53-compiled-v1\n"
           << "state_abi=" << kGlmStateAbi << '\n'
           << "payload_layout=glm53-rocm-session-snapshot-v"
           << models::glm53_flash::Session::kSnapshotPayloadVersion << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "adapters=none\n";
  if (has_draft) {
    identity << "draft_backend=glm53-dflash2-history-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << draft_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

class GlmTextRunnerState final : public TextRunnerState {
public:
  GlmTextRunnerState(const std::shared_ptr<GlmModel>& model,
                     std::uint32_t max_context, bool use_draft) {
    std::string error;
    session_ = model->CreateSession(
        use_draft ? gufo::core::SessionMode::kSpeculative
                  : gufo::core::SessionMode::kAutoregressive,
        max_context, &error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create GLM-5.3 session: " + error);
    }
  }

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    session_->Reset();
    position_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] GlmSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<GlmSession> session_;
  std::size_t position_{0};
};

class GlmTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  GlmTextRunnerSnapshot(
      std::shared_ptr<GlmModel> model,
      std::unique_ptr<models::glm53_flash::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    if (snapshot == nullptr ||
        snapshot->SizeBytes() > static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
      return 0;
    }
    return static_cast<std::size_t>(snapshot->SizeBytes());
  }

  std::shared_ptr<GlmModel> model;
  std::unique_ptr<models::glm53_flash::SessionSnapshot> snapshot;
  std::size_t position;
};

GlmTextRunnerState& RequireGlmState(TextRunnerState& state) {
  auto* glm = dynamic_cast<GlmTextRunnerState*>(&state);
  if (glm == nullptr) {
    throw std::logic_error("text runner state is not GLM-5.3");
  }
  return *glm;
}

const GlmTextRunnerState& RequireGlmState(const TextRunnerState& state) {
  const auto* glm = dynamic_cast<const GlmTextRunnerState*>(&state);
  if (glm == nullptr) {
    throw std::logic_error("text runner state is not GLM-5.3");
  }
  return *glm;
}

models::glm53_flash::ChatRenderOptions GlmRenderOptions(
    const ChatRequest& request) {
  return models::glm53_flash::RenderOptionsFor(request.reasoning);
}

class GlmTextRunner final : public HipTextModelRunner {
public:
  GlmTextRunner(std::shared_ptr<GlmModel> model, std::uint32_t max_context,
                bool use_draft, std::string artifact_fingerprint = {},
                std::string draft_fingerprint = {})
      : model_(std::move(model)),
        max_context_(max_context),
        use_draft_(use_draft) {
    if (!artifact_fingerprint.empty()) {
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = GlmCompatibilityIdentity(
              artifact_fingerprint,
              use_draft_ ? draft_fingerprint : std::string{}, use_draft_,
              max_context_, model_->MaxDraftTokens()),
          .payload_version =
              models::glm53_flash::Session::kSnapshotPayloadVersion,
      };
    }
    Warmup();
  }

  /// One throwaway prefill of a full bank pair plus a few decode steps, so the
  /// first real request does not pay for lazy kernel, graph and NPU start-up.
  /// GUFO_WARMUP=0 skips it.
  void Warmup() const {
    const char* disabled = std::getenv("GUFO_WARMUP");
    if (disabled != nullptr && disabled[0] == '0')
      return;
    try {
      constexpr std::size_t kTail = 64;
      const std::size_t room = max_context_ > 128 ? max_context_ - 128 : 0;
      const std::size_t length =
          std::min<std::size_t>(model_->PrefillCapacity() + kTail, room);
      if (length < kTail)
        return;
      const auto started = std::chrono::steady_clock::now();
      std::string error;
      auto session = model_->CreateSession(
          use_draft_ ? gufo::core::SessionMode::kSpeculative
                     : gufo::core::SessionMode::kAutoregressive,
          max_context_, &error);
      if (session == nullptr) {
        Logger::Warn("loader", "event=warmup_skipped reason=" + error);
        return;
      }
      const auto unit = model_->Tokenize(
          "The quick brown fox jumps over the lazy dog while the engine warms "
          "its kernels. ");
      if (unit.empty())
        return;
      std::vector<std::int32_t> prompt;
      prompt.reserve(length);
      for (std::size_t i = 0; i < length; ++i)
        prompt.push_back(unit[i % unit.size()]);
      if (!session->Sync(prompt, &error)) {
        Logger::Warn("loader", "event=warmup_failed reason=" + error);
        return;
      }
      sampling::SamplerState sampler;
      for (int step = 0; step < 4; ++step) {
        GlmSession::DecodeResult decoded;
        if (!session->DecodeStep(use_draft_ ? model_->MaxDraftTokens() + 1 : 1,
                                 sampler, &decoded, &error, false))
          break;
      }
      const auto elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
      Logger::Info("loader",
                   "event=warmup_completed tokens=" + std::to_string(length) +
                       " elapsed_s=" + std::to_string(elapsed));
    } catch (const std::exception& failure) {
      Logger::Warn("loader",
                   std::string("event=warmup_failed reason=") + failure.what());
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kGlmStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_draft_,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 0,
                .prefix_reuse = true,
                .in_pass_checkpoint = false,
                .prefill_grid_tokens = model_->PrefillCapacity(),
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(
            use_draft_ ? gufo::core::SessionMode::kSpeculative
                       : gufo::core::SessionMode::kAutoregressive,
            max_context_),
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->tokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id),
              model_->IsStopToken(static_cast<std::int32_t>(id))};
        });
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto tokens = model_->Tokenize(text);
    return {tokens.begin(), tokens.end()};
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    for (const auto& message : request.messages) {
      if (!message.images.empty()) {
        throw std::invalid_argument("GLM-5.3 does not support image input");
      }
    }
    const auto text = models::glm53_flash::RenderChat(
        request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        GlmRenderOptions(request));
    const auto tokens = model_->Tokenize(text);
    if (tokens.empty() || tokens.size() >= max_context_) {
      return std::nullopt;
    }
    return std::vector<TextRunnerToken>(tokens.begin(), tokens.end());
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto prepared = TextModelRunner::PreparePrompt(request);
    if (prepared) {
      // The generation prefix (`<|assistant|><think>`) is not what the next
      // turn replays for this reply, so the reusable frontier ends where a
      // further user message would diverge from it.
      auto continuation = request;
      continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
      const auto continued = RenderAndTokenize(continuation);
      if (continued) {
        prepared->cache_prefix_tokens = static_cast<std::size_t>(
            std::mismatch(prepared->tokens.begin(), prepared->tokens.end(),
                          continued->begin(), continued->end())
                .first -
            prepared->tokens.begin());
      }
    }
    return prepared;
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return GlmRenderOptions(request).thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<GlmTextRunnerState>(model_, max_context_,
                                                use_draft_);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& glm = RequireGlmState(state);
    if (glm.position() != prefix.size()) {
      throw std::logic_error("GLM-5.3 reused prefix does not match checkpoint");
    }
    glm.session().ResetDraftPolicy();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& glm = RequireGlmState(state);
    if (offset != glm.position()) {
      throw std::logic_error(
          "GLM-5.3 prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("GLM-5.3 prefill has no remaining input");
    }
    const std::size_t consumed = std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, model_->PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = GlmEngineTokens(prompt.first(next_position));
    std::string error;
    if (!glm.session().Sync(prefix, &error)) {
      glm.set_position(0);
      throw std::runtime_error("GLM-5.3 prefill failed: " + error);
    }
    glm.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& glm = RequireGlmState(state);
    if (glm.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = glm.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("GLM-5.3 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto scores =
        sampling::CollectLogprobs(logits, token, sampler.config().logprobs);
    if (EndsTurn(glm, *model_, token)) {
      return {
          .stop = true, .token = 0, .piece = {}, .logprobs = std::move(scores)};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->TokenText(token),
        .logprobs = std::move(scores),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("GLM-5.3 token ID exceeds engine range");
    }
    auto& glm = RequireGlmState(state);
    std::string error;
    if (!glm.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("GLM-5.3 decode failed: " + error);
    }
    glm.set_position(glm.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 1) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "GLM-5.3 decode budget must be at least one token");
    }
    auto& glm = RequireGlmState(state);
    if (glm.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto before = glm.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    GlmSession::DecodeResult decoded;
    std::string error;
    const auto budget = std::min<std::size_t>(
        max_tokens, std::uint64_t{model_->MaxDraftTokens()} + 1);
    if (!glm.session().DecodeStep(budget, working_sampler, &decoded, &error,
                                  glm.stop_at_eos())) {
      throw std::runtime_error("GLM-5.3 decode failed: " + error);
    }
    // The pool accepts the returned tokens once. Publish the RNG and residual
    // draw so the next step retains the rejection-conditioned distribution.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    step.stop = decoded.stop;
    step.terminal_logprobs = std::move(decoded.terminal_logprobs);
    step.selections.reserve(decoded.tokens.size());
    for (const std::int32_t token : decoded.tokens) {
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->TokenText(token),
          .logprobs = decoded.logprobs.empty()
                          ? std::nullopt
                          : std::optional(std::move(
                                decoded.logprobs.at(step.selections.size()))),
      });
    }
    glm.set_position(glm.session().Position());
    const auto after = glm.session().Statistics();
    step.draft_rounds = after.cycles - before.cycles;
    step.draft_tokens = after.drafted - before.drafted;
    step.draft_accepted_tokens = after.accepted - before.accepted;
    step.suffix_draft_tokens = after.history_drafted - before.history_drafted;
    step.suffix_accepted_tokens =
        after.history_accepted - before.history_accepted;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireGlmState(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const std::uint64_t bytes =
        RequireGlmState(state).session().SnapshotBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("GLM-5.3 snapshot size is unavailable");
    }
    return static_cast<std::size_t>(bytes);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    const auto& glm = RequireGlmState(state);
    std::string error;
    auto snapshot = glm.session().SaveSnapshot(&error);
    if (snapshot == nullptr) {
      throw std::runtime_error("GLM-5.3 snapshot failed: " + error);
    }
    return std::make_unique<GlmTextRunnerSnapshot>(model_, std::move(snapshot),
                                                   glm.position());
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> SnapshotForPersistence(
      const TextRunnerState& state) const override {
    return Snapshot(state);
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* glm_snapshot =
        dynamic_cast<const GlmTextRunnerSnapshot*>(&snapshot);
    if (glm_snapshot == nullptr || glm_snapshot->model.get() != model_.get() ||
        glm_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "GLM-5.3 snapshot does not belong to this model");
    }
    auto& restored = RequireGlmState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*glm_snapshot->snapshot, &error)) {
      restored.Invalidate();
      throw std::runtime_error("GLM-5.3 snapshot restore failed: " + error);
    }
    restored.set_position(glm_snapshot->position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* glm_snapshot =
        dynamic_cast<const GlmTextRunnerSnapshot*>(&snapshot);
    if (glm_snapshot == nullptr || glm_snapshot->model.get() != model_.get() ||
        glm_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "GLM-5.3 persistent snapshot does not belong to this model");
    }
    return glm_snapshot->PayloadBytes();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* glm_snapshot =
        dynamic_cast<const GlmTextRunnerSnapshot*>(&snapshot);
    if (glm_snapshot == nullptr || glm_snapshot->model.get() != model_.get() ||
        glm_snapshot->snapshot == nullptr ||
        destination.size() != glm_snapshot->PayloadBytes()) {
      throw std::invalid_argument(
          "GLM-5.3 persistent snapshot serialization failed");
    }
    const auto bytes = glm_snapshot->snapshot->bytes();
    std::memcpy(destination.data(), bytes.data(), bytes.size());
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    (void)PersistentSnapshotPayloadBytes(snapshot);
    sink(
        dynamic_cast<const GlmTextRunnerSnapshot&>(snapshot).snapshot->bytes());
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireGlmState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      restored.Invalidate();
      throw std::runtime_error("GLM-5.3 persistent snapshot restore failed: " +
                               error);
    }
    const std::uint32_t position = restored.session().Position();
    if (position == 0 || position > max_context_) {
      restored.Invalidate();
      throw std::runtime_error(
          "GLM-5.3 persistent snapshot restored an invalid position");
    }
    restored.set_position(position);
  }

private:
  std::shared_ptr<GlmModel> model_;
  std::uint32_t max_context_;
  bool use_draft_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};
#endif

}  // namespace

struct InferenceBackend::Impl {
  // Written once during startup, before the first request is admitted.
  bool jev_gate_option{false};
  bool jev_gate_agent_option{false};
  bool jev_pre_option{false};
  bool jev_finish_option{false};
  bool jev_goal_option{false};
#if defined(ENGINE_ENABLE_HIP)
  std::shared_ptr<const core::GgufReader> jev_reader;
  std::shared_ptr<models::qwen38_flash_next::JevModel> jev_model;
#endif
#if defined(GUFO_NPU)
  std::shared_ptr<const core::GgufReader> jev_npu_reader;
  std::shared_ptr<models::qwen38_flash_next::JevNpuModel> jev_npu_model;
#endif
  std::mutex jev_mutex;

  /// Lazily loads the resident yes/no judge and binds its Answer(). The NPU
  /// engine is preferred (default on NPU builds; GUFO_JEV_NPU=0 forces the
  /// CPU model) and falls back to the CPU model when it cannot load. Empty
  /// when no judge can be loaded.
  using JevAnswerFn = std::function<models::qwen38_flash_next::JevBinaryVerdict(
      const std::string&, const std::string&)>;

  JevAnswerFn EnsureJevAnswer() {
    std::lock_guard<std::mutex> lock(jev_mutex);
    // One judge per machine: when the guard serves it (GUFO_JEV_PORT), ask the
    // guard instead of loading a second model.
    if (const char* port_env = std::getenv("GUFO_JEV_PORT")) {
      const int port = std::atoi(port_env);
      return [port](const std::string& q, const std::string& c) {
        models::qwen38_flash_next::JevBinaryVerdict verdict;
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0)
          return verdict;
        timeval tv{.tv_sec = 5, .tv_usec = 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<std::uint16_t>(port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
            0) {
          ::close(fd);
          return verdict;
        }
        json::Value body = json::Value::object();
        body["question"] = q;
        body["context"] = c;
        const std::string payload = body.dump();
        const std::string request =
            "POST /jev-guard/judge HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nConnection: close\r\n"
            "Content-Length: " +
            std::to_string(payload.size()) + "\r\n\r\n" + payload;
        if (::send(fd, request.data(), request.size(), MSG_NOSIGNAL) !=
            static_cast<ssize_t>(request.size())) {
          ::close(fd);
          return verdict;
        }
        std::string reply;
        std::array<char, 2048> buf{};
        for (ssize_t n; (n = ::recv(fd, buf.data(), buf.size(), 0)) > 0;)
          reply.append(buf.data(), static_cast<std::size_t>(n));
        ::close(fd);
        const auto number = [&reply](const char* key) {
          const auto pos = reply.find(key);
          return pos == std::string::npos
                     ? 0.0F
                     : std::strtof(reply.c_str() + pos + std::strlen(key),
                                   nullptr);
        };
        verdict.yes = number("\"yes\":");
        verdict.no = number("\"no\":");
        return verdict;
      };
    }
    const char* npu_env = std::getenv("GUFO_JEV_NPU");
    const bool want_npu = !npu_env || std::string(npu_env) != "0";
    if (want_npu) {
#if defined(GUFO_NPU)
      if (!jev_npu_model) {
        // Default judge: MiniCPM5-1B-SFT Q6_K (tokenizer-fixed GGUF). Replay
        // on 73 real thinking traces: graded probabilities (0% of answers
        // clear 0.9) where Qwen3-1.7B saturates at ~1.00 Yes, and 31-36 ms
        // vs ~59 ms per batched question (battery 17/22 vs 18/22). Falls back
        // to Qwen3-1.7B-Q6_K. GUFO_JEV_MODEL overrides.
        const char* env = std::getenv("GUFO_JEV_MODEL");
        const std::string home =
            std::getenv("HOME") ? std::getenv("HOME") : std::string();
        std::vector<std::string> paths;
        if (env)
          paths.emplace_back(env);
        else if (!home.empty()) {
          paths.push_back(home + "/jev-model/MiniCPM5-1B-SFT-Q6_K-fixed.gguf");
          paths.push_back(home + "/jev-model/Qwen3-1.7B-Q6_K.gguf");
        }
        std::string err;
        for (const auto& path : paths) {
          auto reader = core::GgufReader::OpenFile(path, &err);
          if (!reader) {
            Logger::Warn("jev", "event=judge_unreadable path=" + path +
                                    " reason=" + err);
            continue;
          }
          jev_npu_reader = std::shared_ptr<core::GgufReader>(std::move(reader));
          jev_npu_model = models::qwen38_flash_next::JevNpuModel::LoadFromGguf(
              *jev_npu_reader, &err);
          if (jev_npu_model)
            break;
          Logger::Warn("jev", "event=npu_judge_load_failed path=" + path +
                                  " reason=" + err);
          jev_npu_reader.reset();
        }
      }
      if (jev_npu_model) {
        auto m = jev_npu_model;
        return [m](const std::string& q, const std::string& c) {
          return m->Answer(q, c);
        };
      }
      Logger::Warn("jev",
                   "event=npu_judge_unavailable action=cpu_fallback note="
                   "different_model_and_calibration");
#endif
    }
#if defined(ENGINE_ENABLE_HIP)
    // Reached when the NPU judge was not requested or could not load.
    {
      if (!jev_model) {
        const char* env = std::getenv("GUFO_JEV_MODEL");
        // (CPU fallback keeps the previously validated 0.6B snapshot.)
        std::string path = env ? env
                               : "/mnt/raid0/user_cache/huggingface/hub/"
                                 "models--unsloth--Qwen3-0.6B-GGUF/"
                                 "snapshots/"
                                 "50968a4468ef4233ed78cd7c3de230dd1d61a56b/"
                                 "Qwen3-0.6B-Q4_0.gguf";
        std::string err;
        auto reader = core::GgufReader::OpenFile(path, &err);
        if (reader) {
          jev_reader = std::shared_ptr<core::GgufReader>(std::move(reader));
          jev_model = models::qwen38_flash_next::JevModel::LoadFromGguf(
              *jev_reader, &err);
          if (!jev_model)
            jev_reader.reset();
        }
      }
      if (jev_model) {
        auto m = jev_model;
        return [m](const std::string& q, const std::string& c) {
          return m->Answer(q, c);
        };
      }
#endif
    }
    return {};
  }

#if defined(ENGINE_ENABLE_HIP)
  struct State {
    std::shared_ptr<TextGenerationScheduler> scheduler;
    std::string model_id;
    SamplingDefaults sampling_defaults;
    std::uint32_t max_context{0};
    bool supports_images{false};
    ReasoningOptions reasoning_defaults;
    std::string model_path;
    std::string build_info;
  };

  class ScheduledGenerationRequest final : public GenerationRequest {
  public:
    ScheduledGenerationRequest(
        std::shared_ptr<const State> model_state,
        TextGenerationScheduler::Request scheduled_request,
        InitialOutputState initial = InitialOutputState::kContent,
        std::optional<sampling::JsonConstraint::ToolFormat> tool_format = {})
        : state_(std::move(model_state)),
          request_(std::move(scheduled_request)),
          tool_format_(tool_format) {
      if (initial == InitialOutputState::kReasoning)
        reasoning_end_ =
            state_->scheduler->runner().TokenizeControl("</think>");
    }

    Result Wait(const TokenCallback& on_token,
                const ProgressCallback& on_progress,
                const StartCallback& on_start) override {
      auto result = request_.Wait(on_token, on_progress, on_start);
      if (!reasoning_end_.empty()) {
        const auto end =
            std::search(result.tokens.begin(), result.tokens.end(),
                        reasoning_end_.begin(), reasoning_end_.end());
        result.reasoning_tokens =
            static_cast<std::size_t>(end - result.tokens.begin());
      }
      return result;
    }

    void Cancel() noexcept override { request_.Cancel(); }

    std::optional<sampling::JsonConstraint::ToolFormat> ToolFormat()
        const override {
      return tool_format_;
    }

  private:
    std::shared_ptr<const State> state_;
    TextGenerationScheduler::Request request_;
    std::vector<tokenization::TokenId> reasoning_end_;
    const std::optional<sampling::JsonConstraint::ToolFormat> tool_format_;
  };

  [[nodiscard]] std::shared_ptr<const State> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  Result GenerateScheduled(
      std::shared_ptr<const State> current,
      std::vector<TextRunnerToken> prompt_tokens,
      Clock::time_point request_start, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, const TokenCallback& on_token,
      std::string client_id,
      std::shared_ptr<const TextPromptContext> context = {},
      bool cache_prompt = true, std::size_t cache_prefix_tokens = 0,
      const std::vector<std::string>& stop_sequences = {},
      InitialOutputState initial = InitialOutputState::kContent) const {
    Result result;
    result.prompt_tokens = prompt_tokens.size();
    result.client_id = client_id.empty() ? "anonymous" : client_id;
    if (current == nullptr || prompt_tokens.empty()) {
      return result;
    }
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }

    auto request = current->scheduler->Submit(
        std::move(prompt_tokens), max_tokens, sampling, is_cancelled,
        static_cast<bool>(on_token),
        TextRequestMetadata{
            .client_id = std::move(client_id),
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = std::move(context),
            .cache_prompt = cache_prompt,
            .cache_prefix_tokens = cache_prefix_tokens,
            .stop_sequences = stop_sequences,
        });
    ScheduledGenerationRequest generation(std::move(current),
                                          std::move(request), initial);
    return generation.Wait(on_token, {}, {});
  }

  mutable std::mutex state_mutex;
  std::shared_ptr<const State> state;
#endif
};

InferenceBackend::InferenceBackend() : impl_(std::make_unique<Impl>()) {}

InferenceBackend::~InferenceBackend() = default;

bool InferenceBackend::load(const std::string& model_path, std::string* error,
                            std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            const TextSpeculativeConfig& speculative_config,
                            const TextDiskCacheConfig& disk_cache_config,
                            const std::string& vision_model_path,
                            TextRunnerRamCacheOptions ram_cache_config) {
#if defined(ENGINE_ENABLE_HIP)
  TextDiskCacheConfig resolved_disk_cache_config = disk_cache_config;
  std::string load_error;
  g_loading_model_path = model_path;
  auto reader_owner = core::GgufReader::OpenFile(model_path, &load_error);
  if (reader_owner == nullptr) {
    SetError(error, "Failed to open GGUF: " + load_error);
    return false;
  }
  const std::shared_ptr<const core::GgufReader> reader(std::move(reader_owner));
  if (max_context == 0) {
    const auto architecture =
        reader->GetMetadataString("general.architecture").value_or("");
    const auto native =
        reader->GetMetadataUint64(std::string(architecture) + ".context_length")
            .value_or(0);
    if (native < 2 || native > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error,
               "GGUF has no valid native context length; specify --context");
      return false;
    }
    max_context = static_cast<std::uint32_t>(native);
    // The artifact claims a million tokens; sessions allocate for the whole
    // window, so serve a window the memory next to the weights can hold.
    if (architecture == "glm5next" || architecture == "glm5-next") {
      max_context = std::min(max_context, kGlmDefaultContext);
    }
  }

  if (reader->GetMetadataString("general.architecture") == "glm5next" ||
      reader->GetMetadataString("general.architecture") == "glm5-next") {
    const bool dflash =
        speculative_config.backend == TextSpeculativeBackend::kDFlash;
    const bool mtp = speculative_config.backend == TextSpeculativeBackend::kMtp;
    if (!vision_model_path.empty()) {
      SetError(error, "GLM-5.3 does not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        !dflash && !mtp) {
      SetError(error, "GLM-5.3 HTTP models support DFlash2 and MTP drafting");
      return false;
    }
    if (dflash && speculative_config.draft_model_path.empty()) {
      SetError(error, "GLM-5.3 DFlash2 HTTP decoding requires --dflash-model");
      return false;
    }
    if (mtp && speculative_config.draft_model_path.empty()) {
      SetError(error, "GLM-5.3 MTP HTTP decoding requires the draft model");
      return false;
    }
    if (speculative_config.max_draft_tokens == 0 ||
        speculative_config.max_draft_tokens >
            models::glm53_flash::kMaxDraftTokens ||
        speculative_config.min_draft_tokens != 1) {
      SetError(error,
               "GLM-5.3 drafting requires one to seven draft tokens and "
               "--min-draft-tokens 1");
      return false;
    }
    if (!models::glm53_flash::ValidateGgufTemplate(*reader, &load_error)) {
      SetError(error, "Unsupported GLM-5.3 chat template: " + load_error);
      return false;
    }
    auto model = models::glm53_flash::Model::Load(
        model_path,
        models::glm53_flash::ModelOptions{
            .max_context = max_context,
            .dflash_model_path =
                dflash ? speculative_config.draft_model_path : std::string{},
            .mtp_model_path =
                mtp ? speculative_config.draft_model_path : std::string{},
            .max_draft_tokens = speculative_config.max_draft_tokens,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create GLM-5.3 model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "GLM-5.3", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) && dflash &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "GLM-5.3 DFlash2", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }

  if (reader->GetMetadataString("general.architecture") == "raon1") {
    if (!vision_model_path.empty()) {
      SetError(error, "Raon-1 does not support --mmproj");
      return false;
    }
    const bool raon_dflash =
        speculative_config.backend == TextSpeculativeBackend::kDFlash;
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        !raon_dflash) {
      SetError(error, "Raon-1 HTTP models support only DFlash2 drafting");
      return false;
    }
    if (raon_dflash && speculative_config.draft_model_path.empty()) {
      SetError(error, "Raon-1 DFlash2 HTTP decoding requires --dflash-model");
      return false;
    }
    std::string tokenizer_error;
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &tokenizer_error);
    if (tokenizer == nullptr) {
      SetError(error, "Raon-1 tokenizer failed: " + tokenizer_error);
      return false;
    }
    std::vector<std::int32_t> stop_tokens;
    for (const char* key :
         {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
          "tokenizer.ggml.eom_token_id"}) {
      if (const auto id = reader->GetMetadataUint32(key))
        stop_tokens.push_back(static_cast<std::int32_t>(*id));
    }
    if (const auto* meta =
            reader->FindMetadata("tokenizer.ggml.eog_token_ids")) {
      if (const auto* ids =
              std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      } else if (const auto* ids =
                     std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      }
    }
    models::raon1::EngineOptions engine_options;
    engine_options.max_context = max_context != 0 ? max_context : 32768;
    if (raon_dflash) {
      engine_options.dflash_model_path = speculative_config.draft_model_path;
      engine_options.max_draft_tokens = std::min<std::uint32_t>(
          speculative_config.max_draft_tokens, models::raon1::kMaxDraftTokens);
    }
    auto model =
        models::raon1::Model::Load(model_path, engine_options, &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Raon-1 model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "Raon-1", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    return load(std::move(model), std::move(tokenizer), std::move(stop_tokens),
                error, max_context, session_count, prefill_policy,
                scheduler_policy, raon_dflash,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }

  if (reader->GetMetadataString("general.architecture") == "deepseek4") {
    if (!vision_model_path.empty()) {
      SetError(error, "DeepSeek does not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark) {
      SetError(error,
               "DeepSeek HTTP models support only DSpark speculative decoding");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        speculative_config.draft_model_path.empty()) {
      SetError(error, "DeepSeek DSpark HTTP decoding requires --dspark-model");
      return false;
    }
    if (!models::deepseek_v4_flash::ValidateGgufTemplate(*reader,
                                                         &load_error)) {
      SetError(error, "Unsupported DeepSeek chat template: " + load_error);
      return false;
    }
    auto model = models::deepseek_v4_flash::Model::Load(
        model_path,
        models::deepseek_v4_flash::ModelOptions{
            .max_context = max_context,
            .dspark_model_path =
                speculative_config.backend == TextSpeculativeBackend::kDSpark
                    ? speculative_config.draft_model_path
                    : std::string{},
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create DeepSeek model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "DeepSeek", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "DSpark", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (reader->GetMetadataString("general.architecture") == "flint") {
    const bool dflash =
        speculative_config.backend == TextSpeculativeBackend::kDFlash;
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        !dflash) {
      SetError(error, "Flint HTTP models support DFlash2 drafting");
      return false;
    }
    if (dflash && speculative_config.draft_model_path.empty()) {
      SetError(error, "Flint DFlash2 HTTP decoding requires --dflash-model");
      return false;
    }
    if (dflash && (speculative_config.max_draft_tokens == 0 ||
                   speculative_config.max_draft_tokens >
                       models::flint::gpu::Session::kMaxVerifyRows - 1 ||
                   speculative_config.min_draft_tokens != 1)) {
      SetError(error,
               "Flint drafting requires one to four draft tokens and "
               "--min-draft-tokens 1");
      return false;
    }
    std::string tokenizer_error;
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &tokenizer_error);
    if (tokenizer == nullptr) {
      SetError(error, "Flint tokenizer failed: " + tokenizer_error);
      return false;
    }
    std::vector<std::int32_t> stop_tokens;
    for (const char* key :
         {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
          "tokenizer.ggml.eom_token_id"}) {
      if (const auto id = reader->GetMetadataUint32(key))
        stop_tokens.push_back(static_cast<std::int32_t>(*id));
    }
    if (const auto* meta =
            reader->FindMetadata("tokenizer.ggml.eog_token_ids")) {
      if (const auto* ids =
              std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      } else if (const auto* ids =
                     std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      }
    }
    auto model = models::flint::gpu::Model::Load(
        model_path,
        models::flint::gpu::EngineOptions{
            .dflash_model_path =
                dflash ? speculative_config.draft_model_path : std::string{},
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Flint model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "Flint", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) && dflash &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "Flint DFlash2", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), std::move(tokenizer), std::move(stop_tokens),
                error, max_context, session_count, prefill_policy,
                scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (reader->GetMetadataString("general.architecture") == "laguna") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error, "Laguna does not support speculation over serve yet");
      return false;
    }
    std::string tokenizer_error;
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &tokenizer_error);
    if (tokenizer == nullptr) {
      SetError(error, "Laguna tokenizer failed: " + tokenizer_error);
      return false;
    }
    std::vector<std::int32_t> stop_tokens;
    for (const char* key :
         {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
          "tokenizer.ggml.eom_token_id"}) {
      if (const auto id = reader->GetMetadataUint32(key))
        stop_tokens.push_back(static_cast<std::int32_t>(*id));
    }
    if (const auto* meta =
            reader->FindMetadata("tokenizer.ggml.eog_token_ids")) {
      if (const auto* ids =
              std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      } else if (const auto* ids =
                     std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      }
    }
    models::laguna::gpu::EngineOptions engine_options;
    engine_options.max_context = max_context != 0 ? max_context : 65536;
    auto model = models::laguna::gpu::Model::Load(model_path, engine_options,
                                                  &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Laguna model: " + load_error);
      return false;
    }
    return load(std::move(model), std::move(tokenizer), std::move(stop_tokens),
                error, max_context, session_count, prefill_policy,
                scheduler_policy);
  }
  if (reader->GetMetadataString("general.architecture") == "bailingmoe3") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kMtp) {
      SetError(error, "Ling-3.2 speculation over serve supports mtp only");
      return false;
    }
    const bool ling_mtp =
        speculative_config.backend == TextSpeculativeBackend::kMtp;
    std::string tokenizer_error;
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &tokenizer_error);
    if (tokenizer == nullptr) {
      SetError(error, "Ling-3.2 tokenizer failed: " + tokenizer_error);
      return false;
    }
    std::vector<std::int32_t> stop_tokens;
    for (const char* key :
         {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
          "tokenizer.ggml.eom_token_id"}) {
      if (const auto id = reader->GetMetadataUint32(key))
        stop_tokens.push_back(static_cast<std::int32_t>(*id));
    }
    if (const auto* meta =
            reader->FindMetadata("tokenizer.ggml.eog_token_ids")) {
      if (const auto* ids =
              std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      } else if (const auto* ids =
                     std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      }
    }
    auto model = models::ling32::gpu::Model::Load(model_path, &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Ling-3.2 model: " + load_error);
      return false;
    }
    return load(std::move(model), std::move(tokenizer), std::move(stop_tokens),
                error, max_context, session_count, prefill_policy,
                scheduler_policy, ling_mtp);
  }
  if (const auto arch = reader->GetMetadataString("general.architecture");
      arch == "inkling2" || arch == "inkling2_loop") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error,
               "Inkling speculation over serve supports dspark and dflash2 "
               "only");
      return false;
    }
    std::string tokenizer_error;
    auto tokenizer =
        tokenization::QwenTokenizer::CreateFromGguf(*reader, &tokenizer_error);
    if (tokenizer == nullptr) {
      SetError(error, "Inkling tokenizer failed: " + tokenizer_error);
      return false;
    }
    std::vector<std::int32_t> stop_tokens;
    for (const char* key :
         {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
          "tokenizer.ggml.eom_token_id"}) {
      if (const auto id = reader->GetMetadataUint32(key))
        stop_tokens.push_back(static_cast<std::int32_t>(*id));
    }
    if (const auto* meta =
            reader->FindMetadata("tokenizer.ggml.eog_token_ids")) {
      if (const auto* ids =
              std::get_if<std::vector<std::int64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      } else if (const auto* ids =
                     std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
        for (const auto id : *ids)
          stop_tokens.push_back(static_cast<std::int32_t>(id));
      }
    }
    auto model = models::inkling::gpu::Model::Load(model_path, &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Inkling model: " + load_error);
      return false;
    }
    std::size_t draft_width = 0;
    if ((speculative_config.backend == TextSpeculativeBackend::kDSpark ||
         speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
        !speculative_config.draft_model_path.empty()) {
      std::string draft_error;
      if (!model->LoadDrafter(speculative_config.draft_model_path,
                              &draft_error)) {
        SetError(error, "Failed to load Inkling drafter: " + draft_error);
        return false;
      }
      draft_width = speculative_config.max_draft_tokens;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      if (resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "Inkling", *reader,
              &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
        return false;
      }
      if (draft_width > 0 &&
          resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifactFile(
              "DSpark", speculative_config.draft_model_path,
              &resolved_disk_cache_config.draft_model_artifact_fingerprint,
              error)) {
        return false;
      }
    }
    return load(std::move(model), std::move(tokenizer), std::move(stop_tokens),
                error, max_context, session_count, prefill_policy,
                scheduler_policy, draft_width,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (reader->GetMetadataString("general.architecture") == "qwen4exp") {
    const bool automatic =
        speculative_config.backend == TextSpeculativeBackend::kAuto;
    const bool mtp = speculative_config.backend == TextSpeculativeBackend::kMtp;
    const bool dflash =
        speculative_config.backend == TextSpeculativeBackend::kDFlash;
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        !mtp && !dflash && !automatic) {
      SetError(error,
               "Qwen3.8-Flash-Next HTTP models support only MTP or DFlash2 "
               "speculative decoding");
      return false;
    }
    if (mtp && speculative_config.draft_model_path.empty()) {
      SetError(error,
               "Qwen3.8-Flash-Next MTP HTTP decoding requires --mtp-model");
      return false;
    }
    if (dflash && speculative_config.draft_model_path.empty()) {
      SetError(error,
               "Qwen3.8-Flash-Next DFlash2 HTTP decoding requires "
               "--dflash-model");
      return false;
    }
    if (automatic && (speculative_config.draft_model_path.empty() ||
                      speculative_config.secondary_model_path.empty())) {
      SetError(error,
               "Qwen3.8-Flash-Next auto decoding requires --mtp-model and "
               "--dflash-model");
      return false;
    }
    if ((mtp || dflash || automatic) &&
        (speculative_config.max_draft_tokens == 0 ||
         speculative_config.min_draft_tokens != 1)) {
      SetError(error,
               "Flash-Next drafting requires a positive draft limit "
               "and --min-draft-tokens 1");
      return false;
    }
    // The compiled Qwen3.8 chat template renders through the artifact's
    // own tokenizer (the same vocabulary and pre-tokenizer as Qwen3.8).
    if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(*reader,
                                                              &load_error)) {
      SetError(error,
               "Unsupported Qwen3.8-Flash-Next chat template: " + load_error);
      return false;
    }
    // The model owns prefill geometry for both bulk and scheduled requests.
    auto model = models::qwen38_flash_next::Model::Load(
        model_path,
        models::qwen38_flash_next::ModelOptions{
            .max_context = max_context,
            .mtp_model_path =
                automatic ? speculative_config.secondary_model_path
                : speculative_config.backend == TextSpeculativeBackend::kMtp
                    ? speculative_config.draft_model_path
                    : std::string{},
            .dflash_model_path =
                automatic || speculative_config.backend ==
                                 TextSpeculativeBackend::kDFlash
                    ? speculative_config.draft_model_path
                    : std::string{},
            .max_draft_tokens = speculative_config.max_draft_tokens,
            .vision_model_path = vision_model_path,
            .decode_concurrency = static_cast<std::uint32_t>(
                std::clamp<std::size_t>(session_count, 1, 8)),
        },
        &load_error);
    if (model == nullptr) {
      SetError(error,
               "Failed to create Qwen3.8-Flash-Next model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "Qwen3.8-Flash-Next", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    // Persisted sessions hold the MTP head's state; the DFlash2 drafter is
    // rebuilt from the trunk after a restore.
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        (mtp || dflash || automatic) &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            dflash ? "Qwen3.8-Flash-Next DFlash2" : "Qwen3.8-Flash-Next MTP",
            automatic ? speculative_config.secondary_model_path
                      : speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  std::shared_ptr<models::qwen::vision::Encoder> vision;
  try {
    if (reader->GetMetadataUint64("qwen35.embedding_length") == 5120) {
      vision = models::qwen::vision::Encoder::Open(model_path,
                                                   vision_model_path, 5120);
    } else if (!vision_model_path.empty()) {
      throw std::invalid_argument(
          "image input supports Qwen3.8-27B and Flash-Next");
    }
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  Logger::Info("loader", "event=load_phase phase=target_weights " +
                             Logger::MemoryStatus());
  auto model =
      hip::QwenGpuModel::CreateFromGguf(reader, &load_error, std::move(vision));
  if (model == nullptr) {
    SetError(error, "Failed to create GPU model: " + load_error);
    return false;
  }
  if (DiskCacheEnabled(resolved_disk_cache_config) &&
      resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "Qwen", *reader,
          &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
    return false;
  }
  return load(std::move(model), error, max_context, session_count,
              prefill_policy, scheduler_policy, speculative_config,
              std::move(resolved_disk_cache_config), ram_cache_config);
#else
  (void)model_path;
  (void)max_context;
  (void)session_count;
  (void)prefill_policy;
  (void)scheduler_policy;
  (void)speculative_config;
  (void)disk_cache_config;
  (void)vision_model_path;
  (void)ram_cache_config;
  SetError(error, "HTTP inference requires the HIP backend");
  return false;
#endif
}

#if defined(ENGINE_ENABLE_HIP)
bool InferenceBackend::load(std::shared_ptr<const hip::QwenGpuModel> model,
                            std::string* error, std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            TextSpeculativeConfig speculative_config,
                            TextDiskCacheConfig disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Qwen GPU model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->GetConfig().context_length;
  if (max_context < 2 || max_context > model->GetConfig().context_length) {
    SetError(error, "HTTP context exceeds the loaded Qwen model context");
    return false;
  }

  if (speculative_config.backend == TextSpeculativeBackend::kDSpark) {
    SetError(error, "DSpark HTTP decoding requires a DeepSeek model");
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (!disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "Qwen persistent disk cache configuration is invalid");
    return false;
  }
  if (speculative_config.max_draft_tokens == 0 ||
      speculative_config.min_draft_tokens == 0 ||
      speculative_config.min_draft_tokens >
          speculative_config.max_draft_tokens) {
    SetError(error, "HTTP speculative draft limits are invalid");
    return false;
  }
  if ((speculative_config.backend == TextSpeculativeBackend::kDFlash ||
       speculative_config.backend == TextSpeculativeBackend::kAuto) &&
      speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DFlash2 requires --min-draft-tokens 1; bound blocks with "
             "--draft-tokens");
    return false;
  }

  try {
    QwenDraftModels drafts;
    speculative::SpeculativeOptions speculative_options;
    const bool wants_dflash =
        speculative_config.backend == TextSpeculativeBackend::kDFlash ||
        speculative_config.backend == TextSpeculativeBackend::kAuto;
    const bool wants_mtp =
        speculative_config.backend == TextSpeculativeBackend::kMtp ||
        speculative_config.backend == TextSpeculativeBackend::kAuto;
    if (wants_mtp) {
      const std::string& mtp_path =
          speculative_config.backend == TextSpeculativeBackend::kAuto
              ? speculative_config.secondary_model_path
              : speculative_config.draft_model_path;
      std::string mtp_error;
      if (mtp_path.empty() || mtp_path == "embedded") {
        drafts.mtp = hip::QwenMtpGpuModel::CreateEmbedded(model, &mtp_error);
        if (drafts.mtp == nullptr) {
          SetError(error,
                   "Qwen MTP needs --mtp-model PATH, or a checkpoint "
                   "with an embedded head: " +
                       mtp_error);
          return false;
        }
        if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
            DiscardEmbeddedDraftFingerprint(disk_cache_config)) {
          disk_cache_config.draft_model_artifact_fingerprint =
              disk_cache_config.model_artifact_fingerprint;
        }
      } else {
        auto mtp_reader_owner =
            core::GgufReader::OpenFile(mtp_path, &mtp_error);
        if (mtp_reader_owner == nullptr) {
          SetError(error, "Failed to open MTP GGUF: " + mtp_error);
          return false;
        }
        std::shared_ptr<const core::GgufReader> mtp_reader(
            std::move(mtp_reader_owner));
        if (DiskCacheEnabled(disk_cache_config) &&
            speculative_config.backend == TextSpeculativeBackend::kMtp &&
            disk_cache_config.draft_model_artifact_fingerprint.empty() &&
            !FingerprintArtifact(
                "MTP", *mtp_reader,
                &disk_cache_config.draft_model_artifact_fingerprint, error)) {
          return false;
        }
        drafts.mtp = hip::QwenMtpGpuModel::Create(std::move(mtp_reader), model,
                                                  &mtp_error);
        if (drafts.mtp == nullptr) {
          SetError(error, "Failed to create MTP model: " + mtp_error);
          return false;
        }
      }
      if (speculative_config.backend == TextSpeculativeBackend::kMtp) {
        speculative_options.max_draft_tokens =
            speculative_config.max_draft_tokens;
        speculative_options.min_draft_tokens =
            speculative_config.min_draft_tokens;
        speculative_options.initial_draft_tokens =
            speculative_config.max_draft_tokens;
        speculative_options.use_batched_verification = true;
        speculative_options.retain_frontier_logits = true;
        speculative_options.enable_adaptive_draft_length = false;
      }
    }
    if (wants_dflash) {
      if (speculative_config.draft_model_path.empty()) {
        SetError(error, "DFlash HTTP decoding requires --dflash-model");
        return false;
      }
      std::string dflash_error;
      auto dflash_reader_owner = core::GgufReader::OpenFile(
          speculative_config.draft_model_path, &dflash_error);
      if (dflash_reader_owner == nullptr) {
        SetError(error, "Failed to open DFlash GGUF: " + dflash_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> dflash_reader(
          std::move(dflash_reader_owner));
      if (DiskCacheEnabled(disk_cache_config) &&
          disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "DFlash", *dflash_reader,
              &disk_cache_config.draft_model_artifact_fingerprint, error)) {
        return false;
      }
      if (DiskCacheEnabled(disk_cache_config) &&
          !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) {
        SetError(error,
                 "Qwen DFlash persistent disk cache configuration is "
                 "invalid");
        return false;
      }
      Logger::Info("loader", "event=load_phase phase=draft_weights " +
                                 Logger::MemoryStatus());
      drafts.dflash = hip::QwenDFlashGpuModel::Create(std::move(dflash_reader),
                                                      model, &dflash_error);
      if (drafts.dflash == nullptr) {
        SetError(error, "Failed to create DFlash model: " + dflash_error);
        return false;
      }

      speculative_options.dflash_policy = speculative_config.dflash_policy;
      speculative_options.max_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.min_draft_tokens =
          speculative_config.min_draft_tokens;
      speculative_options.initial_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.use_batched_verification = true;
      speculative_options.retain_frontier_logits = true;
      speculative_options.enable_adaptive_draft_length = false;
    }

    PrepareVision(model->VisionEncoder());
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextPreset(model->GetConfig());
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->VisionEncoder() != nullptr;
    auto runner = std::make_shared<QwenTextRunner>(
        std::move(model), max_context, std::move(drafts), speculative_options,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    // The weights are resident: the files they were read from only hold page
    // cache, which the session allocations would otherwise have to reclaim
    // (and compact) before the kernel can place their GPU memory.
    platform::DropFilePageCache(g_loading_model_path.c_str());
    platform::DropFilePageCache(speculative_config.draft_model_path.c_str());
    platform::DropFilePageCache(
        speculative_config.secondary_model_path.c_str());
    platform::DropFilePageCache(std::getenv("GUFO_IU4_ARTIFACT"));
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + Logger::MemoryStatus());
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::deepseek_v4_flash::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "DeepSeek model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  const bool use_dspark =
      speculative_config.backend == TextSpeculativeBackend::kDSpark;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      (!use_dspark || !model->HasDspark())) {
    SetError(error, "DeepSeek DSpark requires a loaded support model");
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded DeepSeek model context");
    return false;
  }
  if (use_dspark && (speculative_config.max_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens >
                         speculative_config.max_draft_tokens)) {
    SetError(error, "DeepSeek DSpark draft limits are invalid");
    return false;
  }
  if (use_dspark && speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DSpark uses model-owned adaptive drafting; custom draft "
             "floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (use_dspark &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "DeepSeek persistent disk cache configuration is invalid");
    return false;
  }

  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kDeepSeekV4Flash;
    new_state->sampling_defaults.supplied = {};
    auto runner = std::make_shared<DeepSeekTextRunner>(
        std::move(model), max_context, use_dspark,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::qwen38_flash_next::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Qwen3.8-Flash-Next model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(
        error,
        "HTTP context exceeds the loaded Qwen3.8-Flash-Next model context");
    return false;
  }
  const bool use_mtp =
      speculative_config.backend == TextSpeculativeBackend::kMtp;
  const bool use_dflash =
      speculative_config.backend == TextSpeculativeBackend::kDFlash;
  const bool use_auto =
      speculative_config.backend == TextSpeculativeBackend::kAuto;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      !((use_mtp && model->HasMtp()) || (use_dflash && model->HasDflash()) ||
        (use_auto && model->HasMtp() && model->HasDflash()))) {
    SetError(error,
             "Flash-Next speculative decoding requires a model loaded with "
             "its draft sidecar");
    return false;
  }
  if ((use_mtp || use_dflash || use_auto) &&
      (speculative_config.max_draft_tokens == 0 ||
       speculative_config.min_draft_tokens != 1)) {
    SetError(error,
             "Qwen3.8-Flash-Next drafts a fixed chain; custom draft "
             "floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       ((use_mtp || use_dflash || use_auto) &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Qwen3.8-Flash-Next persistent disk cache configuration is "
             "invalid");
    return false;
  }
  try {
    PrepareVision(model->VisionEncoder());
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kQwen38;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->VisionEncoder() != nullptr;
    auto runner = std::make_shared<QwenFlashNextTextRunner>(
        std::move(model), max_context,
        speculative_config.backend != TextSpeculativeBackend::kDisabled,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::flint::gpu::Model> model,
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
    std::vector<std::int32_t> stop_tokens, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr || tokenizer == nullptr) {
    SetError(error, "Flint model and tokenizer must not be null");
    return false;
  }
  const std::uint32_t model_context = model->config().context_length;
  if (max_context == 0)
    max_context = model_context;
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context < 2 || max_context > model_context) {
    SetError(error, "HTTP context exceeds the loaded Flint model context");
    return false;
  }
  const bool use_dflash =
      speculative_config.backend == TextSpeculativeBackend::kDFlash;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      (!use_dflash || !model->HasDflash())) {
    SetError(error,
             "Flint speculative decoding requires a DFlash2 sidecar model");
    return false;
  }
  if (use_dflash &&
      (speculative_config.max_draft_tokens == 0 ||
       speculative_config.max_draft_tokens > FlintTextRunner::kMaxDraftTokens ||
       speculative_config.min_draft_tokens != 1)) {
    SetError(error, "Flint drafting requires one to four draft tokens");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (use_dflash &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "Flint persistent disk cache configuration is invalid");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kFlint;
    new_state->sampling_defaults.supplied = {};
    auto runner = std::make_shared<FlintTextRunner>(
        std::move(model), std::move(tokenizer), std::move(stop_tokens),
        max_context, disk_cache_config.model_artifact_fingerprint,
        speculative_config, disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::laguna::gpu::Model> model,
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
    std::vector<std::int32_t> stop_tokens, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy) {
  if (model == nullptr || tokenizer == nullptr) {
    SetError(error, "Laguna model and tokenizer must not be null");
    return false;
  }
  const std::uint32_t model_context = model->config().context_length;
  if (max_context == 0)
    max_context = model_context;
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context < 2 || max_context > model_context) {
    SetError(error, "HTTP context exceeds the loaded Laguna model context");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    auto runner = std::make_shared<LagunaTextRunner>(
        std::move(model), std::move(tokenizer), std::move(stop_tokens),
        max_context);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt,
        TextRunnerRamCacheOptions{});
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::raon1::Model> model,
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
    std::vector<std::int32_t> stop_tokens, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    bool draft, TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr || tokenizer == nullptr) {
    SetError(error, "Raon-1 model and tokenizer must not be null");
    return false;
  }
  const std::uint32_t model_context = model->config().context_length;
  if (max_context == 0)
    max_context = std::min(model_context, 32768U);
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context < 2 || max_context > model_context) {
    SetError(error, "HTTP context exceeds the loaded Raon-1 model context");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kRaon1;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = false;
    auto runner = std::make_shared<Raon1TextRunner>(
        std::move(model), std::move(tokenizer), std::move(stop_tokens),
        max_context, draft, disk_cache_config.model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config) &&
        runner->Descriptor().persistence.has_value()) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::ling32::gpu::Model> model,
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
    std::vector<std::int32_t> stop_tokens, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    bool mtp) {
  if (model == nullptr || tokenizer == nullptr) {
    SetError(error, "Ling-3.2 model and tokenizer must not be null");
    return false;
  }
  const std::uint32_t model_context = model->config().context_length;
  if (max_context == 0)
    max_context = model_context;
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context < 2 || max_context > model_context) {
    SetError(error, "HTTP context exceeds the loaded Ling-3.2 model context");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kLing32;
    new_state->sampling_defaults.supplied = {};
    std::uint32_t mtp_drafts = 2;
    if (const char* env = std::getenv("LING_MTP_DRAFTS"))
      mtp_drafts = static_cast<std::uint32_t>(std::atoi(env));
    auto runner = std::make_shared<Ling32TextRunner>(
        std::move(model), std::move(tokenizer), std::move(stop_tokens),
        max_context, mtp, mtp_drafts);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt,
        TextRunnerRamCacheOptions{});
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::inkling::gpu::Model> model,
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
    std::vector<std::int32_t> stop_tokens, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    std::size_t draft_width, TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr || tokenizer == nullptr) {
    SetError(error, "Inkling model and tokenizer must not be null");
    return false;
  }
  const std::uint32_t model_context = model->config().context_length;
  if (max_context == 0)
    max_context = model_context;
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context < 2 || max_context > model_context) {
    SetError(error, "HTTP context exceeds the loaded Inkling model context");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    const bool disk = DiskCacheEnabled(disk_cache_config);
    if (disk &&
        (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
         (draft_width > 0 &&
          !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
         disk_cache_config.capacity_bytes == 0)) {
      SetError(error, "Inkling persistent disk cache configuration is invalid");
      return false;
    }
    auto runner = std::make_shared<InklingTextRunner>(
        std::move(model), std::move(tokenizer), std::move(stop_tokens),
        max_context, draft_width,
        disk ? disk_cache_config.model_artifact_fingerprint : std::string{},
        disk ? disk_cache_config.draft_model_artifact_fingerprint
             : std::string{});
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (disk) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(std::shared_ptr<models::glm53_flash::Model> model,
                            std::string* error, std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            TextSpeculativeConfig speculative_config,
                            TextDiskCacheConfig disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "GLM-5.3 model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded GLM-5.3 model context");
    return false;
  }
  const bool use_dflash =
      speculative_config.backend == TextSpeculativeBackend::kDFlash;
  const bool use_mtp =
      speculative_config.backend == TextSpeculativeBackend::kMtp;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      !((use_dflash && model->HasDflash()) || (use_mtp && model->HasMtp()))) {
    SetError(error,
             "GLM-5.3 speculative decoding requires a model loaded with its "
             "draft sidecar");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       ((use_dflash || use_mtp) &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "GLM-5.3 persistent disk cache configuration is invalid");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kGlm53Flash;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = false;
    auto runner = std::make_shared<GlmTextRunner>(
        std::move(model), max_context, use_dflash || use_mtp,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}
#endif

std::string InferenceBackend::model_id() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
#else
  return "unknown";
#endif
}

bool InferenceBackend::ready() const {
#if defined(ENGINE_ENABLE_HIP)
  return impl_->Snapshot() != nullptr;
#else
  return false;
#endif
}

bool InferenceBackend::device_lost() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->device_lost();
#else
  return false;
#endif
}

bool InferenceBackend::supports_images() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_images;
#else
  return false;
#endif
}

std::uint32_t InferenceBackend::max_context() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
#else
  return 0;
#endif
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->scheduler->SessionStates()
                          : std::vector<SessionState>{};
#else
  return {};
#endif
}

InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sampling_defaults : SamplingDefaults{};
#else
  return {};
#endif
}

ReasoningOptions InferenceBackend::reasoning_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->reasoning_defaults : ReasoningOptions{};
#else
  return {};
#endif
}

bool InferenceBackend::jev_gate_enabled() const {
#if defined(ENGINE_ENABLE_HIP)
  if (!impl_->jev_gate_option) {
    return false;
  }
  const auto state = impl_->Snapshot();
  return state != nullptr &&
         state->scheduler->runner().Descriptor().state_abi ==
             std::string(kQwenFlashNextStateAbi);
#else
  return false;
#endif
}

bool InferenceBackend::jev_gate_agent_enabled() const {
#if defined(ENGINE_ENABLE_HIP)
  if (!impl_->jev_gate_agent_option) {
    return false;
  }
  const auto state = impl_->Snapshot();
  return state != nullptr &&
         state->scheduler->runner().Descriptor().state_abi ==
             std::string(kQwenFlashNextStateAbi);
#else
  return false;
#endif
}

InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr
             ? state->scheduler->runner().InitialOutputState(request)
             : InitialOutputState::kAuto;
#else
  (void)request;
  return InitialOutputState::kAuto;
#endif
}

std::string InferenceBackend::model_path() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_path : std::string{};
#else
  return {};
#endif
}

std::string InferenceBackend::build_info() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->build_info : std::string{};
#else
  return {};
#endif
}

void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->state = std::move(updated);
#else
  (void)model_path;
  (void)build_info;
#endif
}

void InferenceBackend::set_model_id(const std::string& model_id) {
#if defined(ENGINE_ENABLE_HIP)
  if (model_id.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_id = model_id;
  impl_->state = std::move(updated);
#else
  (void)model_id;
#endif
}

void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
#if defined(ENGINE_ENABLE_HIP)
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  impl_->state = std::move(updated);
#else
  (void)max_tokens;
  (void)sampling_config;
  (void)supplied;
#endif
}

void InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  impl_->state = std::move(updated);
#else
  (void)reasoning;
#endif
}

void InferenceBackend::set_jev_gate_enabled(bool enabled) {
  impl_->jev_gate_option = enabled;
}

void InferenceBackend::set_jev_gate_agent_enabled(bool enabled) {
  impl_->jev_gate_agent_option = enabled;
}

void InferenceBackend::set_jev_pre_enabled(bool enabled) {
  impl_->jev_pre_option = enabled;
}

void InferenceBackend::set_jev_finish_enabled(bool enabled) {
  impl_->jev_finish_option = enabled;
}

bool InferenceBackend::jev_finish_enabled() const {
  return impl_->jev_finish_option;
}

void InferenceBackend::set_jev_goal_enabled(bool enabled) {
  impl_->jev_goal_option = enabled;
}

bool InferenceBackend::jev_goal_enabled() const {
  return impl_->jev_goal_option;
}

std::optional<std::pair<float, float>> InferenceBackend::JevPreAnswer(
    std::string_view question, std::string_view context) const {
  if (!impl_->jev_pre_option)
    return std::nullopt;
  auto answer = impl_->EnsureJevAnswer();
  if (!answer)
    return std::nullopt;
  const auto verdict = answer(std::string(question), std::string(context));
  return std::pair{verdict.yes, verdict.no};
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  return impl_->GenerateScheduled(
      state, std::move(prompt_tokens), request_start, max_tokens,
      sampling_config, is_cancelled, on_token, std::string(client_id), {},
      cache_prompt, 0, stop_sequences);
#else
  (void)cache_prompt;
  (void)client_id;
  (void)stop_sequences;
  (void)prompt;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  auto effective_sampling = sampling_config;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return {};
  }
  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  std::optional<std::size_t> reasoning_budget = request.reasoning.budget_tokens;
  if (!reasoning_budget && request.reasoning.effort)
    reasoning_budget = state->scheduler->runner().DefaultReasoningBudget(
        *request.reasoning.effort);
  if (reasoning_budget &&
      initial == TextGenerationBackend::InitialOutputState::kReasoning)
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(*reasoning_budget,
                                                        prompt->tokens);

  return impl_->GenerateScheduled(
      state, std::move(prompt->tokens), request_start, max_tokens,
      effective_sampling, is_cancelled, on_token, request.client_id,
      std::move(prompt->context), request.cache_prompt,
      prompt->cache_prefix_tokens, request.stop_sequences, initial);
#else
  (void)request;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling_config, is_cancelled, stream_output,
        ignore_eos, client_id, stop_sequences, return_progress, cache_prompt);
  }
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt_tokens), max_tokens, sampling_config, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id.empty() ? "anonymous" : std::string(client_id),
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = {},
          .cache_prompt = cache_prompt,
          .cache_prefix_tokens = 0,
          .stop_at_eos = !ignore_eos,
          .stop_sequences = stop_sequences,
          .return_progress = return_progress,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request));
#else
  return TextGenerationBackend::start_complete(
      prompt, max_tokens, sampling_config, is_cancelled, stream_output,
      ignore_eos, client_id, stop_sequences, return_progress, cache_prompt);
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling_config,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  auto effective_sampling = sampling_config;
  std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling, &tool_format);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  std::optional<std::size_t> reasoning_budget = request.reasoning.budget_tokens;
  if (!reasoning_budget && request.reasoning.effort)
    reasoning_budget = state->scheduler->runner().DefaultReasoningBudget(
        *request.reasoning.effort);
  if (reasoning_budget &&
      initial == TextGenerationBackend::InitialOutputState::kReasoning)
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(*reasoning_budget,
                                                        prompt->tokens);

  const std::string client_id =
      request.client_id.empty() ? "anonymous" : request.client_id;
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt->tokens), max_tokens, effective_sampling, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id,
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = std::move(prompt->context),
          .cache_prompt = request.cache_prompt,
          .cache_prefix_tokens = prompt->cache_prefix_tokens,
          .stop_sequences = request.stop_sequences,
          .return_progress = request.return_progress,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request), initial, tool_format);
#else
  return TextGenerationBackend::start_chat(request, max_tokens, sampling_config,
                                           is_cancelled, stream_output);
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling_config, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return 0;
  }
  return state->scheduler->runner().Tokenize(text).size();
#else
  (void)text;
  return 0;
#endif
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same preparation as chat(): constrained tool or format requests add
  // prompt text before the template is rendered.
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().CountPromptTokens(effective_request);
#else
  (void)request;
  return std::nullopt;
#endif
}

}  // namespace gufo::server
