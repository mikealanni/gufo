#include <algorithm>
#include <cstring>
#include <gufo/ext/generated/glm53_flash_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/session_mode.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/glm53_flash/chat_template.hpp"
#include "src/models/glm53_flash/engine.hpp"
#include "src/models/qwen4exp_legacy/legacy_runner.hpp"

namespace gufo::models::glm53_flash {
namespace {

using core::SessionMode;

// Context served when none is requested; a session needs about 12 KB per
// token.
constexpr std::uint32_t kDefaultContext = 131072;

class GlmSession final : public qwen4exp_legacy::LegacySession {
public:
  GlmSession(std::shared_ptr<Model> model, SessionMode mode,
             std::uint32_t max_context)
      : model_(std::move(model)),
        session_(model_->CreateSession(mode, max_context)),
        max_context_(max_context) {
    if (session_ == nullptr) {
      throw std::runtime_error("failed to create a GLM-5.3-Flash session");
    }
  }

  bool Append(std::span<const std::int32_t> tokens,
              std::string* error) override {
    for (const std::int32_t token : tokens) {
      if (!session_->Evaluate(token, error)) {
        return false;
      }
    }
    return true;
  }
  bool Prefill(std::span<const std::int32_t> prompt, std::size_t offset,
               std::size_t count, std::string* error) override {
    (void)offset;
    (void)count;
    return session_->Sync(prompt, error);
  }
  std::span<const float> Logits() const override { return session_->Logits(); }
  std::uint32_t Position() const override { return session_->Position(); }
  std::uint32_t Capacity() const override { return max_context_; }
  void Reset() override { session_->Reset(); }
  void SetCancellationCheck(std::function<bool()> check) override {
    session_->SetCancellationCheck(std::move(check));
  }
  std::size_t AllocatedBytes() const override {
    return session_->AllocatedBytes();
  }
  bool CanSnapshot() const override { return true; }
  std::size_t SnapshotBytes() const override {
    return static_cast<std::size_t>(session_->SnapshotBytes());
  }
  bool SaveSnapshot(std::span<std::uint8_t> out,
                    std::string* error) const override {
    auto snapshot = session_->SaveSnapshot(error);
    if (!snapshot) {
      return false;
    }
    if (out.size() != snapshot->SizeBytes()) {
      if (error != nullptr) {
        *error = "GLM-5.3-Flash snapshot buffer has the wrong size";
      }
      return false;
    }
    std::memcpy(out.data(), snapshot->bytes().data(), out.size());
    return true;
  }
  bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                       std::string* error) override {
    return session_->RestoreSnapshot(payload, error);
  }

  void ResetDraftPolicy() { session_->ResetDraftPolicy(); }

  std::optional<ext::TextDecodeStep> DecodeStep(std::size_t max_tokens,
                                                sampling::SamplerState& sampler,
                                                bool stop_at_eos) {
    if (max_tokens == 1)
      return std::nullopt;
    if (max_tokens == 0)
      throw std::invalid_argument(
          "GLM-5.3 decode budget must be at least one token");
    if (session_->Position() >= max_context_)
      return ext::TextDecodeStep{.selections = {}, .stop = true};
    const auto before = session_->Statistics();
    sampling::SamplerState working_sampler = sampler;
    Session::DecodeResult decoded;
    std::string error;
    const auto budget = std::min<std::size_t>(
        max_tokens, std::uint64_t{model_->MaxDraftTokens()} + 1);
    if (!session_->DecodeStep(budget, working_sampler, &decoded, &error,
                              stop_at_eos)) {
      throw std::runtime_error("GLM-5.3 decode failed: " + error);
    }
    sampler.CopyDrawStateFrom(working_sampler);
    ext::TextDecodeStep step;
    step.stop = decoded.stop;
    step.selections.reserve(decoded.tokens.size());
    for (const std::int32_t token : decoded.tokens) {
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<ext::TextRunnerToken>(token),
           .piece = model_->TokenText(token)});
    }
    const auto after = session_->Statistics();
    step.draft_rounds = after.cycles - before.cycles;
    step.draft_tokens = after.drafted - before.drafted;
    step.draft_accepted_tokens = after.accepted - before.accepted;
    return step;
  }

private:
  std::shared_ptr<Model> model_;
  std::unique_ptr<Session> session_;
  std::uint32_t max_context_;
};

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  auto created =
      tokenization::QwenTokenizer::CreateFromGguf(*options.reader, error);
  if (!created) {
    return nullptr;
  }
  std::shared_ptr<tokenization::QwenTokenizer> tokenizer = std::move(created);

  const std::uint32_t max_context =
      options.max_context != 0 ? options.max_context : kDefaultContext;
  ModelOptions model_options;
  model_options.max_context = max_context;
  if (options.speculative.backend == ext::TextSpeculativeBackend::kDFlash) {
    model_options.dflash_model_path = options.speculative.draft_model_path;
  } else if (options.speculative.backend == ext::TextSpeculativeBackend::kMtp) {
    model_options.mtp_model_path = options.speculative.draft_model_path;
  }
  model_options.max_draft_tokens = std::clamp<std::uint32_t>(
      options.speculative.max_draft_tokens, 1, kMaxDraftTokens);
  auto model = Model::Load(options.model_path, model_options, error);
  if (!model) {
    return nullptr;
  }

  qwen4exp_legacy::LegacyRunnerSettings settings;
  settings.model_id = model->ModelName();
  settings.state_abi = "glm53-flash-rocm-session-v1";
  settings.max_context = max_context;
  settings.vocab_size = model->VocabSize();
  settings.prefill_chunk = std::max<std::uint32_t>(1, model->PrefillCapacity());
  const bool drafting = !model_options.dflash_model_path.empty() ||
                        !model_options.mtp_model_path.empty();
  const auto session_mode =
      drafting ? SessionMode::kSpeculative : SessionMode::kAutoregressive;
  settings.max_snapshot_bytes = model->SessionBytes(session_mode, max_context);
  settings.multi_token_decode = drafting;
  settings.final_token_advance_required = false;
  settings.per_request_state_bytes =
      settings.max_snapshot_bytes + settings.max_snapshot_bytes / 2;
  settings.compatibility_identity =
      qwen4exp_legacy::LegacyCompatibilityIdentity(
          settings.state_abi, max_context,
          options.disk_cache.model_artifact_fingerprint,
          options.disk_cache.draft_model_artifact_fingerprint,
          !model_options.dflash_model_path.empty() ||
              !model_options.mtp_model_path.empty(),
          model_options.max_draft_tokens);
  settings.make_session = [model, session_mode, max_context] {
    return std::make_unique<GlmSession>(model, session_mode, max_context);
  };
  settings.prepare_prefix_reuse = [](qwen4exp_legacy::LegacySession& session,
                                     std::span<const ext::TextRunnerToken>) {
    static_cast<GlmSession&>(session).ResetDraftPolicy();
  };
  settings.tool_dialect_id = "glm53";
  settings.tokenize = [tokenizer](std::string_view text) {
    const auto tokens = tokenizer->Encode(text);
    return std::vector<ext::TextRunnerToken>(tokens.begin(), tokens.end());
  };
  settings.decode = [tokenizer](std::span<const ext::TextRunnerToken> tokens) {
    return tokenizer->Decode(
        std::span<const tokenization::TokenId>(tokens.data(), tokens.size()));
  };
  settings.render = [tokenizer](const ext::ChatRequest& request)
      -> std::optional<std::vector<ext::TextRunnerToken>> {
    const auto text = RenderChat(request.messages, request.tools,
                                 RenderOptionsFor(request.reasoning));
    const auto tokens = tokenizer->Encode(text);
    return std::vector<ext::TextRunnerToken>(tokens.begin(), tokens.end());
  };
  settings.initial_output_state = [](const ext::ChatRequest& request) {
    return request.reasoning.enabled.value_or(false)
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  };
  settings.is_stop = [model](ext::TextRunnerToken token) {
    return model->IsStopToken(static_cast<std::int32_t>(token));
  };
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_k = 20;
  values.top_p = 0.95F;
  settings.sampling_defaults =
      sampling::TextSamplingDefaults{values, values, values};
  settings.speculative_decode =
      [](qwen4exp_legacy::LegacySession& session, std::size_t max_tokens,
         sampling::SamplerState& sampler, bool stop_at_eos) {
        return static_cast<GlmSession&>(session).DecodeStep(max_tokens, sampler,
                                                            stop_at_eos);
      };

  return std::make_shared<qwen4exp_legacy::LegacyTextRunner>(
      std::move(settings));
}

}  // namespace
bool ProbeGlm53Gguf(const core::GgufReader& reader) {
  const auto architecture = reader.GetMetadataString("general.architecture");
  return architecture == std::optional<std::string_view>{"glm5-next"} ||
         architecture == std::optional<std::string_view>{"glm5next"};
}

}  // namespace gufo::models::glm53_flash

void glm53_flash_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_glm53_flash::kProvider_glm53_flash);
  registry.AddTextProvider({
      .id = "glm53-flash",
      .probe_gguf = &gufo::models::glm53_flash::ProbeGlm53Gguf,
      .create = &gufo::models::glm53_flash::CreateRunner,
  });
}
