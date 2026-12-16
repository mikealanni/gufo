#include "src/models/ling32/runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/legacy_rocm/legacy_text.hpp"
#include "src/families/qwen/legacy_rocm/snapshot_cache.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/ling32/chat_template.hpp"
#include "src/models/ling32/gpu/engine.hpp"
#include "src/models/ling32/runtime/config.hpp"
#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace gufo::models::ling32 {
namespace {

using ext::ChatMessage;
using ext::ChatRequest;
using ext::ChatRole;
using ext::TextDecodeSelection;
using ext::TextDecodeStep;
using ext::TextExecutionPlan;
using ext::TextExecutionPlanKind;
using ext::TextModelRunner;
using ext::TextPrefillStep;
using ext::TextRunnerDescriptor;
using ext::TextRunnerResourceClaim;
using ext::TextRunnerState;
using ext::TextRunnerToken;

constexpr std::string_view kStateAbi = "ling32-rocm-session-v1";
constexpr std::size_t kPrefillChunk = 16384;

std::vector<std::int32_t> EngineTokens(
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

class Ling32State final : public TextRunnerState {
public:
  using Slot = legacy::SnapshotAdapter<gpu::Session>::Slot;

  explicit Ling32State(Slot& slot) : slot_(&slot) {}

  void Invalidate() noexcept override {
    try {
      slot_->reset(*slot_->session);
    } catch (...) {
    }
    slot_->position = 0;
  }

  [[nodiscard]] gpu::Session& session() const noexcept {
    return *slot_->session;
  }
  [[nodiscard]] std::size_t position() const noexcept {
    return slot_->position;
  }
  void set_position(std::size_t position) noexcept {
    slot_->position = position;
  }

private:
  Slot* slot_;
};

Ling32State& Require(TextRunnerState& state) {
  auto* ling = dynamic_cast<Ling32State*>(&state);
  if (ling == nullptr) {
    throw std::logic_error("text runner state is not Ling-3.2");
  }
  return *ling;
}

const Ling32State& Require(const TextRunnerState& state) {
  const auto* ling = dynamic_cast<const Ling32State*>(&state);
  if (ling == nullptr) {
    throw std::logic_error("text runner state is not Ling-3.2");
  }
  return *ling;
}

class Ling32Runner final : public ext::HipTextModelRunner {
public:
  Ling32Runner(std::shared_ptr<gpu::Model> model,
               std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
               std::vector<std::int32_t> stop_tokens, std::uint32_t max_context,
               cache::Identity identity, bool mtp, std::uint32_t mtp_drafts)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        identity_(std::move(identity)),
        mtp_(mtp),
        mtp_drafts_(std::clamp<std::uint32_t>(mtp_drafts, 1, 7)) {
    MeasureStateBytes();
  }

  void MeasureStateBytes() {
    std::string error;
    auto probe = model_->CreateSession(max_context_, &error);
    if (probe == nullptr) {
      throw std::runtime_error("Failed to create Ling-3.2 session: " + error);
    }
    state_bytes_ = probe->SnapshotBytes();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    sampling::TextSamplingValues values;
    values.temperature = 1.0F;
    values.top_k = 20;
    values.top_p = 0.95F;
    return {
        .model_id = "Ling-3.2-Air",
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            ext::TextRunnerCapabilities{
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = mtp_,
                .prefix_reuse = true,
            },
        .sampling_defaults =
            sampling::TextSamplingDefaults{values, values, values},
        .scheduling = ext::TextSchedulingProfile{.pass_tokens = kPrefillChunk,
                                                 .max_layer_groups = 1,
                                                 .max_yield_decode_width = 1},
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
      if (!message.images.empty()) {
        throw std::invalid_argument("Ling-3.2 does not support image input");
      }
      messages.push_back({std::string(legacy::RoleName(message.role)),
                          message.content + message.framing_suffix,
                          message.thought,
                          {}});
      if (message.role == ChatRole::kDeveloper) {
        messages.back().role = "system";
      }
      for (const auto& call : message.tool_calls) {
        models::ling32::ChatToolCall converted;
        converted.name = call.name;
        for (const auto& argument : call.arguments) {
          converted.arguments.emplace_back(argument.name, argument.value);
        }
        messages.back().tool_calls.push_back(std::move(converted));
      }
    }
    models::ling32::ChatTemplateOptions chat_options;
    chat_options.enable_thinking = ThinkingEnabled(request);
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      for (const auto& tool : request.tools) {
        chat_options.tools.push_back({tool.name, tool.description,
                                      tool.parameters_json,
                                      tool.definition_json});
      }
    }
    chat_options.require_tool_call =
        !chat_options.tools.empty() &&
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
    tokenization::TokenizerOptions options;
    options.parse_special_tokens = true;
    return tokenizer_->Encode(
        models::ling32::RenderPrompt(messages, chat_options), options);
  }

  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {" thinking", "</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {"thinking", "</think>"};
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ThinkingEnabled(request) ? ext::InitialOutputState::kThought
                                    : ext::InitialOutputState::kText;
  }

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram_bytes) const override {
    return MakeResources(ledger, gufo::hip::PlanComponentTransfers(1));
  }

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      cache::ResourceLedger& ledger, std::size_t ram_bytes,
      std::size_t sessions) const override {
    return MakeResources(ledger, gufo::hip::PlanComponentTransfers(sessions));
  }

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources> MakeResources(
      cache::ResourceLedger& ledger,
      gufo::hip::ComponentTransferPlan transfers) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return ext::HostSnapshotCeilingBytes(); };
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[ling32 cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    hooks.transfer_streams = transfers.native_streams;
    hooks.transfer_leases = transfers.leases;
    typename legacy::SnapshotAdapter<gpu::Session>::Hooks state_hooks;
    state_hooks.create = [model = model_, max_context = max_context_,
                          mtp = mtp_] {
      std::string error;
      auto session = model->CreateSession(max_context, &error);
      if (session == nullptr) {
        throw std::runtime_error("Failed to create Ling-3.2 session: " + error);
      }
      if (mtp) {
        session->EnableMtp();
      }
      return session;
    };
    state_hooks.reset = [mtp = mtp_](gpu::Session& session) {
      session.Reset();
      if (mtp) {
        session.EnableMtp();
      }
    };
    state_hooks.capture = [](gpu::Session& session) {
      std::vector<std::uint8_t> payload(session.SnapshotBytes());
      std::string error;
      if (!session.SaveSnapshot(payload, &error)) {
        throw std::runtime_error("Ling-3.2 snapshot failed: " + error);
      }
      return payload;
    };
    state_hooks.restore = [](gpu::Session& session,
                             std::span<const std::uint8_t> payload) {
      std::string error;
      if (!session.RestoreSnapshot(payload, &error)) {
        throw std::runtime_error("Ling-3.2 snapshot restore failed: " + error);
      }
      return static_cast<std::size_t>(session.Position());
    };
    state_hooks.state_bytes = state_bytes_;
    state_hooks.identity = identity_;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<legacy::SnapshotAdapter<gpu::Session>>(
            std::move(state_hooks)),
        ledger, std::move(hooks));
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    (void)dynamic_cast<legacy::SnapshotAdapter<gpu::Session>&>(adapter);
    return std::make_unique<Ling32State>(
        dynamic_cast<Ling32State::Slot&>(slot));
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    if (Require(state).position() != position) {
      throw std::logic_error(
          "Ling-3.2 restored position does not match the cache frontier");
    }
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& ling = Require(state);
    if (offset != ling.position()) {
      throw std::logic_error("Ling-3.2 prefill offset does not match state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Ling-3.2 prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min<std::size_t>({std::max<std::size_t>(max_input_tokens, 1),
                               prompt.size() - offset, kPrefillChunk});
    std::string error;
    if (!ling.session().Append(EngineTokens(prompt.subspan(offset, consumed)),
                               &error)) {
      ling.Invalidate();
      throw std::runtime_error("Ling-3.2 prefill failed: " + error);
    }
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& ling = Require(state);
    if (ling.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto& logits = ling.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("Ling-3.2 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (ling.stop_at_eos() && IsStop(token)) {
      return {.stop = true, .token = 0, .piece = {}};
    }
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = std::string(tokenizer_->DecodeToken(token))};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& ling = Require(state);
    const std::int32_t input = EngineTokens({&token, 1}).front();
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

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& ling = Require(state);
    if (!mtp_ || max_tokens < 2 ||
        !sampler.config().can_use_unmodified_argmax() ||
        ling.position() + mtp_drafts_ + 2 > max_context_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    auto first = SelectNext(state, sampler);
    if (first.stop) {
      return {.selections = {}, .stop = true};
    }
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
      if (best != tokens[keep + 1] || IsStop(best)) {
        break;
      }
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
    return Require(state).position();
  }

private:
  [[nodiscard]] static bool ThinkingEnabled(const ChatRequest& request) {
    if (request.reasoning.effort == ReasoningEffort::kMinimal) {
      return false;
    }
    return request.reasoning.enabled.value_or(true);
  }

  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<gpu::Model> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  std::size_t state_bytes_{0};
  bool mtp_;
  std::uint32_t mtp_drafts_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateLing32TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  if (!options.reader) {
    if (error != nullptr) {
      *error = "Ling-3.2 needs a GGUF reader";
    }
    return nullptr;
  }
  auto model = gpu::Model::Load(options.model_path, error);
  if (model == nullptr) {
    return nullptr;
  }
  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*options.reader, error);
  if (tokenizer == nullptr) {
    return nullptr;
  }
  const std::uint32_t model_context = model->config().context_length;
  const std::uint32_t max_context =
      options.max_context == 0 ? model_context
                               : std::min(options.max_context, model_context);
  if (max_context < 2) {
    if (error != nullptr) {
      *error = "Ling-3.2 context must be at least two tokens";
    }
    return nullptr;
  }
  const bool mtp =
      !options.speculative.off &&
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;
  std::uint32_t mtp_drafts = 2;
  if (const char* env = std::getenv("LING_MTP_DRAFTS")) {
    mtp_drafts = static_cast<std::uint32_t>(std::atoi(env));
  }
  cache::Identity identity = [] {
    static constexpr std::string_view kIdentity =
        "schema=gufo-text-continuation-v2\nmodel_kind=ling32\n"
        "state_abi=ling32-rocm-session-v1\nposition_policy=absolute-v1\n"
        "adapters=none\n";
    return cache::Identity(kIdentity.begin(), kIdentity.end());
  }();
  return std::make_shared<Ling32Runner>(std::move(model), std::move(tokenizer),
                                        legacy::StopTokens(*options.reader),
                                        max_context, std::move(identity), mtp,
                                        mtp_drafts);
}

}  // namespace gufo::models::ling32
