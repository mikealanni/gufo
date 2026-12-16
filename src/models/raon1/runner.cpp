#include "src/models/raon1/runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/families/qwen/legacy_rocm/legacy_text.hpp"
#include "src/families/qwen/legacy_rocm/snapshot_cache.hpp"
#include "src/families/qwen/text/chat_template.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/raon1/engine.hpp"
#include "src/models/raon1/runtime/config.hpp"
#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace gufo::models::raon1 {
namespace {

using ext::ChatRequest;
using ext::TextDecodeSelection;
using ext::TextDecodeStep;
using ext::TextExecutionPlan;
using ext::TextExecutionPlanKind;
using ext::TextPrefillStep;
using ext::TextRunnerAdvance;
using ext::TextRunnerDescriptor;
using ext::TextRunnerResourceClaim;
using ext::TextRunnerState;
using ext::TextRunnerToken;

constexpr std::string_view kStateAbi = "raon1-rocm-session-v1";
constexpr std::size_t kPrefillChunk = 8192;

std::vector<std::int32_t> EngineTokens(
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

class Raon1State final : public TextRunnerState {
public:
  using Slot = legacy::SnapshotAdapter<Session>::Slot;

  explicit Raon1State(Slot& slot) : slot_(&slot) {}

  void Invalidate() noexcept override {
    try {
      slot_->reset(*slot_->session);
    } catch (...) {
    }
    slot_->position = 0;
  }

  [[nodiscard]] Session& session() const noexcept { return *slot_->session; }
  [[nodiscard]] std::size_t position() const noexcept {
    return slot_->position;
  }
  void set_position(std::size_t position) noexcept {
    slot_->position = position;
  }

private:
  Slot* slot_;
};

Raon1State& Require(TextRunnerState& state) {
  auto* raon1 = dynamic_cast<Raon1State*>(&state);
  if (raon1 == nullptr) {
    throw std::logic_error("text runner state is not Raon-1");
  }
  return *raon1;
}

const Raon1State& Require(const TextRunnerState& state) {
  const auto* raon1 = dynamic_cast<const Raon1State*>(&state);
  if (raon1 == nullptr) {
    throw std::logic_error("text runner state is not Raon-1");
  }
  return *raon1;
}

class Raon1Runner final : public ext::HipTextModelRunner {
public:
  Raon1Runner(std::shared_ptr<Model> model,
              std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
              std::vector<std::int32_t> stop_tokens, std::uint32_t max_context,
              cache::Identity identity, bool draft)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        identity_(std::move(identity)),
        draft_(draft) {
    MeasureStateBytes();
  }

  void MeasureStateBytes() {
    std::string error;
    auto probe = model_->CreateSession(&error);
    if (probe == nullptr) {
      throw std::runtime_error("Failed to create Raon-1 session: " + error);
    }
    const auto& config = model_->config();
    const std::size_t per_token =
        sizeof(std::int32_t) +
        static_cast<std::size_t>(config.NumMlaLayers()) *
            (config.kv_lora_rank + config.qk_rope_head_dim) * sizeof(float);
    state_bytes_ = probe->SnapshotBytes() +
                   static_cast<std::size_t>(max_context_) * per_token +
                   (std::size_t{256} << 20);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    sampling::TextSamplingValues values;
    values.temperature = 1.0F;
    values.top_k = 0;
    values.top_p = 0.95F;
    return {
        .model_id = "KRAON Raon-1 mini",
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            ext::TextRunnerCapabilities{
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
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

  template<typename Work>
  [[nodiscard]] bool RunOnBanks(std::size_t count, Work&& work) const {
    std::string error;
    if (count < 2 || count > kMaxConcurrentDecodes ||
        !model_->EnsureBanks(static_cast<int>(count), &error)) {
      return false;
    }
    std::vector<std::thread> workers;
    workers.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      workers.emplace_back([&work, index] { work(index); });
    }
    for (auto& worker : workers) {
      worker.join();
    }
    return true;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<std::exception_ptr> errors(advances.size());
    const bool ran = RunOnBanks(advances.size(), [&](std::size_t index) {
      const auto& advance = advances[index];
      auto& session = Require(advance.state.get()).session();
      session.BindBank(static_cast<int>(index));
      try {
        Advance(advance.state.get(), advance.token);
      } catch (...) {
        errors[index] = std::current_exception();
        if (advance.failure) {
          *advance.failure = errors[index];
        }
      }
      session.BindBank(-1);
    });
    if (!ran) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    for (std::size_t index = 0; index < advances.size(); ++index) {
      if (errors[index] && !advances[index].failure) {
        std::rethrow_exception(errors[index]);
      }
    }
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
    tokenization::ChatTemplateOptions options;
    options.dialect = tokenization::QwenChatDialect::kQwen38;
    options.enable_thinking = ThinkingEnabled(request);
    if (request.reasoning.effort) {
      switch (*request.reasoning.effort) {
        case ReasoningEffort::kMinimal:
        case ReasoningEffort::kLow:
          options.reasoning_effort = tokenization::QwenReasoningEffort::kLow;
          break;
        case ReasoningEffort::kMedium:
          options.reasoning_effort = tokenization::QwenReasoningEffort::kMedium;
          break;
        case ReasoningEffort::kHigh:
          options.reasoning_effort = tokenization::QwenReasoningEffort::kHigh;
          break;
        case ReasoningEffort::kXHigh:
        case ReasoningEffort::kMax:
          options.reasoning_effort = tokenization::QwenReasoningEffort::kXHigh;
          break;
      }
    }
    options.add_vision_id = false;
    std::string error;
    const auto tools =
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools};
    auto tokens = tokenization::QwenChatTemplate::RenderAndTokenize(
        *tokenizer_, request.messages, tools, options, &error);
    if (!tokens) {
      throw std::invalid_argument(error);
    }
    return std::vector<TextRunnerToken>(tokens->begin(), tokens->end());
  }

  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ThinkingEnabled(request) ? ext::InitialOutputState::kThought
                                    : ext::InitialOutputState::kText;
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {" thinking", "</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {"thinking", "</think>"};
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_->Decode(tokens);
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
      std::optional<gufo::hip::ComponentTransferPlan> transfers) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return ext::HostSnapshotCeilingBytes(); };
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[raon1 cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    typename legacy::SnapshotAdapter<Session>::Hooks state_hooks;
    state_hooks.create = [model = model_, draft = draft_] {
      std::string error;
      auto session = model->CreateSession(&error, draft);
      if (session == nullptr) {
        throw std::runtime_error("Failed to create Raon-1 session: " + error);
      }
      return session;
    };
    state_hooks.reset = [](Session& session) { session.Reset(); };
    state_hooks.capture = [](Session& session) {
      std::vector<std::uint8_t> payload(session.SnapshotBytes());
      std::string error;
      if (!session.SaveSnapshot(payload, &error)) {
        throw std::runtime_error("Raon-1 snapshot failed: " + error);
      }
      return payload;
    };
    state_hooks.restore = [](Session& session,
                             std::span<const std::uint8_t> payload) {
      std::string error;
      if (!session.RestoreSnapshot(payload, &error)) {
        throw std::runtime_error("Raon-1 snapshot restore failed: " + error);
      }
      return static_cast<std::size_t>(session.Position());
    };
    state_hooks.state_bytes = state_bytes_;
    state_hooks.identity = identity_;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<legacy::SnapshotAdapter<Session>>(
            std::move(state_hooks)),
        ledger, std::move(hooks));
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    (void)dynamic_cast<legacy::SnapshotAdapter<Session>&>(adapter);
    return std::make_unique<Raon1State>(dynamic_cast<Raon1State::Slot&>(slot));
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    if (Require(state).position() != position) {
      throw std::logic_error(
          "Raon-1 restored position does not match the cache frontier");
    }
  }

  void PreparePrefixReuse(TextRunnerState&,
                          std::span<const TextRunnerToken>) const override {}

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& raon1 = Require(state);
    if (offset != raon1.position()) {
      throw std::logic_error("Raon-1 prefill offset does not match state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Raon-1 prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min<std::size_t>({std::max<std::size_t>(max_input_tokens, 1),
                               prompt.size() - offset, kPrefillChunk});
    std::string error;
    raon1.session().SetPromptEnd(static_cast<std::uint32_t>(prompt.size()));
    if (!raon1.session().Sync(EngineTokens(prompt.subspan(offset, consumed)),
                              &error)) {
      raon1.Invalidate();
      throw std::runtime_error("Raon-1 prefill failed: " + error);
    }
    raon1.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& raon1 = Require(state);
    if (raon1.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = raon1.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("Raon-1 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (raon1.stop_at_eos() && IsStop(token)) {
      return {.stop = true, .token = 0, .piece = {}};
    }
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = std::string(tokenizer_->DecodeToken(token))};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& raon1 = Require(state);
    const std::int32_t input = EngineTokens({&token, 1}).front();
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
    if (max_tokens == 1 || !draft_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Raon-1 decode budget must be at least one token");
    }
    auto& raon1 = Require(state);
    if (raon1.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto before = raon1.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    Session::DecodeResult decoded;
    std::string error;
    const auto budget =
        std::min<std::size_t>(max_tokens, std::uint64_t{kMaxDraftTokens} + 1);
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
    step.lookup_tokens = after.history_drafted - before.history_drafted;
    step.lookup_accepted_tokens =
        after.history_accepted - before.history_accepted;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return Require(state).position();
  }

private:
  [[nodiscard]] static bool ThinkingEnabled(const ChatRequest& request) {
    return request.reasoning.enabled.value_or(true);
  }

  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<Model> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  std::size_t state_bytes_{0};
  bool draft_{false};
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateRaon1TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  if (!options.reader) {
    if (error != nullptr) {
      *error = "Raon-1 needs a GGUF reader";
    }
    return nullptr;
  }
  const auto config = ParseConfig(*options.reader, error);
  if (!config) {
    return nullptr;
  }
  EngineOptions engine_options;
  const bool draft =
      !options.speculative.off &&
      options.speculative.backend == ext::TextSpeculativeBackend::kDFlash;
  if (draft) {
    const auto* path = ext::FindOption<std::string>(options.provider_options,
                                                    "--dflash-model");
    if (path == nullptr || path->empty()) {
      if (error != nullptr) {
        *error = "Raon-1 DFlash2 drafting requires --dflash-model";
      }
      return nullptr;
    }
    engine_options.dflash_model_path = *path;
    engine_options.max_draft_tokens = std::clamp<std::uint32_t>(
        options.speculative.max_draft_tokens, 1, kMaxDraftTokens);
  }
  engine_options.max_context =
      options.max_context == 0
          ? std::min<std::uint32_t>(config->context_length, 32768)
          : std::min(options.max_context, config->context_length);
  auto model = Model::Load(options.model_path, engine_options, error);
  if (model == nullptr) {
    return nullptr;
  }
  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*options.reader, error);
  if (tokenizer == nullptr) {
    return nullptr;
  }
  cache::Identity identity = [] {
    static constexpr std::string_view kIdentity =
        "schema=gufo-text-continuation-v2\nmodel_kind=raon1\n"
        "state_abi=raon1-rocm-session-v1\nposition_policy=absolute-v1\n"
        "adapters=none\n";
    return cache::Identity(kIdentity.begin(), kIdentity.end());
  }();
  return std::make_shared<Raon1Runner>(std::move(model), std::move(tokenizer),
                                       legacy::StopTokens(*options.reader),
                                       engine_options.max_context,
                                       std::move(identity), draft);
}

}  // namespace gufo::models::raon1
