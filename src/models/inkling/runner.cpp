#include "src/models/inkling/runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/legacy_rocm/legacy_text.hpp"
#include "src/families/qwen/legacy_rocm/snapshot_cache.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/models/inkling/chat_template.hpp"
#include "src/models/inkling/gpu/engine.hpp"
#include "src/models/inkling/runtime/config.hpp"
#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/hip/component_cache_resources.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace gufo::models::inkling {
namespace {

using ext::ChatRequest;
using ext::ChatRole;
using ext::TextDecodeSelection;
using ext::TextDecodeStep;
using ext::TextExecutionPlan;
using ext::TextExecutionPlanKind;
using ext::TextModelRunner;
using ext::TextPrefillStep;
using ext::TextRunnerAdvance;
using ext::TextRunnerDecode;
using ext::TextRunnerDescriptor;
using ext::TextRunnerResourceClaim;
using ext::TextRunnerState;
using ext::TextRunnerToken;

constexpr std::string_view kStateAbi = "inkling-rocm-session-v1";
constexpr std::size_t kPrefillChunk = 8192;

std::vector<std::int32_t> EngineTokens(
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
// becomes ` thinking` ... `</think>`, and `<|content_invoke_tool_json|>{"name":
// ..,"args":{..}}<|end_message|>` becomes a native tool call.
class InklingOutputTranslator {
public:
  std::string Feed(std::string_view piece) {
    if (piece == "<|content_thinking|>") {
      phase_ = Phase::kThinking;
      return " thinking\n";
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
        const bool closed = think_closed_;
        think_closed_ = false;
        think_tail_.clear();
        return closed ? std::string() : std::string("\n</think>\n\n");
      }
      if (ended == Phase::kTool) {
        return NativeCall();
      }
      return {};
    }
    if (piece == "<|message_model|>" || piece == "<|message_tool|>") {
      phase_ = Phase::kHeader;
      return {};
    }
    if (piece.size() > 4 && piece.starts_with("<|") && piece.ends_with("|>")) {
      return {};
    }
    if (phase_ == Phase::kHeader) {
      return {};
    }
    if (phase_ == Phase::kTool) {
      tool_ += piece;
      return {};
    }
    if (phase_ == Phase::kThinking) {
      think_tail_ += piece;
      if (think_tail_.find("</think>") != std::string::npos) {
        think_closed_ = true;
      }
      if (think_tail_.size() > 8) {
        think_tail_.erase(0, think_tail_.size() - 8);
      }
    }
    return std::string(piece);
  }

private:
  enum class Phase : std::uint8_t { kNone, kHeader, kThinking, kText, kTool };

  [[nodiscard]] std::string NativeCall() const {
    try {
      const auto call = gufo::json::parse(tool_);
      const auto* name = call.find("name");
      if (name == nullptr || !name->is_string()) {
        return tool_;
      }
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

class InklingState final : public TextRunnerState {
public:
  using Slot = legacy::SnapshotAdapter<gpu::Session>::Slot;

  explicit InklingState(Slot& slot) : slot_(&slot) {}

  void Invalidate() noexcept override {
    try {
      slot_->reset(*slot_->session);
    } catch (...) {
    }
    slot_->position = 0;
    translator = {};
  }

  [[nodiscard]] ext::TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = slot_->session->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] gpu::Session& session() const { return *slot_->session; }
  [[nodiscard]] std::size_t position() const noexcept {
    return slot_->position;
  }
  void set_position(std::size_t position) noexcept {
    slot_->position = position;
  }

  InklingOutputTranslator translator;
  double draft_yield{2.0};
  std::size_t plain_steps{0};

private:
  Slot* slot_;
};

InklingState& Require(TextRunnerState& state) {
  auto* inkling = dynamic_cast<InklingState*>(&state);
  if (inkling == nullptr) {
    throw std::logic_error("text runner state is not Inkling");
  }
  return *inkling;
}

const InklingState& Require(const TextRunnerState& state) {
  const auto* inkling = dynamic_cast<const InklingState*>(&state);
  if (inkling == nullptr) {
    throw std::logic_error("text runner state is not Inkling");
  }
  return *inkling;
}

class InklingRunner final : public ext::HipTextModelRunner {
public:
  static constexpr std::size_t kWarmupTokens = 8192;
  static constexpr std::size_t kMaxDraftWidth = 7;
  static constexpr float kDraftConfidence = 0.75F;
  static constexpr double kMinDraftYield = 1.2;
  static constexpr double kYieldSmoothing = 0.25;
  static constexpr std::size_t kProbeInterval = 8;

  InklingRunner(std::shared_ptr<gpu::Model> model,
                std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                std::vector<std::int32_t> stop_tokens,
                std::uint32_t max_context, std::size_t draft_width,
                cache::Identity identity)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        stop_tokens_(std::move(stop_tokens)),
        max_context_(max_context),
        draft_width_(std::min(draft_width, kMaxDraftWidth)),
        identity_(std::move(identity)) {
    MeasureSessionBytes();
    Warmup();
  }

  void MeasureSessionBytes() {
    std::string error;
    auto probe = model_->CreateSession(max_context_, &error);
    if (probe == nullptr) {
      throw std::runtime_error("Failed to create Inkling session: " + error);
    }
    if (draft_width_ > 0) {
      probe->PrepareDraft();
    }
    session_bytes_ = probe->AllocatedBytes();
    state_bytes_ = session_bytes_ +
                   static_cast<std::size_t>(model_->config().vocab_unpadded) *
                       sizeof(float) +
                   (std::size_t{256} << 20);
  }

  void Warmup() const {
    const char* disabled = std::getenv("GUFO_WARMUP");
    if (disabled != nullptr && disabled[0] == '0') {
      return;
    }
    try {
      const std::size_t room = max_context_ > 128 ? max_context_ - 128 : 0;
      const std::size_t length = std::min<std::size_t>(kWarmupTokens, room);
      if (length < 1024) {
        return;
      }
      const auto started = std::chrono::steady_clock::now();
      std::string error;
      auto session = model_->CreateSession(
          static_cast<std::uint32_t>(length + 16), &error);
      if (session == nullptr) {
        server::Logger::Warn("loader", "event=warmup_skipped reason=" + error);
        return;
      }
      const auto unit = tokenizer_->Encode(
          "The quick brown fox jumps over the lazy dog while the engine warms "
          "its kernels. ");
      if (unit.empty()) {
        return;
      }
      std::vector<std::int32_t> prompt;
      prompt.reserve(length);
      for (std::size_t i = 0; i < length; ++i) {
        prompt.push_back(static_cast<std::int32_t>(unit[i % unit.size()]));
      }
      if (!session->Append(prompt, &error)) {
        server::Logger::Warn("loader", "event=warmup_failed reason=" + error);
        return;
      }
      for (int step = 0; step < 4; ++step) {
        const std::int32_t next = 1;
        if (!session->Append({&next, 1}, &error)) {
          break;
        }
      }
      const auto elapsed = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started)
                               .count();
      server::Logger::Info(
          "loader", "event=warmup_completed tokens=" + std::to_string(length) +
                        " elapsed_s=" + std::to_string(elapsed));
    } catch (const std::exception& failure) {
      server::Logger::Warn(
          "loader",
          std::string("event=warmup_failed reason=") + failure.what());
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    sampling::TextSamplingValues values;
    values.temperature = 1.0F;
    values.top_k = 0;
    values.top_p = 1.0F;
    return {
        .model_id = "Inkling 2 Mini",
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            ext::TextRunnerCapabilities{
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = draft_width_ > 0,
                .batched_multi_token_decode = draft_width_ > 0,
                .batched_multi_token_decode_max_width =
                    draft_width_ > 0 ? gpu::Model::kMaxDecodeBatch : 0,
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
        .per_request_state_bytes = session_bytes_,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = ext::HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= gpu::Model::kMaxDecodeBatch; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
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

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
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
      if (!message.images.empty()) {
        throw std::invalid_argument("Inkling does not support image input");
      }
      messages.push_back({std::string(legacy::RoleName(message.role)),
                          message.content + message.framing_suffix,
                          message.thought,
                          message.name,
                          message.tool_call_id,
                          {}});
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
      for (const auto& tool : request.tools) {
        chat_options.tools.push_back(
            {tool.name, tool.description, tool.parameters_json});
      }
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
      std::fprintf(stderr, "[inkling cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    if (transfers) {
      hooks.transfer_streams = transfers->native_streams;
      hooks.transfer_leases = transfers->leases;
    }
    typename legacy::SnapshotAdapter<gpu::Session>::Hooks state_hooks;
    state_hooks.create = [model = model_, max_context = max_context_,
                          draft = draft_width_] {
      std::string error;
      auto session = model->CreateSession(max_context, &error);
      if (session == nullptr) {
        throw std::runtime_error("Failed to create Inkling session: " + error);
      }
      if (draft > 0) {
        session->PrepareDraft();
      }
      return session;
    };
    state_hooks.reset = [](gpu::Session& session) { session.Reset(); };
    state_hooks.capture = [](gpu::Session& session) {
      std::string error;
      auto snapshot = session.SaveSnapshot(&error);
      if (snapshot == nullptr) {
        throw std::runtime_error("Inkling snapshot failed: " + error);
      }
      std::vector<std::uint8_t> payload(snapshot->PayloadBytes());
      if (!snapshot->CopyPayloadTo(payload)) {
        throw std::runtime_error("Inkling snapshot copy failed");
      }
      return payload;
    };
    state_hooks.restore = [](gpu::Session& session,
                             std::span<const std::uint8_t> payload) {
      std::string error;
      if (!session.RestoreSnapshot(payload, &error)) {
        throw std::runtime_error("Inkling snapshot restore failed: " + error);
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
    return std::make_unique<InklingState>(
        dynamic_cast<InklingState::Slot&>(slot));
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& inkling = Require(state);
    if (inkling.position() != position) {
      throw std::logic_error(
          "Inkling restored position does not match the cache frontier");
    }
  }

  void PreparePrefixReuse(TextRunnerState&,
                          std::span<const TextRunnerToken>) const override {}

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& inkling = Require(state);
    if (offset != inkling.position()) {
      throw std::logic_error("Inkling prefill offset does not match state");
    }
    inkling.translator = {};
    if (offset >= prompt.size()) {
      throw std::logic_error("Inkling prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min<std::size_t>({std::max<std::size_t>(max_input_tokens, 1),
                               prompt.size() - offset, kPrefillChunk});
    std::string error;
    if (!inkling.session().Append(
            EngineTokens(prompt.subspan(offset, consumed)), &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling prefill failed: " + error);
    }
    inkling.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& inkling = Require(state);
    if (inkling.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    std::int32_t token = inkling.session().Argmax();
    if (!sampler.CanSelectArgmax(static_cast<sampling::TokenId>(token))) {
      const auto logits = inkling.session().Logits();
      if (logits.empty()) {
        throw std::runtime_error("Inkling token selection has no logits");
      }
      token = static_cast<std::int32_t>(sampler.Sample(logits));
    }
    if (inkling.stop_at_eos() && IsStop(token)) {
      return {.stop = true, .token = 0, .piece = {}};
    }
    return {.stop = false,
            .token = static_cast<TextRunnerToken>(token),
            .piece = [&] {
              auto peek = inkling.translator;
              return peek.Feed(tokenizer_->DecodeToken(token));
            }()};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& inkling = Require(state);
    const std::int32_t input = EngineTokens({&token, 1}).front();
    std::string error;
    if (!inkling.session().Append({&input, 1}, &error)) {
      inkling.Invalidate();
      throw std::runtime_error("Inkling decode failed: " + error);
    }
    inkling.set_position(inkling.position() + 1);
    inkling.translator.Feed(tokenizer_->DecodeToken(token));
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 || advances.size() > gpu::Model::kMaxDecodeBatch) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    struct Lane {
      const TextRunnerAdvance* advance;
      InklingState* inkling;
      std::int32_t input;
    };
    std::vector<Lane> lanes;
    lanes.reserve(advances.size());
    for (const auto& advance : advances) {
      try {
        auto& inkling = Require(advance.state.get());
        const std::int32_t input = EngineTokens({&advance.token, 1}).front();
        lanes.push_back({&advance, &inkling, input});
      } catch (...) {
        if (advance.failure == nullptr) {
          throw;
        }
        *advance.failure = std::current_exception();
      }
    }
    if (lanes.size() < 2) {
      AdvanceLanesIndividually(lanes);
      return;
    }
    std::vector<gpu::Session*> sessions;
    std::vector<std::int32_t> inputs;
    sessions.reserve(lanes.size());
    inputs.reserve(lanes.size());
    for (const auto& lane : lanes) {
      sessions.push_back(&lane.inkling->session());
      inputs.push_back(lane.input);
    }
    std::string error;
    if (!model_->DecodeBatch(sessions, inputs, &error)) {
      AdvanceLanesIndividually(lanes);
      return;
    }
    for (const auto& lane : lanes) {
      lane.inkling->set_position(lane.inkling->position() + 1);
      lane.inkling->translator.Feed(
          tokenizer_->DecodeToken(lane.advance->token));
    }
  }

  template<typename LaneRange>
  void AdvanceLanesIndividually(const LaneRange& lanes) const {
    for (const auto& lane : lanes) {
      try {
        Advance(*lane.inkling, lane.advance->token);
      } catch (...) {
        if (lane.advance->failure == nullptr) {
          throw;
        }
        *lane.advance->failure = std::current_exception();
      }
    }
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (draft_width_ == 0 || decodes.size() < 2 ||
        decodes.size() > gpu::Model::kMaxDecodeBatch) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    struct Lane {
      std::size_t index;
      InklingState* inkling;
      sampling::SamplerState* sampler;
      std::optional<sampling::SamplerState> working;
      std::optional<TextDecodeSelection> plain;
      std::vector<std::int32_t> block;
    };
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<Lane> lanes;
    lanes.reserve(decodes.size());
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        auto& inkling = Require(decodes[i].state.get());
        auto& sampler = decodes[i].sampler.get();
        const std::size_t max_tokens = decodes[i].max_tokens;
        if (max_tokens == 0) {
          throw std::invalid_argument(
              "text runner decode step budget must be at least one token");
        }
        const auto plain_lane = [&]() {
          auto selection = SelectNext(inkling, sampler);
          if (selection.stop) {
            steps[i].stop = true;
            return;
          }
          const std::int32_t input =
              EngineTokens({&selection.token, 1}).front();
          lanes.push_back({i,
                           &inkling,
                           &sampler,
                           std::nullopt,
                           std::move(selection),
                           {input}});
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
        std::size_t width =
            std::min<std::size_t>({draft_width_, max_tokens - 1,
                                   max_context_ - inkling.position() - 1});
        auto& session = inkling.session();
        sampling::SamplerState working = sampler;
        std::int32_t anchor = session.Argmax();
        if (!working.CanSelectArgmax(static_cast<sampling::TokenId>(anchor))) {
          anchor = static_cast<std::int32_t>(working.Sample(session.Logits()));
        }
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
        while (keep < width && confidence[keep] >= kDraftConfidence) {
          ++keep;
        }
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
    if (lanes.empty()) {
      return steps;
    }

    std::string error;
    bool ok = true;
    if (lanes.size() == 1) {
      ok = lanes[0].inkling->session().AppendAll(lanes[0].block, &error);
    } else {
      std::vector<gpu::Session*> sessions;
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
      for (auto& lane : lanes) {
        lane.inkling->Invalidate();
        steps[lane.index].failure = std::make_exception_ptr(std::runtime_error(
            "Inkling batched verification failed: " + error));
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
        if (!working.CanSelectArgmax(static_cast<sampling::TokenId>(sampled))) {
          sampled =
              static_cast<std::int32_t>(working.Sample(session.Logits(row)));
        }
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
             .piece =
                 inkling.translator.Feed(tokenizer_->DecodeToken(sampled))});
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

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& inkling = Require(state);
    if (draft_width_ == 0 || max_tokens < 2 ||
        inkling.position() + 2 > max_context_) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    if (inkling.draft_yield < kMinDraftYield &&
        ++inkling.plain_steps % kProbeInterval != 0) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    std::size_t width = std::min<std::size_t>(
        {draft_width_, max_tokens - 1, max_context_ - inkling.position() - 1});
    auto& session = inkling.session();
    sampling::SamplerState working = sampler;
    const auto pick = [&](std::int32_t greedy, std::uint32_t row,
                          bool last) -> std::int32_t {
      if (working.CanSelectArgmax(static_cast<sampling::TokenId>(greedy))) {
        return greedy;
      }
      return static_cast<std::int32_t>(
          working.Sample(last ? session.Logits() : session.Logits(row)));
    };
    const std::int32_t anchor = pick(session.Argmax(), 0, true);
    if (IsStop(anchor)) {
      return {.selections = {}, .stop = true};
    }
    std::vector<std::int32_t> block(width + 1, anchor);
    std::vector<float> confidence(width);
    std::string error;
    if (!session.Draft(anchor, {block.data() + 1, width}, confidence,
                       kDraftConfidence)) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    std::size_t keep = 0;
    while (keep < width && confidence[keep] >= kDraftConfidence) {
      ++keep;
    }
    if (keep == 0) {
      inkling.draft_yield += kYieldSmoothing * (1.0 - inkling.draft_yield);
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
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
    sampler.CopyDrawStateFrom(working);
    step.stop = stopped;
    step.draft_rounds = 1;
    step.draft_tokens = width;
    step.draft_accepted_tokens = kept - 1;
    inkling.draft_yield +=
        kYieldSmoothing * (static_cast<double>(kept) - inkling.draft_yield);
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return Require(state).position();
  }

private:
  [[nodiscard]] bool IsStop(std::int32_t token) const {
    return std::find(stop_tokens_.begin(), stop_tokens_.end(), token) !=
           stop_tokens_.end();
  }

  std::shared_ptr<gpu::Model> model_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::vector<std::int32_t> stop_tokens_;
  std::uint32_t max_context_;
  std::size_t draft_width_;
  cache::Identity identity_;
  std::size_t session_bytes_{0};
  std::size_t state_bytes_{0};
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateInklingTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  if (!options.reader) {
    if (error != nullptr) {
      *error = "Inkling needs a GGUF reader";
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
      *error = "Inkling context must be at least two tokens";
    }
    return nullptr;
  }
  std::size_t draft_width = 0;
  if (!options.speculative.off &&
      options.speculative.backend == ext::TextSpeculativeBackend::kDFlash) {
    const auto* draft = ext::FindOption<std::string>(options.provider_options,
                                                     "--dflash-model");
    if (draft == nullptr || draft->empty()) {
      if (error != nullptr) {
        *error = "Inkling DFlash2 drafting requires --dflash-model";
      }
      return nullptr;
    }
    if (!model->LoadDrafter(*draft, error)) {
      return nullptr;
    }
    draft_width = std::clamp<std::size_t>(
        static_cast<std::size_t>(options.speculative.max_draft_tokens), 1,
        InklingRunner::kMaxDraftWidth);
  } else if (const char* env = std::getenv("INKLING_DRAFT")) {
    draft_width = static_cast<std::size_t>(std::atoi(env));
  }
  cache::Identity identity = [] {
    static constexpr std::string_view kIdentity =
        "schema=gufo-text-continuation-v2\nmodel_kind=inkling2\n"
        "state_abi=inkling-rocm-session-v1\nposition_policy=absolute-v1\n"
        "adapters=none\n";
    return cache::Identity(kIdentity.begin(), kIdentity.end());
  }();
  return std::make_shared<InklingRunner>(std::move(model), std::move(tokenizer),
                                         legacy::StopTokens(*options.reader),
                                         max_context, draft_width,
                                         std::move(identity));
}

}  // namespace gufo::models::inkling
