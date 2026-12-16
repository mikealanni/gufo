#include "src/models/qwen4exp_legacy/legacy_runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/host_budget.hpp"

namespace gufo::models::qwen4exp_legacy {
namespace {

constexpr cache::ComponentId kStateComponent{1};

class ReadySignal final : public cache::CompletionSignal {
public:
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

[[nodiscard]] cache::Completion ReadyCompletion() {
  return cache::Completion(std::make_unique<ReadySignal>());
}

void MergeLoaded(std::vector<std::pair<std::size_t, std::size_t>>& loaded,
                 std::size_t first, std::size_t end) {
  loaded.emplace_back(first, end);
  std::sort(loaded.begin(), loaded.end());
  std::vector<std::pair<std::size_t, std::size_t>> merged;
  for (const auto& [start, stop] : loaded) {
    if (!merged.empty() && start <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, stop);
    } else {
      merged.emplace_back(start, stop);
    }
  }
  loaded = std::move(merged);
}

}  // namespace

std::vector<std::int32_t> StopTokens(const core::GgufReader& reader) {
  std::vector<std::int32_t> tokens;
  for (const char* key :
       {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id"}) {
    if (const auto id = reader.GetMetadataUint32(key)) {
      tokens.push_back(static_cast<std::int32_t>(*id));
    }
  }
  const auto* meta = reader.FindMetadata("tokenizer.ggml.eog_token_ids");
  if (meta == nullptr) {
    return tokens;
  }
  const auto append = [&tokens](const auto& ids) {
    for (const auto id : ids) {
      tokens.push_back(static_cast<std::int32_t>(id));
    }
  };
  if (const auto* ids = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    append(*ids);
  } else if (const auto* ids =
                 std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    append(*ids);
  }
  return tokens;
}

std::vector<std::uint8_t> LegacyCompatibilityIdentity(
    std::string_view state_abi, std::uint32_t max_context,
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    bool has_draft, std::uint32_t max_draft_tokens) {
  std::string identity;
  identity += "state_abi=";
  identity += state_abi;
  identity += "\ncontext=";
  identity += std::to_string(max_context);
  identity += "\nartifact=";
  identity += artifact_fingerprint;
  if (has_draft) {
    identity += "\ndraft_backend=legacy-dflash2-history-v1\ndraft_artifact=";
    identity += draft_fingerprint;
    identity += "\ndraft_max_tokens=";
    identity += std::to_string(max_draft_tokens);
  }
  return {identity.begin(), identity.end()};
}

struct LegacyTextRunner::Impl {
  explicit Impl(LegacyRunnerSettings s) : settings(std::move(s)) {}
  LegacyRunnerSettings settings;
};

class LegacyTextRunner::Slot final : public cache::Slot {
public:
  explicit Slot(std::unique_ptr<LegacySession> session)
      : session_(std::move(session)) {}

  [[nodiscard]] bool IsValid() const noexcept override {
    return session_ != nullptr;
  }

  [[nodiscard]] LegacySession& session() { return *session_; }
  [[nodiscard]] std::uint32_t position() const noexcept { return position_; }
  void set_position(std::uint32_t position) noexcept { position_ = position; }

  void InvalidateSnapshot() noexcept {
    snapshot_valid_ = false;
    snapshot_.clear();
  }
  [[nodiscard]] std::vector<std::uint8_t>& snapshot() { return snapshot_; }
  [[nodiscard]] bool snapshot_valid() const noexcept { return snapshot_valid_; }
  void set_snapshot_valid(bool value) noexcept { snapshot_valid_ = value; }

  std::vector<std::uint8_t> restore;
  std::vector<std::pair<std::size_t, std::size_t>> loaded;
  std::uint32_t restore_position{0};
  bool restoring{false};
  bool failed{false};

private:
  std::unique_ptr<LegacySession> session_;
  std::uint32_t position_{0};
  std::vector<std::uint8_t> snapshot_;
  bool snapshot_valid_{false};
};

class LegacyTextRunner::Adapter final : public cache::Adapter {
public:
  explicit Adapter(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override {
    if (StateBytes() == 0) {
      return {{.block_bytes = 4096, .blocks = 1, .metadata_bytes = 4096}};
    }
    const std::size_t block = StateBytes();
    const std::size_t blocks = std::max<std::size_t>(ram_bytes / block, 1);
    return {{.block_bytes = block, .blocks = blocks, .metadata_bytes = 4096}};
  }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    const bool snapshots = StateBytes() != 0;
    return {.continuation = snapshots,
            .persistent_encoding = snapshots,
            .shared_restore = false};
  }

  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    if (StateBytes() == 0) {
      return {};
    }
    descriptor_ =
        cache::ComponentDescriptor{.id = kStateComponent,
                                   .layout_version = 1,
                                   .kind = cache::ComponentKind::kPrivateState,
                                   .row_bytes = 0,
                                   .rows_per_chunk = 0,
                                   .state_bytes = StateBytes(),
                                   .window_rows = 0};
    return {&descriptor_, 1};
  }

  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return impl_->settings.compatibility_identity;
  }

  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    return std::make_unique<Slot>(impl_->settings.make_session());
  }

  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    if (StateBytes() == 0) {
      return {};
    }
    return {{.id = kStateComponent, .valid_rows = As(slot).position()}};
  }

  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    if (end < first) {
      throw std::invalid_argument("invalid prefill range");
    }
    return {end};
  }

  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    state.restoring = true;
    state.failed = false;
    state.loaded.clear();
    state.restore_position = 0;
    if (StateBytes() == 0) {
      if (!positions.empty()) {
        throw std::invalid_argument("unexpected continuation position");
      }
      return;
    }
    if (positions.size() != 1 || !(positions.front().id == kStateComponent)) {
      throw std::invalid_argument("missing continuation position");
    }
    state.restore_position = static_cast<std::uint32_t>(std::min<cache::Rows>(
        positions.front().valid_rows, impl_->settings.max_context));
    state.restore.assign(StateBytes(), std::uint8_t{0});
  }

  [[nodiscard]] cache::Completion CapturePrivate(
      const cache::Slot& slot, cache::ComponentId id,
      std::span<std::byte> bytes, cache::Stream& stream) override {
    return CapturePrivatePiece(slot, id, 0, bytes, stream);
  }

  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream&) override {
    auto& state = As(const_cast<cache::Slot&>(slot));
    if (StateBytes() == 0 || !(id == kStateComponent) ||
        offset > StateBytes() || bytes.size() > StateBytes() - offset) {
      throw std::invalid_argument("invalid continuation capture");
    }
    if (!state.snapshot_valid()) {
      auto& snapshot = state.snapshot();
      snapshot.assign(StateBytes(), std::uint8_t{0});
      std::string error;
      const std::size_t used = state.session().SnapshotBytes();
      if (used > snapshot.size() ||
          !state.session().SaveSnapshot(std::span(snapshot).first(used),
                                        &error)) {
        throw std::runtime_error("continuation capture failed: " + error);
      }
      state.set_snapshot_valid(true);
    }
    std::memcpy(bytes.data(), state.snapshot().data() + offset, bytes.size());
    return ReadyCompletion();
  }

  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId, cache::Rows,
                                              cache::Rows, std::span<std::byte>,
                                              cache::Stream&) override {
    throw std::logic_error("no append components");
  }

  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override {
    throw std::logic_error("no append components");
  }

  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> bytes,
                                              cache::Stream& stream) override {
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  }

  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream&) override {
    auto& state = As(slot);
    if (!state.restoring || StateBytes() == 0 || !(id == kStateComponent) ||
        offset > StateBytes() || bytes.size() > StateBytes() - offset) {
      throw std::invalid_argument("invalid continuation load");
    }
    std::memcpy(state.restore.data() + offset, bytes.data(), bytes.size());
    MergeLoaded(state.loaded, offset, offset + bytes.size());
    return ReadyCompletion();
  }

  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override {
    auto& state = As(slot);
    if (state.failed) {
      return false;
    }
    if (StateBytes() == 0) {
      return positions.empty();
    }
    if (!state.restoring || positions.size() != 1 ||
        !(positions.front().id == kStateComponent) ||
        positions.front().valid_rows != state.restore_position) {
      return false;
    }
    const bool complete = state.loaded.size() == 1 &&
                          state.loaded.front().first == 0 &&
                          state.loaded.front().second == StateBytes();
    if (!complete) {
      return false;
    }
    std::string error;
    bool ok = false;
    if (state.restore_position == 0) {
      state.session().Reset();
      ok = true;
    } else {
      ok = state.session().RestoreSnapshot(state.restore, &error);
    }
    if (!ok) {
      state.failed = true;
      state.restoring = false;
      return false;
    }
    state.set_position(state.restore_position);
    state.InvalidateSnapshot();
    state.restoring = false;
    state.restore.clear();
    state.loaded.clear();
    return true;
  }

  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override {
    auto& state = As(slot);
    try {
      state.session().Reset();
    } catch (...) {
      return false;
    }
    state.set_position(0);
    state.InvalidateSnapshot();
    state.restoring = false;
    state.failed = false;
    state.restore.clear();
    state.loaded.clear();
    return true;
  }

private:
  [[nodiscard]] std::size_t StateBytes() const {
    return impl_->settings.max_snapshot_bytes;
  }
  [[nodiscard]] static Slot& As(cache::Slot& slot) {
    return dynamic_cast<Slot&>(slot);
  }
  [[nodiscard]] static const Slot& As(const cache::Slot& slot) {
    return dynamic_cast<const Slot&>(slot);
  }

  std::shared_ptr<Impl> impl_;
  mutable cache::ComponentDescriptor descriptor_{};
};

class LegacyTextRunner::State final : public ext::TextRunnerState {
public:
  State(Slot& slot, cache::Adapter& adapter)
      : slot_(&slot), adapter_(&adapter) {}

  void Invalidate() noexcept override {
    slot_->session().Reset();
    slot_->set_position(0);
    slot_->InvalidateSnapshot();
    (void)adapter_;
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    slot_->session().SetCancellationCheck(check);
  }

  [[nodiscard]] ext::TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = slot_->session().AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] Slot& slot() const { return *slot_; }

private:
  Slot* slot_;
  cache::Adapter* adapter_;
};

LegacyTextRunner::LegacyTextRunner(LegacyRunnerSettings settings)
    : settings_(std::move(settings)),
      impl_(std::make_shared<Impl>(settings_)) {}

LegacyTextRunner::~LegacyTextRunner() = default;

ext::TextRunnerDescriptor LegacyTextRunner::Descriptor() const {
  const bool snapshots = settings_.max_snapshot_bytes != 0;
  return {
      .model_id = settings_.model_id,
      .state_abi = settings_.state_abi,
      .max_context = settings_.max_context,
      .capabilities =
          ext::TextRunnerCapabilities{
              .incremental_prefill = true,
              .final_token_advance_required =
                  settings_.final_token_advance_required,
              .incremental_text_is_exact = true,
              .multi_token_decode = settings_.multi_token_decode,
              .prefix_reuse = snapshots,
              .partial_prefill_retention = true,
          },
      .sampling_defaults = settings_.sampling_defaults,
      .sampling_preset = settings_.sampling_preset,
      .scheduling =
          ext::TextSchedulingProfile{
              .pass_tokens = settings_.prefill_chunk,
              .max_layer_groups = 1,
              .max_yield_decode_width = 1,
          },
  };
}

ext::TextRunnerResourceClaim LegacyTextRunner::ResourceClaim() const {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  std::optional<std::size_t> capacity;
  if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
    capacity = free_bytes;
  }
  const bool snapshots = settings_.max_snapshot_bytes != 0;
  ext::TextRunnerResourceClaim claim;
  claim.state_capacity_bytes = capacity;
  claim.per_request_state_bytes = settings_.per_request_state_bytes != 0
                                      ? settings_.per_request_state_bytes
                                      : settings_.max_snapshot_bytes;
  claim.temporary_scratch_bytes = 0;
  if (snapshots) {
    claim.retained_snapshot_capacity_bytes = ext::HostSnapshotBudgetBytes();
    claim.retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes();
  }
  claim.requires_device_runtime_lock = true;
  return claim;
}

std::vector<ext::TextExecutionPlan> LegacyTextRunner::SupportedPlans() const {
  return {{.kind = ext::TextExecutionPlanKind::kSerial, .physical_width = 1}};
}

std::uint32_t LegacyTextRunner::VocabularySize() const {
  return settings_.vocab_size;
}

std::shared_ptr<const sampling::ConstraintVocabulary>
LegacyTextRunner::BuildConstraintVocabulary() const {
  if (settings_.vocab_size == 0) {
    return nullptr;
  }
  return std::make_shared<const sampling::ConstraintVocabulary>(
      settings_.vocab_size, [this](std::uint32_t id) {
        const std::array<ext::TextRunnerToken, 1> token{id};
        return sampling::ConstraintVocabulary::Piece{settings_.decode(token),
                                                     settings_.is_stop(id)};
      });
}

std::vector<ext::TextRunnerToken> LegacyTextRunner::Tokenize(
    std::string_view text) const {
  return settings_.tokenize(text);
}

std::optional<std::vector<ext::TextRunnerToken>>
LegacyTextRunner::RenderAndTokenize(const ext::ChatRequest& request) const {
  return settings_.render(request);
}

std::string LegacyTextRunner::Decode(
    std::span<const ext::TextRunnerToken> tokens) const {
  return settings_.decode(tokens);
}

std::string LegacyTextRunner::ToolDialectId() const {
  if (!settings_.tool_dialect_id.empty()) {
    return settings_.tool_dialect_id;
  }
  return ext::TextModelRunner::ToolDialectId();
}

ext::InitialOutputState LegacyTextRunner::InitialOutputState(
    const ext::ChatRequest& request) const {
  if (settings_.initial_output_state) {
    return settings_.initial_output_state(request);
  }
  return ext::InitialOutputState::kAuto;
}

std::unique_ptr<ext::ComponentCacheResources>
LegacyTextRunner::CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                                std::size_t) const {
  hip::ComponentCacheHooks hooks{
      [] { return ext::HostSnapshotCeilingBytes(); },
      [](std::string_view message) {
        std::fprintf(stderr, "[legacy cache] %.*s\n",
                     static_cast<int>(message.size()), message.data());
      },
      [](std::string_view message) {
        std::fprintf(stderr, "[legacy cache] %.*s\n",
                     static_cast<int>(message.size()), message.data());
      }};
  return hip::CreateHipComponentCacheResources(std::make_unique<Adapter>(impl_),
                                               ledger, std::move(hooks));
}

std::unique_ptr<ext::TextRunnerState> LegacyTextRunner::BindComponentState(
    cache::Adapter& adapter, cache::Slot& slot) const {
  auto& legacy = dynamic_cast<Adapter&>(adapter);
  (void)legacy;
  return std::make_unique<State>(dynamic_cast<Slot&>(slot), adapter);
}

void LegacyTextRunner::ReconcileComponentState(ext::TextRunnerState& state,
                                               std::size_t position) const {
  auto& legacy = dynamic_cast<State&>(state);
  if (legacy.slot().position() != position) {
    throw std::logic_error(
        "restored position does not match the cache frontier");
  }
}

void LegacyTextRunner::PreparePrefixReuse(
    ext::TextRunnerState& state,
    std::span<const ext::TextRunnerToken> prefix) const {
  if (settings_.prepare_prefix_reuse) {
    settings_.prepare_prefix_reuse(dynamic_cast<State&>(state).slot().session(),
                                   prefix);
  }
}

ext::TextPrefillStep LegacyTextRunner::Prefill(
    ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt,
    std::size_t offset, std::size_t max_input_tokens) const {
  auto& legacy = dynamic_cast<State&>(state);
  auto& slot = legacy.slot();
  if (offset > prompt.size()) {
    throw std::invalid_argument("prefill offset exceeds the prompt");
  }
  if (offset != slot.position()) {
    throw std::logic_error("prefill offset does not match retained state");
  }
  const std::size_t remaining = prompt.size() - offset;
  const std::size_t budget =
      max_input_tokens == 0 ? remaining : std::min(remaining, max_input_tokens);
  const std::size_t take = std::min(budget, settings_.prefill_chunk);
  if (take == 0) {
    return {.consumed_tokens = 0, .decode_ready = false};
  }
  std::vector<std::int32_t> tokens;
  tokens.reserve(offset + take);
  for (std::size_t i = 0; i < offset + take; ++i) {
    tokens.push_back(static_cast<std::int32_t>(prompt[i]));
  }
  std::string error;
  if (!slot.session().Prefill(tokens, offset, take, &error)) {
    legacy.Invalidate();
    throw std::runtime_error("prefill failed: " + error);
  }
  slot.set_position(slot.session().Position());
  slot.InvalidateSnapshot();
  return {.consumed_tokens = take,
          .decode_ready = offset + take == prompt.size()};
}

ext::TextDecodeSelection LegacyTextRunner::SelectNext(
    ext::TextRunnerState& state, sampling::SamplerState& sampler) const {
  auto& legacy = dynamic_cast<State&>(state);
  auto& slot = legacy.slot();
  if (slot.position() >= settings_.max_context) {
    return {.stop = true, .piece = {}};
  }
  const auto logits = slot.session().Logits();
  if (logits.empty()) {
    throw std::runtime_error("token selection has no logits");
  }
  const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
  if (state.stop_at_eos() &&
      settings_.is_stop(static_cast<ext::TextRunnerToken>(token))) {
    return {.stop = true, .token = 0, .piece = {}};
  }
  const ext::TextRunnerToken selected =
      static_cast<ext::TextRunnerToken>(token);
  return {.stop = false,
          .token = selected,
          .piece = settings_.decode(
              std::span<const ext::TextRunnerToken>(&selected, 1))};
}

std::optional<ext::TextDecodeSelection> LegacyTextRunner::PreviewFirstToken(
    ext::TextRunnerState& state, sampling::SamplerState& sampler) const {
  return SelectNext(state, sampler);
}

void LegacyTextRunner::Advance(ext::TextRunnerState& state,
                               ext::TextRunnerToken token) const {
  auto& legacy = dynamic_cast<State&>(state);
  auto& slot = legacy.slot();
  const std::int32_t input = static_cast<std::int32_t>(token);
  std::string error;
  if (!slot.session().Append({&input, 1}, &error)) {
    legacy.Invalidate();
    throw std::runtime_error("decode failed: " + error);
  }
  slot.set_position(slot.session().Position());
  slot.InvalidateSnapshot();
}

std::size_t LegacyTextRunner::CheckpointPosition(
    const ext::TextRunnerState& state) const {
  return dynamic_cast<const State&>(state).slot().position();
}

ext::TextDecodeStep LegacyTextRunner::DecodeStep(
    ext::TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (settings_.speculative_decode) {
    auto& legacy = dynamic_cast<State&>(state);
    if (auto step =
            settings_.speculative_decode(legacy.slot().session(), max_tokens,
                                         sampler, state.stop_at_eos())) {
      legacy.slot().set_position(legacy.slot().session().Position());
      legacy.slot().InvalidateSnapshot();
      return std::move(*step);
    }
  }
  return ext::TextModelRunner::DecodeStep(state, max_tokens, sampler);
}

}  // namespace gufo::models::qwen4exp_legacy
