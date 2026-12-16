#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_LEGACY_LEGACY_RUNNER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_LEGACY_LEGACY_RUNNER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/text.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen4exp_legacy {

/// One model session as the text-runner bridge needs it.
class LegacySession {
public:
  virtual ~LegacySession() = default;

  virtual bool Append(std::span<const std::int32_t> tokens,
                      std::string* error) = 0;
  /// Processes prompt[offset, offset + count). Sessions that continue a prompt
  /// by absolute position (GLM Sync) override it; the default appends the
  /// slice.
  virtual bool Prefill(std::span<const std::int32_t> prompt, std::size_t offset,
                       std::size_t count, std::string* error) {
    return Append(prompt.subspan(offset, count), error);
  }
  virtual std::span<const float> Logits() const = 0;
  virtual std::uint32_t Position() const = 0;
  virtual std::uint32_t Capacity() const = 0;
  virtual void Reset() = 0;
  virtual void SetCancellationCheck(std::function<bool()>) {}
  virtual std::size_t AllocatedBytes() const = 0;

  /// Whole-state snapshots. A session that cannot snapshot declares it and
  /// the runner advertises no continuation.
  virtual bool CanSnapshot() const { return false; }
  virtual std::size_t SnapshotBytes() const { return 0; }
  virtual bool SaveSnapshot(std::span<std::uint8_t>, std::string*) const {
    return false;
  }
  virtual bool RestoreSnapshot(std::span<const std::uint8_t>, std::string*) {
    return false;
  }
};

struct LegacyRunnerSettings {
  std::string model_id;
  std::string state_abi;
  std::uint32_t max_context{0};
  std::uint32_t vocab_size{0};
  std::size_t prefill_chunk{8192};
  /// Upper bound of one session snapshot; zero disables continuation.
  std::size_t max_snapshot_bytes{0};
  /// Worst-case device state of one request (session plus snapshot scratch).
  std::size_t per_request_state_bytes{0};
  /// DecodeStep may verify several draft tokens in one call.
  bool multi_token_decode{false};
  /// The host advances the last selected token after DecodeStep.
  bool final_token_advance_required{true};
  std::vector<std::uint8_t> compatibility_identity;
  std::function<std::unique_ptr<LegacySession>()> make_session;
  std::function<std::vector<ext::TextRunnerToken>(std::string_view)> tokenize;
  std::function<std::string(std::span<const ext::TextRunnerToken>)> decode;
  std::function<std::optional<std::vector<ext::TextRunnerToken>>(
      const ext::ChatRequest&)>
      render;
  std::function<bool(ext::TextRunnerToken)> is_stop;
  /// Reconciles model-private draft bookkeeping with a reused prefix.
  std::function<void(LegacySession&, std::span<const ext::TextRunnerToken>)>
      prepare_prefix_reuse;
  /// Registered tool dialect this runner selects; empty keeps the built-in
  /// identity of ToolFormat().
  std::string tool_dialect_id;
  std::function<ext::InitialOutputState(const ext::ChatRequest&)>
      initial_output_state;
  /// Optional speculative decode over the session; nullopt falls back to the
  /// ordinary one-token step.
  std::function<std::optional<ext::TextDecodeStep>(
      LegacySession&, std::size_t, sampling::SamplerState&, bool stop_at_eos)>
      speculative_decode;
  std::optional<sampling::TextSamplingDefaults> sampling_defaults;
  sampling::TextModelPreset sampling_preset{
      sampling::TextModelPreset::kUnspecified};
};

/// EOS, EOT, EOM and the EOG list the artifact declares as stop tokens.
[[nodiscard]] std::vector<std::int32_t> StopTokens(
    const core::GgufReader& reader);

/// Canonical opaque identity for a legacy runner's checkpoints: the state
/// ABI, context, artifact fingerprints and draft policy that change restored
/// semantics.
[[nodiscard]] std::vector<std::uint8_t> LegacyCompatibilityIdentity(
    std::string_view state_abi, std::uint32_t max_context,
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    bool has_draft, std::uint32_t max_draft_tokens);

/// Text runner over a LegacySession: AR prefill/decode plus whole-state
/// continuation through the component cache when the session snapshots.
class LegacyTextRunner final : public ext::HipTextModelRunner {
public:
  explicit LegacyTextRunner(LegacyRunnerSettings settings);
  ~LegacyTextRunner() override;

  [[nodiscard]] ext::TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] ext::TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<ext::TextExecutionPlan> SupportedPlans()
      const override;

  [[nodiscard]] std::uint32_t VocabularySize() const override;
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] std::vector<ext::TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<ext::TextRunnerToken>>
  RenderAndTokenize(const ext::ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const ext::TextRunnerToken> tokens) const override;
  [[nodiscard]] std::string ToolDialectId() const override;
  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ext::ChatRequest& request) const override;

  [[nodiscard]] std::unique_ptr<ext::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram_bytes) const override;
  [[nodiscard]] std::unique_ptr<ext::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override;
  void ReconcileComponentState(ext::TextRunnerState& state,
                               std::size_t position) const override;

  void PreparePrefixReuse(
      ext::TextRunnerState& state,
      std::span<const ext::TextRunnerToken> prefix) const override;
  [[nodiscard]] ext::TextPrefillStep Prefill(
      ext::TextRunnerState& state, std::span<const ext::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  [[nodiscard]] ext::TextDecodeSelection SelectNext(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override;
  [[nodiscard]] std::optional<ext::TextDecodeSelection> PreviewFirstToken(
      ext::TextRunnerState& state,
      sampling::SamplerState& sampler) const override;
  void Advance(ext::TextRunnerState& state,
               ext::TextRunnerToken token) const override;
  [[nodiscard]] ext::TextDecodeStep DecodeStep(
      ext::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;
  [[nodiscard]] std::size_t CheckpointPosition(
      const ext::TextRunnerState& state) const override;

private:
  class State;
  class Slot;
  class Adapter;
  struct Impl;
  LegacyRunnerSettings settings_;
  std::shared_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen4exp_legacy

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_LEGACY_LEGACY_RUNNER_HPP_
