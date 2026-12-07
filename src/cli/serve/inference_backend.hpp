#ifndef GUFO_SERVER_INFERENCE_BACKEND_HPP_
#define GUFO_SERVER_INFERENCE_BACKEND_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace gufo::hip {
class QwenGpuModel;
}

namespace gufo::models::deepseek_v4_flash {
class Model;
}

namespace gufo::models::flint::gpu {
class Model;
}  // namespace gufo::models::flint::gpu
namespace gufo::models::laguna::gpu {
class Model;
}  // namespace gufo::models::laguna::gpu
namespace gufo::models::ling32::gpu {
class Model;
}  // namespace gufo::models::ling32::gpu
namespace gufo::models::inkling::gpu {
class Model;
}  // namespace gufo::models::inkling::gpu
namespace gufo::models::glm53_flash {
class Model;
}
namespace gufo::models::raon1 {
class Model;
}

namespace gufo::models::qwen38_flash_next {
class Model;
}

namespace gufo::tokenization {
class QwenTokenizer;
}

namespace gufo::server {

enum class TextSpeculativeBackend : std::uint8_t {
  kDisabled,
  kDFlash,
  kDSpark,
  kMtp,   ///< Qwen MTP draft block
  kAuto,  ///< Qwen DFlash2 and MTP together, chosen per request
};

struct TextSpeculativeConfig {
  TextSpeculativeBackend backend{TextSpeculativeBackend::kDisabled};
  std::string draft_model_path;
  /// With kAuto: the MTP GGUF (or "embedded"); draft_model_path is DFlash2.
  std::string secondary_model_path;
  /// Optional second MTP GGUF for tool and code requests.
  std::string code_model_path;
  std::uint32_t max_draft_tokens{7};
  std::uint32_t min_draft_tokens{1};
  speculative::DFlashDraftPolicy dflash_policy{
      speculative::DFlashDraftPolicy::kAdaptive};
};

struct TextDiskCacheConfig {
  std::filesystem::path directory;
  std::size_t capacity_bytes{TextRunnerDiskCacheOptions::kDefaultCapacityBytes};
  /// Zero selects the automatic host RAM budget after session allocation.
  std::size_t staging_capacity_bytes{0};
  std::string model_artifact_fingerprint;
  std::string draft_model_artifact_fingerprint;
};

/// Thread-safe HTTP inference facade over shared immutable GPU model resources
/// and a bounded pool of request-owned executor sessions.
class InferenceBackend final : public TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;
  using TextGenerationBackend::start_chat;

  InferenceBackend();
  ~InferenceBackend() override;

  InferenceBackend(const InferenceBackend&) = delete;
  InferenceBackend& operator=(const InferenceBackend&) = delete;
  InferenceBackend(InferenceBackend&&) = delete;
  InferenceBackend& operator=(InferenceBackend&&) = delete;

  /// Loads weights from a GGUF file. Returns false and sets *error on failure.
  bool load(const std::string& model_path, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            const TextSpeculativeConfig& speculative_config = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            const std::string& vision_model_path = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

#if defined(ENGINE_ENABLE_HIP)
  /// Installs a previously loaded model without duplicating mapped weights.
  bool load(std::shared_ptr<const hip::QwenGpuModel> model, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

  /// Installs a previously loaded DeepSeek model with request-owned sessions.
  bool load(std::shared_ptr<models::deepseek_v4_flash::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

  /// Installs a previously loaded Qwen3.8-Flash-Next model with
  /// request-owned sessions, the model's tokenizer, and host-memory
  /// continuation snapshots.
  bool load(std::shared_ptr<models::qwen38_flash_next::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded Flint model with request-owned sessions and
  /// host-memory continuation snapshots.
  bool load(std::shared_ptr<models::flint::gpu::Model> model,
            std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
            std::vector<std::int32_t> stop_tokens, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded Inkling 2 model with request-owned sessions.
  bool load(std::shared_ptr<models::inkling::gpu::Model> model,
            std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
            std::vector<std::int32_t> stop_tokens, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            std::size_t draft_width = 0,
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded Laguna model with request-owned sessions.
  /// No disk-cache snapshot support yet (the engine has none).
  bool load(std::shared_ptr<models::laguna::gpu::Model> model,
            std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
            std::vector<std::int32_t> stop_tokens, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {});
  /// Installs a previously loaded Ling-3.2 model with request-owned sessions.
  /// Continuation snapshots live in host memory and, when configured, on disk.
  /// `mtp` drafts with the model's own MTP layer for plain greedy requests.
  bool load(std::shared_ptr<models::ling32::gpu::Model> model,
            std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
            std::vector<std::int32_t> stop_tokens, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {}, bool mtp = false);
  /// Installs a previously loaded Raon-1 model with request-owned sessions.
  /// No snapshot/fork support yet (the engine has none).
  bool load(std::shared_ptr<models::raon1::Model> model,
            std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
            std::vector<std::int32_t> stop_tokens, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {}, bool draft = false,
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

  /// Installs a previously loaded GLM-5.3-Flash model with request-owned
  /// sessions, the artifact's tokenizer, and host-memory continuation
  /// snapshots.
  bool load(std::shared_ptr<models::glm53_flash::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
#endif

  /// Stable model identifier used in API responses.
  [[nodiscard]] std::string model_id() const override;
  [[nodiscard]] bool ready() const override;
  [[nodiscard]] bool device_lost() const override;
  [[nodiscard]] bool supports_images() const override;
  [[nodiscard]] std::string model_path() const override;
  [[nodiscard]] std::string build_info() const override;
  [[nodiscard]] SamplingDefaults sampling_defaults() const override;
  [[nodiscard]] std::uint32_t max_context() const override;
  [[nodiscard]] std::vector<SessionState> session_states() const override;
  [[nodiscard]] ReasoningOptions reasoning_defaults() const override;
  [[nodiscard]] bool jev_gate_enabled() const override;
  [[nodiscard]] bool jev_gate_agent_enabled() const override;
  [[nodiscard]] bool jev_finish_enabled() const override;
  [[nodiscard]] bool jev_goal_enabled() const override;
  [[nodiscard]] std::optional<std::pair<float, float>> JevPreAnswer(
      std::string_view question, std::string_view context) const override;
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest& request) const override;
  void set_model_id(const std::string& model_id);
  void set_served_artifact(const std::string& model_path,
                           const std::string& build_info);
  void set_sampling_defaults(std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             sampling::SamplingOverrides supplied =
                                 sampling::SamplingOverrides::All());
  void set_reasoning_defaults(const ReasoningOptions& reasoning);
  void set_jev_gate_enabled(bool enabled);
  void set_jev_gate_agent_enabled(bool enabled);
  void set_jev_pre_enabled(bool enabled);
  void set_jev_finish_enabled(bool enabled);
  void set_jev_goal_enabled(bool enabled);

  /// Plain text completion (no chat framing).
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const sampling::SamplingConfig& sampling,
                  const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true) override;

  /// Framed chat conversation; returns the assistant reply.
  Result chat(const ChatRequest& request, std::size_t max_tokens,
              const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) override;

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      bool stream_output = false) override;

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true) override;

  Result chat(const std::vector<tokenization::ChatMessage>& messages,
              std::size_t max_tokens, const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {});

  /// Token count of raw text (no generation).
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override;

  /// Prompt tokens of a chat request as generation would prepare them.
  [[nodiscard]] std::optional<std::size_t> count_chat_tokens(
      const ChatRequest& request) const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_INFERENCE_BACKEND_HPP_
