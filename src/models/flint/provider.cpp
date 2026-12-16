#include <gufo/ext/generated/flint_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_legacy/legacy_runner.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/flint/chat_template.hpp"
#include "src/models/flint/gpu/engine.hpp"
#include "src/models/flint/runtime/config.hpp"

namespace gufo::models::flint {
namespace {

using gpu::Model;
using gpu::Session;

class FlintSession final : public qwen4exp_legacy::LegacySession {
public:
  FlintSession(std::shared_ptr<Model> model, std::uint32_t max_context)
      : session_(model->CreateSession(max_context)) {
    if (session_ == nullptr) {
      throw std::runtime_error("failed to create a Flint session");
    }
  }

  bool Append(std::span<const std::int32_t> tokens,
              std::string* error) override {
    return session_->Append(tokens, error);
  }
  std::span<const float> Logits() const override { return session_->Logits(); }
  std::uint32_t Position() const override { return session_->Position(); }
  std::uint32_t Capacity() const override { return session_->Capacity(); }
  void Reset() override { session_->Reset(); }
  std::size_t AllocatedBytes() const override {
    return session_->AllocatedBytes();
  }
  bool CanSnapshot() const override { return true; }
  std::size_t SnapshotBytes() const override {
    return session_->SnapshotBytes();
  }
  bool SaveSnapshot(std::span<std::uint8_t> out,
                    std::string* error) const override {
    return session_->SaveSnapshot(out, error);
  }
  bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                       std::string* error) override {
    return session_->RestoreSnapshot(payload, error);
  }

private:
  std::unique_ptr<Session> session_;
};

std::vector<ext::TextRunnerToken> Tokenize(
    const std::shared_ptr<tokenization::QwenTokenizer>& tokenizer,
    std::string_view text) {
  const auto tokens = tokenizer->Encode(text);
  return {tokens.begin(), tokens.end()};
}

std::string Decode(const std::shared_ptr<tokenization::QwenTokenizer>& tokenizer,
                   std::span<const ext::TextRunnerToken> tokens) {
  return tokenizer->Decode(std::span<const tokenization::TokenId>(
      tokens.data(), tokens.size()));
}

std::optional<std::vector<ext::TextRunnerToken>> RenderChat(
    const std::shared_ptr<tokenization::QwenTokenizer>& tokenizer,
    const ext::ChatRequest& request) {
  ChatTemplateOptions options;
  options.enable_thinking = request.reasoning.enabled.value_or(false);
  const auto text =
      ::gufo::models::flint::RenderChat(request.messages, request.tools,
                                        options);
  auto tokens = Tokenize(tokenizer, text);
  return tokens;
}

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  auto created =
      tokenization::QwenTokenizer::CreateFromGguf(*options.reader, error);
  if (!created) {
    return nullptr;
  }
  std::shared_ptr<tokenization::QwenTokenizer> tokenizer = std::move(created);
  auto model = Model::Load(options.model_path, {}, error);
  if (!model) {
    return nullptr;
  }
  const auto& config = model->config();
  const std::uint32_t max_context = options.max_context != 0
                                       ? options.max_context
                                       : config.context_length;
  if (max_context == 0) {
    if (error != nullptr) {
      *error = "Flint context length is unknown";
    }
    return nullptr;
  }

  qwen4exp_legacy::LegacyRunnerSettings settings;
  settings.model_id = "Flint";
  settings.state_abi = "flint-rocm-session-v1";
  settings.max_context = max_context;
  settings.vocab_size = config.vocab_size;
  settings.prefill_chunk = 8192;
  settings.max_snapshot_bytes = model->SnapshotBytes(max_context);
  settings.compatibility_identity = std::vector<std::uint8_t>(
      settings.state_abi.begin(), settings.state_abi.end());
  settings.make_session = [model, max_context] {
    return std::make_unique<FlintSession>(model, max_context);
  };
  settings.tokenize = [tokenizer](std::string_view text) {
    return Tokenize(tokenizer, text);
  };
  settings.decode = [tokenizer](
                        std::span<const ext::TextRunnerToken> tokens) {
    return Decode(tokenizer, tokens);
  };
  settings.render = [tokenizer](const ext::ChatRequest& request) {
    return RenderChat(tokenizer, request);
  };
  settings.is_stop = [tokenizer](ext::TextRunnerToken token) {
    return tokenizer->IsStopToken(token);
  };
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_k = 20;
  values.top_p = 0.95F;
  settings.sampling_defaults =
      sampling::TextSamplingDefaults{values, values, values};

  return std::make_shared<qwen4exp_legacy::LegacyTextRunner>(
      std::move(settings));
}

}  // namespace
}  // namespace gufo::models::flint

void flint_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_flint::kProvider_flint);
  registry.AddTextProvider({
      .id = "flint",
      .create = &gufo::models::flint::CreateRunner,
  });
}
