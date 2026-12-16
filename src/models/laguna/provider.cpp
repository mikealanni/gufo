#include <gufo/ext/generated/laguna_constants.hpp>
#include <gufo/ext/registry.hpp>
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
#include "src/models/laguna/chat_template.hpp"
#include "src/models/laguna/gpu/engine.hpp"
#include "src/models/laguna/runtime/config.hpp"
#include "src/models/qwen4exp_legacy/legacy_runner.hpp"

namespace gufo::models::laguna {
namespace {

using gpu::Model;
using gpu::Session;

class LagunaSession final : public qwen4exp_legacy::LegacySession {
public:
  LagunaSession(std::shared_ptr<Model> model, std::uint32_t max_context)
      : session_(model->CreateSession(max_context + Session::kMaxVerifyRows)) {
    if (session_ == nullptr) {
      throw std::runtime_error("failed to create a Laguna session");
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

private:
  std::unique_ptr<Session> session_;
};

std::vector<ext::TextRunnerToken> Tokenize(
    const tokenization::QwenTokenizer& tokenizer, std::string_view text) {
  const auto tokens = tokenizer.Encode(text);
  return {tokens.begin(), tokens.end()};
}

std::optional<std::vector<ext::TextRunnerToken>> RenderChat(
    const tokenization::QwenTokenizer& tokenizer,
    const ext::ChatRequest& request) {
  std::vector<ChatMessage> messages;
  messages.reserve(request.messages.size());
  for (const auto& message : request.messages) {
    ChatMessage converted;
    switch (message.role) {
      case ext::ChatRole::kSystem:
      case ext::ChatRole::kDeveloper:
        converted.role = "system";
        break;
      case ext::ChatRole::kUser:
        converted.role = "user";
        break;
      case ext::ChatRole::kAssistant:
        converted.role = "assistant";
        break;
      case ext::ChatRole::kTool:
        converted.role = "tool";
        break;
    }
    converted.content = message.content;
    converted.reasoning_content = message.thought;
    messages.push_back(std::move(converted));
  }
  ChatTemplateOptions options;
  options.enable_thinking = request.reasoning.enabled.value_or(false);
  return Tokenize(tokenizer, RenderPrompt(messages, options));
}

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  auto created =
      tokenization::QwenTokenizer::CreateFromGguf(*options.reader, error);
  if (!created) {
    return nullptr;
  }
  std::shared_ptr<tokenization::QwenTokenizer> tokenizer = std::move(created);
  const std::uint32_t max_context =
      options.max_context != 0 ? options.max_context : 65536;
  gpu::EngineOptions engine_options;
  engine_options.max_context = max_context;
  auto model = Model::Load(options.model_path, engine_options, error);
  if (!model) {
    return nullptr;
  }
  const auto& config = model->config();

  qwen4exp_legacy::LegacyRunnerSettings settings;
  settings.model_id = "Laguna";
  settings.state_abi = "laguna-rocm-session-v1";
  settings.max_context = max_context;
  settings.vocab_size = config.vocab_size;
  settings.prefill_chunk = 4096;
  settings.max_snapshot_bytes = 0;
  settings.final_token_advance_required = false;
  settings.compatibility_identity =
      qwen4exp_legacy::LegacyCompatibilityIdentity(
          settings.state_abi, max_context,
          options.disk_cache.model_artifact_fingerprint, {}, false, 0);
  settings.make_session = [model, max_context] {
    return std::make_unique<LagunaSession>(model, max_context);
  };
  settings.tokenize = [tokenizer](std::string_view text) {
    return Tokenize(*tokenizer, text);
  };
  settings.decode = [tokenizer](std::span<const ext::TextRunnerToken> tokens) {
    return tokenizer->Decode(
        std::span<const tokenization::TokenId>(tokens.data(), tokens.size()));
  };
  settings.render = [tokenizer](const ext::ChatRequest& request) {
    return RenderChat(*tokenizer, request);
  };
  settings.initial_output_state = [](const ext::ChatRequest& request) {
    return request.reasoning.enabled.value_or(false)
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  };
  const auto stop_tokens = qwen4exp_legacy::StopTokens(*options.reader);
  settings.is_stop = [tokenizer, stop_tokens](ext::TextRunnerToken token) {
    return tokenizer->IsStopToken(token) ||
           std::find(stop_tokens.begin(), stop_tokens.end(),
                     static_cast<std::int32_t>(token)) != stop_tokens.end();
  };

  return std::make_shared<qwen4exp_legacy::LegacyTextRunner>(
      std::move(settings));
}

}  // namespace
bool ProbeLagunaGguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture") ==
         std::optional<std::string_view>{"laguna"};
}

}  // namespace gufo::models::laguna

void laguna_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_laguna::kProvider_laguna);
  registry.AddTextProvider({
      .id = "laguna",
      .probe_gguf = &gufo::models::laguna::ProbeLagunaGguf,
      .create = &gufo::models::laguna::CreateRunner,
  });
}
