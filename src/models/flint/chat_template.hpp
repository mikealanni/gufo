#ifndef GUFO_MODELS_FLINT_CHAT_TEMPLATE_HPP_
#define GUFO_MODELS_FLINT_CHAT_TEMPLATE_HPP_

#include <span>
#include <string>
#include <string_view>

#include "src/families/qwen/text/chat_template.hpp"

namespace gufo::models::flint {

// Flint control tokens as written in the artifact's chat template.
inline constexpr std::string_view kSystemTag = "<|system|>";
inline constexpr std::string_view kUserTag = "<|user|>";
inline constexpr std::string_view kAssistantTag = "<|assistant|>";
inline constexpr std::string_view kThinkOpen = "<think>";
inline constexpr std::string_view kThinkClose = "</think>";
inline constexpr std::string_view kDeveloperTag = "<|developer|>";
inline constexpr std::string_view kObservationTag = "<|observation|>";

struct ChatTemplateOptions {
  bool enable_thinking{false};
};

// Convenience: system + single user turn.
[[nodiscard]] std::string RenderPrompt(std::string_view system,
                                       std::string_view user,
                                       const ChatTemplateOptions& options = {});

// Mirrors the GGUF Jinja template, including the tool preamble and the
// artifact's <tool_call><arg_key>...</arg_key><arg_value>...</arg_value> form.
[[nodiscard]] std::string RenderChat(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools,
    const ChatTemplateOptions& options = {});

}  // namespace gufo::models::flint

#endif  // GUFO_MODELS_FLINT_CHAT_TEMPLATE_HPP_
