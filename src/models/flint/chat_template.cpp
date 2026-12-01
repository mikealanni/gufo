#include "src/models/flint/chat_template.hpp"

#include <utility>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/flint/tool_calls.hpp"

namespace gufo::models::flint {
namespace {

std::string FlintText(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size();) {
    auto starts_with = [&](std::string_view needle) {
      return !needle.empty() && text.size() - i >= needle.size() &&
             text.compare(i, needle.size(), needle) == 0;
    };
    if (text[i] == '\0') {
      ++i;
      continue;
    }
    if (starts_with(kThinkOpen)) {
      i += kThinkOpen.size();
      continue;
    }
    if (starts_with(kThinkClose)) {
      i += kThinkClose.size();
      continue;
    }
    struct Escaped {
      std::string_view from;
      std::string_view to;
    };
    static constexpr Escaped kEsc[] = {
        {"<|begin_of_text|>", "&lt;|begin_of_text|&gt;"},
        {"<|end_of_text|>", "&lt;|end_of_text|&gt;"},
        {"<|system|>", "&lt;|system|&gt;"},
        {"<|developer|>", "&lt;|developer|&gt;"},
        {"<|user|>", "&lt;|user|&gt;"},
        {"<|assistant|>", "&lt;|assistant|&gt;"},
        {"<|observation|>", "&lt;|observation|&gt;"},
    };
    bool replaced = false;
    for (const auto& e : kEsc) {
      if (starts_with(e.from)) {
        out.append(e.to);
        i += e.from.size();
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      out.push_back(text[i]);
      ++i;
    }
  }
  return out;
}

std::string PythonJson(std::string_view text) {
  try {
    return json::parse(text).tojson();
  } catch (const std::exception&) {
    return std::string(text);
  }
}

std::string ToolJson(const tokenization::ChatTool& tool) {
  if (!tool.definition_json.empty()) {
    try {
      const auto definition = json::parse(tool.definition_json);
      const auto* function = definition.find("function");
      return (function != nullptr ? *function : definition).tojson();
    } catch (const std::exception&) {
    }
  }
  auto function = json::Value::object();
  function["name"] = json::Value(tool.name);
  if (!tool.description.empty())
    function["description"] = json::Value(tool.description);
  function["parameters"] = tool.parameters_json.empty()
                               ? json::parse("{}")
                               : json::parse(tool.parameters_json);
  return function.tojson();
}

void AppendToolsPrompt(std::string& output,
                       std::span<const tokenization::ChatTool> tools) {
  if (tools.empty())
    return;
  output += kSystemTag;
  output +=
      "\n# Tools\n\nYou may call one or more functions to assist with the user "
      "query.\n\nYou are provided with function signatures within "
      "<tools></tools> XML tags:\n<tools>\n";
  for (const auto& tool : tools) {
    output += ToolJson(tool);
    output.push_back('\n');
  }
  output +=
      "</tools>\n\nFor each function call, output the function name and "
      "arguments within the following XML format:\n"
      "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>"
      "{arg-value-1}</arg_value>...</tool_call>\n";
}

void AppendToolCalls(
    std::string& output,
    const std::vector<tokenization::ChatMessage::ToolCall>& calls) {
  for (const auto& call : calls) {
    output += kToolCallOpen;
    output += call.name;
    for (const auto& argument : call.arguments) {
      output += kArgKeyOpen;
      output += argument.name;
      output += kArgKeyClose;
      output += kArgValueOpen;
      output +=
          argument.is_string ? argument.value : PythonJson(argument.value);
      output += kArgValueClose;
    }
    output += kToolCallClose;
  }
}

}  // namespace

std::string RenderChat(std::span<const tokenization::ChatMessage> messages,
                       std::span<const tokenization::ChatTool> tools,
                       const ChatTemplateOptions& options) {
  (void)options;
  std::string out;
  bool tools_pending = true;
  for (const auto& message : messages) {
    if (tools_pending && message.role != tokenization::ChatRole::kSystem) {
      AppendToolsPrompt(out, tools);
      tools_pending = false;
    }
    switch (message.role) {
      case tokenization::ChatRole::kSystem:
        out += kSystemTag;
        out += FlintText(message.content + message.framing_suffix);
        break;
      case tokenization::ChatRole::kDeveloper:
        out += kDeveloperTag;
        out += FlintText(message.content + message.framing_suffix);
        break;
      case tokenization::ChatRole::kUser:
        out += kUserTag;
        out += FlintText(message.content + message.framing_suffix);
        break;
      case tokenization::ChatRole::kAssistant:
        out += kAssistantTag;
        if (!message.thought.empty()) {
          out += kThinkOpen;
          out += message.thought;
          out += kThinkClose;
        }
        out += message.content;
        out += message.framing_suffix;
        AppendToolCalls(out, message.tool_calls);
        break;
      case tokenization::ChatRole::kTool:
        out += kObservationTag;
        out += "<tool_response>";
        out += FlintText(message.content + message.framing_suffix);
        out += "</tool_response>";
        break;
    }
  }
  if (tools_pending)
    AppendToolsPrompt(out, tools);
  out += kAssistantTag;
  return out;
}

std::string RenderPrompt(std::string_view system, std::string_view user,
                         const ChatTemplateOptions& options) {
  std::vector<tokenization::ChatMessage> messages;
  if (!system.empty())
    messages.emplace_back(tokenization::ChatRole::kSystem, std::string(system));
  messages.emplace_back(tokenization::ChatRole::kUser, std::string(user));
  return RenderChat(messages, {}, options);
}

}  // namespace gufo::models::flint
