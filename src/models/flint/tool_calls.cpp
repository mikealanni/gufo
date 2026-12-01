#include "src/models/flint/tool_calls.hpp"

#include <cctype>
#include <utility>

namespace gufo::models::flint {
namespace {

std::string_view Trim(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front())) != 0)
    text.remove_prefix(1);
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back())) != 0)
    text.remove_suffix(1);
  return text;
}

}  // namespace

ToolCallScan ScanToolCall(std::string_view text) {
  ToolCallScan result;
  if (!text.starts_with(kToolCallOpen))
    return result;
  result.matched = true;
  result.progress = kToolCallOpen.size();
  result.end = kToolCallOpen.size();

  std::string_view body = text.substr(kToolCallOpen.size());
  const auto name_end = body.find('<');
  if (name_end == std::string_view::npos) {
    result.progress = text.size();
    return result;
  }
  ToolCallSyntax call;
  call.name = std::string(Trim(body.substr(0, name_end)));
  if (call.name.empty()) {
    result.progress = text.size();
    return result;
  }
  body.remove_prefix(name_end);
  result.progress = static_cast<std::size_t>(body.data() - text.data());

  while (body.starts_with(kArgKeyOpen)) {
    const auto key_end = body.find(kArgKeyClose);
    if (key_end == std::string_view::npos) {
      result.progress = text.size();
      return result;
    }
    ToolCallArgument argument;
    argument.name = std::string(
        Trim(body.substr(kArgKeyOpen.size(), key_end - kArgKeyOpen.size())));
    if (argument.name.empty()) {
      result.progress = text.size();
      return result;
    }
    body.remove_prefix(key_end + kArgKeyClose.size());
    if (!body.starts_with(kArgValueOpen)) {
      result.progress = text.size();
      return result;
    }
    const auto value_end = body.find(kArgValueClose);
    if (value_end == std::string_view::npos) {
      result.progress = text.size();
      return result;
    }
    argument.value = std::string(
        body.substr(kArgValueOpen.size(), value_end - kArgValueOpen.size()));
    body.remove_prefix(value_end + kArgValueClose.size());
    argument.progress = static_cast<std::size_t>(body.data() - text.data());
    call.arguments.push_back(std::move(argument));
    result.progress = call.arguments.back().progress;
  }

  if (!body.starts_with(kToolCallClose)) {
    result.progress = text.size();
    return result;
  }
  body.remove_prefix(kToolCallClose.size());
  call.complete = true;
  result.end = static_cast<std::size_t>(body.data() - text.data());
  result.progress = result.end;
  result.call = std::move(call);
  return result;
}

}  // namespace gufo::models::flint
