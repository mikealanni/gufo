#include <algorithm>
#include <cstddef>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/flint/tool_calls.hpp"

namespace {

void ScanFlintToolCalls(std::string_view text,
                        std::span<const std::string_view> markers,
                        std::vector<gufo::ext::ScannedToolCall>* calls,
                        std::vector<std::pair<std::size_t, std::size_t>>* spans,
                        bool partial) {
  (void)markers;
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    const auto position = text.find(gufo::models::flint::kToolCallOpen, cursor);
    if (position == std::string_view::npos) {
      break;
    }
    const auto scan = gufo::models::flint::ScanToolCall(text.substr(position));
    if (!scan.matched) {
      break;
    }
    if (scan.call) {
      gufo::ext::ScannedToolCall call;
      call.name = scan.call->name;
      call.complete = scan.call->complete;
      call.valid = !call.name.empty();
      for (const auto& argument : scan.call->arguments) {
        call.arguments.push_back({.name = argument.name,
                                  .value = argument.value,
                                  .is_string = true});
      }
      if (partial && !scan.call->complete) {
        call.complete = false;
        calls->push_back(std::move(call));
        break;
      }
      if (call.complete) {
        spans->emplace_back(position, position + scan.end);
      }
      calls->push_back(std::move(call));
      if (!scan.call->complete) {
        break;
      }
      cursor =
          position + std::max<std::size_t>(
                         scan.end, gufo::models::flint::kToolCallOpen.size());
      continue;
    }
    if (partial) {
      break;
    }
    cursor = position + scan.progress;
  }
}

}  // namespace

void flint_register(gufo::ext::Registry&) {
  gufo::ext::ToolDialect dialect;
  dialect.markers = {gufo::models::flint::kToolCallOpen};
  dialect.closers = {gufo::models::flint::kToolCallClose};
  dialect.scan_tool_calls = &ScanFlintToolCalls;
  dialect.id = "flint";
  dialect.syntax = gufo::sampling::JsonConstraint::ToolSyntax{
      .open = "<tool_call>",
      .close = "</tool_call>",
      .name_delimiters = "<",
      .tagged =
          gufo::sampling::JsonConstraint::TaggedArguments{
              .parameter_open = "<arg_key>",
              .raw_value_open = "</arg_key><arg_value>",
              .typed_value_open = "</arg_key><arg_value>",
              .value_close = "</arg_value>",
          },
  };
  gufo::ext::RegisterToolDialect(std::move(dialect));
}
