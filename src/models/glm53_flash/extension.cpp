#include <cstddef>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::string_view Trim(std::string_view text) {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\n' ||
                           text.front() == '\r' || text.front() == '\t')) {
    text.remove_prefix(1);
  }
  while (!text.empty() && (text.back() == ' ' || text.back() == '\n' ||
                           text.back() == '\r' || text.back() == '\t')) {
    text.remove_suffix(1);
  }
  return text;
}

void ScanGlmToolCalls(std::string_view text,
                      std::span<const std::string_view> markers,
                      std::vector<gufo::ext::ScannedToolCall>* calls,
                      std::vector<std::pair<std::size_t, std::size_t>>* spans,
                      bool partial) {
  (void)markers;
  constexpr std::string_view kOpen = "<tool_call>";
  constexpr std::string_view kClose = "</tool_call>";
  constexpr std::string_view kKeyOpen = "<arg_key>";
  constexpr std::string_view kKeyClose = "</arg_key>";
  constexpr std::string_view kValueOpen = "<arg_value>";
  constexpr std::string_view kValueClose = "</arg_value>";
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    const auto begin = text.find(kOpen, cursor);
    if (begin == std::string_view::npos) {
      break;
    }
    const std::size_t name_begin = begin + kOpen.size();
    const auto name_end = text.find('<', name_begin);
    if (name_end == std::string_view::npos) {
      if (partial) {
        gufo::ext::ScannedToolCall call;
        call.name = std::string(Trim(text.substr(name_begin)));
        call.valid = !call.name.empty();
        calls->push_back(std::move(call));
      }
      break;
    }
    const auto close = text.find(kClose, name_end);
    const bool complete = close != std::string_view::npos;
    const std::size_t limit = complete ? close : text.size();
    gufo::ext::ScannedToolCall call;
    call.name =
        std::string(Trim(text.substr(name_begin, name_end - name_begin)));
    bool valid = !call.name.empty();
    std::size_t at = name_end;
    while (at < limit) {
      const auto key_open = text.find(kKeyOpen, at);
      if (key_open == std::string_view::npos || key_open >= limit) {
        break;
      }
      const auto key_close = text.find(kKeyClose, key_open + kKeyOpen.size());
      if (key_close == std::string_view::npos || key_close >= limit) {
        valid = false;
        break;
      }
      const auto value_open = text.find(kValueOpen, key_close);
      if (value_open != key_close + kKeyClose.size()) {
        valid = false;
        break;
      }
      const auto value_begin = value_open + kValueOpen.size();
      const auto value_close = text.find(kValueClose, value_begin);
      if (value_close == std::string_view::npos || value_close >= limit) {
        if (partial) {
          gufo::ext::ScannedToolArgument argument;
          argument.name =
              std::string(text.substr(key_open + kKeyOpen.size(),
                                      key_close - key_open - kKeyOpen.size()));
          argument.value = std::string(text.substr(value_begin));
          call.unfinished = std::move(argument);
        }
        valid = false;
        break;
      }
      call.arguments.push_back(
          {.name =
               std::string(text.substr(key_open + kKeyOpen.size(),
                                       key_close - key_open - kKeyOpen.size())),
           .value =
               std::string(text.substr(value_begin, value_close - value_begin)),
           .is_string = true});
      at = value_close + kValueClose.size();
    }
    if (complete) {
      if (at > close || !Trim(text.substr(at, close - at)).empty()) {
        valid = false;
      }
      call.complete = valid;
      call.valid = valid;
      calls->push_back(std::move(call));
      spans->emplace_back(begin, close + kClose.size());
      cursor = close + kClose.size();
      continue;
    }
    if (partial) {
      call.complete = false;
      call.valid = valid;
      calls->push_back(std::move(call));
    }
    break;
  }
}

}  // namespace

void glm53_flash_register(gufo::ext::Registry&) {
  gufo::ext::ToolDialect dialect;
  dialect.markers = {"<tool_call>"};
  dialect.closers = {"</tool_call>"};
  dialect.scan_tool_calls = &ScanGlmToolCalls;
  dialect.id = "glm53";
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
