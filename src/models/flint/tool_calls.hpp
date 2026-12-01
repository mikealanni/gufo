#ifndef GUFO_MODELS_FLINT_TOOL_CALLS_HPP_
#define GUFO_MODELS_FLINT_TOOL_CALLS_HPP_

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::flint {

inline constexpr std::string_view kToolCallOpen = "<tool_call>";
inline constexpr std::string_view kToolCallClose = "</tool_call>";
inline constexpr std::string_view kArgKeyOpen = "<arg_key>";
inline constexpr std::string_view kArgKeyClose = "</arg_key>";
inline constexpr std::string_view kArgValueOpen = "<arg_value>";
inline constexpr std::string_view kArgValueClose = "</arg_value>";

struct ToolCallArgument {
  std::string name;
  std::string value;
  std::size_t progress{0};
};

struct ToolCallSyntax {
  std::string name;
  std::vector<ToolCallArgument> arguments;
  bool complete{false};
};

struct ToolCallScan {
  bool matched{false};
  std::size_t progress{0};
  std::size_t end{0};
  std::optional<ToolCallSyntax> call;
};

[[nodiscard]] ToolCallScan ScanToolCall(std::string_view text);

}  // namespace gufo::models::flint

#endif  // GUFO_MODELS_FLINT_TOOL_CALLS_HPP_
