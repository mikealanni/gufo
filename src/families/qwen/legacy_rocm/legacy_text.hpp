#ifndef GUFO_QWEN_LEGACY_TEXT_HPP_
#define GUFO_QWEN_LEGACY_TEXT_HPP_

#include <cstdint>
#include <string_view>
#include <variant>
#include <vector>

#include "src/ext/text.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/model/reasoning.hpp"

namespace gufo::legacy {

inline std::string_view RoleName(ext::ChatRole role) noexcept {
  switch (role) {
    case ext::ChatRole::kSystem:
      return "system";
    case ext::ChatRole::kDeveloper:
      return "developer";
    case ext::ChatRole::kUser:
      return "user";
    case ext::ChatRole::kAssistant:
      return "assistant";
    case ext::ChatRole::kTool:
      return "tool";
  }
  return "user";
}

/// Every end-of-generation id the tokenizer metadata declares: eos, eot, eom
/// and the eog list.
inline std::vector<std::int32_t> StopTokens(const core::GgufReader& reader) {
  std::vector<std::int32_t> stops;
  for (const char* key :
       {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id"}) {
    if (const auto id = reader.GetMetadataUint32(key))
      stops.push_back(static_cast<std::int32_t>(*id));
  }
  if (const auto* meta = reader.FindMetadata("tokenizer.ggml.eog_token_ids")) {
    if (const auto* ids =
            std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      for (const auto id : *ids)
        stops.push_back(static_cast<std::int32_t>(id));
    } else if (const auto* ids =
                   std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      for (const auto id : *ids)
        stops.push_back(static_cast<std::int32_t>(id));
    }
  }
  return stops;
}

}  // namespace gufo::legacy

#endif  // GUFO_QWEN_LEGACY_TEXT_HPP_
