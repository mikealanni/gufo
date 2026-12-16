#include "src/models/inkling/probe.hpp"

#include <filesystem>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/inkling/runtime/config.hpp"

namespace gufo::models::inkling {

bool ProbeInklingGguf(const core::GgufReader& reader, std::string* reason) {
  // The looped layout is Inkling 2's upstream extension; this engine claims
  // only the plain architecture so the two never probe the same artifact.
  const auto architecture = reader.GetMetadataString("general.architecture");
  if (architecture != std::optional<std::string_view>{"inkling2"}) {
    if (reason != nullptr) {
      *reason = "artifact is not inkling2";
    }
    return false;
  }
  return ParseConfig(reader, reason).has_value();
}

bool ProbeInklingGguf(const core::GgufReader& reader) {
  return ProbeInklingGguf(reader, nullptr);
}

bool ProbeInkling(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (!std::filesystem::is_regular_file(path)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(
        path, &error, {.allow_unsized_tensors = true});
    return reader && ProbeInklingGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::inkling
