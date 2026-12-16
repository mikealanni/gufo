#include "src/models/ling32/probe.hpp"

#include <filesystem>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/ling32/runtime/config.hpp"

namespace gufo::models::ling32 {

bool ProbeLing32Gguf(const core::GgufReader& reader, std::string* reason) {
  return ParseConfig(reader, reason).has_value();
}

bool ProbeLing32Gguf(const core::GgufReader& reader) {
  return ProbeLing32Gguf(reader, nullptr);
}

bool ProbeLing32(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (!std::filesystem::is_regular_file(path)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error);
    return reader && ProbeLing32Gguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::ling32
