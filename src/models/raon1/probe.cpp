#include "src/models/raon1/probe.hpp"

#include <filesystem>

#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/models/raon1/runtime/config.hpp"

namespace gufo::models::raon1 {

bool ProbeRaon1Gguf(const core::GgufReader& reader, std::string* reason) {
  return ParseConfig(reader, reason).has_value();
}

bool ProbeRaon1Gguf(const core::GgufReader& reader) {
  return ProbeRaon1Gguf(reader, nullptr);
}

bool ProbeRaon1(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    if (!std::filesystem::is_regular_file(path)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path, &error);
    return reader && ProbeRaon1Gguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::raon1
