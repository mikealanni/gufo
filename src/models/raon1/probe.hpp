#ifndef GUFO_MODELS_RAON1_PROBE_HPP_
#define GUFO_MODELS_RAON1_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::raon1 {

[[nodiscard]] bool ProbeRaon1Gguf(const core::GgufReader& reader,
                                  std::string* reason);
[[nodiscard]] bool ProbeRaon1Gguf(const core::GgufReader& reader);
[[nodiscard]] bool ProbeRaon1(std::string_view model_root);

}  // namespace gufo::models::raon1

#endif  // GUFO_MODELS_RAON1_PROBE_HPP_
