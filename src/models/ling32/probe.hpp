#ifndef GUFO_MODELS_LING32_PROBE_HPP_
#define GUFO_MODELS_LING32_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::ling32 {

[[nodiscard]] bool ProbeLing32Gguf(const core::GgufReader& reader,
                                   std::string* reason);
[[nodiscard]] bool ProbeLing32Gguf(const core::GgufReader& reader);
[[nodiscard]] bool ProbeLing32(std::string_view model_root);

}  // namespace gufo::models::ling32

#endif  // GUFO_MODELS_LING32_PROBE_HPP_
