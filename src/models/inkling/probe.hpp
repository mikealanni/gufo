#ifndef GUFO_MODELS_INKLING_PROBE_HPP_
#define GUFO_MODELS_INKLING_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::inkling {

[[nodiscard]] bool ProbeInklingGguf(const core::GgufReader& reader,
                                    std::string* reason);
[[nodiscard]] bool ProbeInklingGguf(const core::GgufReader& reader);
[[nodiscard]] bool ProbeInkling(std::string_view model_root);

}  // namespace gufo::models::inkling

#endif  // GUFO_MODELS_INKLING_PROBE_HPP_
