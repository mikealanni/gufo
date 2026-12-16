#ifndef GUFO_MODELS_INKLING_RUNNER_HPP_
#define GUFO_MODELS_INKLING_RUNNER_HPP_

#include <memory>
#include <string>

#include "src/ext/text.hpp"

namespace gufo::models::inkling {

std::shared_ptr<ext::TextModelRunner> CreateInklingTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::inkling

#endif  // GUFO_MODELS_INKLING_RUNNER_HPP_
