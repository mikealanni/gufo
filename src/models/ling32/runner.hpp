#ifndef GUFO_MODELS_LING32_RUNNER_HPP_
#define GUFO_MODELS_LING32_RUNNER_HPP_

#include <memory>
#include <string>

#include "src/ext/text.hpp"

namespace gufo::models::ling32 {

std::shared_ptr<ext::TextModelRunner> CreateLing32TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::ling32

#endif  // GUFO_MODELS_LING32_RUNNER_HPP_
