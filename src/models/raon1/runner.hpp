#ifndef GUFO_MODELS_RAON1_RUNNER_HPP_
#define GUFO_MODELS_RAON1_RUNNER_HPP_

#include <memory>
#include <string>

#include "src/ext/text.hpp"

namespace gufo::models::raon1 {

std::shared_ptr<ext::TextModelRunner> CreateRaon1TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::raon1

#endif  // GUFO_MODELS_RAON1_RUNNER_HPP_
