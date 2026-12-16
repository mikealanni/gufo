#ifndef GUFO_MODELS_JEV_JEV_JUDGE_HPP_
#define GUFO_MODELS_JEV_JEV_JUDGE_HPP_

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/d1/judge.hpp"

namespace gufo::models::jev {

/// Probability mass jev assigns to the two answers at the reply position.
struct JevVerdict {
  float yes{0.0F};
  float no{0.0F};
};

/// The resident yes/no judge for serving. One judge per machine:
/// `GUFO_JEV_PORT` asks the machine's guard over HTTP instead of loading a
/// second model; otherwise `GUFO_JEV_MODEL` (a d1 decision GGUF, lfm3
/// architecture) loads locally and the host decision oracle runs the pass. Null
/// when no judge could be loaded.
/// Builds the NPU backbone forward for a d1 decision model; empty on failure.
using JevForwardFactory = std::function<d1::Judge::ForwardFn(
    const core::GgufReader&, std::string*)>;
/// Registers the NPU forward the local judge runs on; without one the host
/// decision oracle runs.
void SetJevForwardFactory(JevForwardFactory factory);

class JevJudge {
public:
  ~JevJudge();
  JevJudge(const JevJudge&) = delete;
  JevJudge& operator=(const JevJudge&) = delete;

  /// Loads the judge the environment names. Fails for an unsupported
  /// architecture or an unreadable model; `note` then describes the source a
  /// successful load used (`guard=<port>` or `model=<path> oracle=host`).
  [[nodiscard]] static std::unique_ptr<JevJudge> Create(
      std::string* error, std::string* note = nullptr);

  /// Scores the question with `context` as preceding assistant reasoning.
  [[nodiscard]] JevVerdict Answer(std::string_view question,
                                  std::string_view context) const;

  /// One verdict per input, same order; empty on failure of the whole batch.
  [[nodiscard]] std::vector<JevVerdict> AnswerBatch(
      std::span<const std::pair<std::string_view, std::string_view>> items)
      const;

private:
  struct Impl;
  explicit JevJudge(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::jev

#endif  // GUFO_MODELS_JEV_JEV_JUDGE_HPP_