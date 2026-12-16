#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_INTERNAL_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_INTERNAL_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/prompt_lookup.hpp>
#include <type_traits>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"

namespace gufo::models::qwen4exp {

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// A snapshot under a request adapter selection: its digest follows the
/// header.
constexpr std::array<char, 8> kLoraSnapshotMagic{'Q', 'F', 'N', 'L',
                                                 'O', 'R', 'A', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  /// Dynamic YaRN factor the saved keys are rotated with (1: native).
  float yarn_factor{1.0F};
  speculative::PromptLookup<>::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

inline std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                              std::uint32_t vocab_size,
                                              std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_INTERNAL_HPP_