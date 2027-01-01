// The DSpine2 drafter of Qwen4-35B-A3B (tencent/Qwen4-35B-A3B-DSpine2-b8,
// converted by tools/models/qwen4_35b_a3b/convert_dspine2.py), run by Dflash2
// for a GGUF of this architecture.
//
// A block of seven rows, each proposing the next token, keeps no context of
// its own: it reads the target's state at the last committed position. Its
// taps are the mixed reads of five layers and the output head's input there,
// and two linear-attention layers' mixed reads at the last three positions;
// its layers attend to the target's own K/V caches and query two of its
// recurrent states. A walk over the rows then corrects each row's hidden
// state with the token chosen before it.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"

namespace gufo::models::qwen4exp {

class Dspine2 {
public:
  /// A proposal on gfx1151 (Dflash2PolicyTable::draft).
  static constexpr double kDraftMs = 3.4;
  static constexpr std::array<std::uint32_t, 7> kTapLayers{20, 24, 28, 32,
                                                           36, 34, 38};
  static constexpr std::array<std::uint32_t, 5> kAttentionLayers{23, 27, 31, 35,
                                                                 39};
  static constexpr std::array<std::uint32_t, 2> kRecurrentLayers{34, 38};
  /// A committed row's tap values, and the rows a session keeps.
  [[nodiscard]] static std::size_t TapValues() noexcept;
  [[nodiscard]] static std::size_t HistoryRows() noexcept;

  ~Dspine2();
  [[nodiscard]] static std::unique_ptr<Dspine2> Open(
      std::unique_ptr<core::GgufReader> reader, const Dflash2::Target& target);
  [[nodiscard]] std::size_t WeightBytes() const noexcept;
  void Store(hipStream_t s, _Float16* history, const _Float16* feats,
             std::size_t pos0, int n) const;
  void Propose(hipStream_t s, Dflash2::Request& rq,
               const std::function<void()>& queued);

private:
  struct Impl;
  explicit Dspine2(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen4exp
