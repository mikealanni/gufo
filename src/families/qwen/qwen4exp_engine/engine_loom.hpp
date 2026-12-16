#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_LOOM_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_LOOM_HPP_

namespace gufo::models::qwen4exp {

/// Optional Loom prefill sidecar (GUFO_LOOM_SIDECAR=<helper>): a separate
/// process owns Loom's device context and exports prompt state through a
/// persistent shared-memory image.
void WarmLoomSidecar();
void ShareLoomWeights();
void ShareLoomWeightsLate();
void SetLoomDraft(bool draft);
bool LoomShareEnabled();

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ENGINE_LOOM_HPP_