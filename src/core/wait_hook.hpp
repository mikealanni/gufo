#ifndef GUFO_CORE_WAIT_HOOK_HPP_
#define GUFO_CORE_WAIT_HOOK_HPP_

#include <functional>

namespace gufo::core {

/// Set by a scheduler thread around a prefill step. A model that must block on
/// an external prefill calls it while it waits; it runs one round of other
/// work and returns whether it did any.
inline std::function<bool()>& WaitHook() {
  thread_local std::function<bool()> hook;
  return hook;
}

}  // namespace gufo::core

#endif  // GUFO_CORE_WAIT_HOOK_HPP_
