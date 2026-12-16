#ifndef GUFO_QWEN_LEGACY_CACHE_HPP_
#define GUFO_QWEN_LEGACY_CACHE_HPP_

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/component_resources.hpp"

namespace gufo::legacy {

class NullStream final : public cache::Stream {
public:
  cache::TransferResult Synchronize() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

class NullSlot final : public cache::Slot {
public:
  bool IsValid() const noexcept override { return true; }
};

/// An adapter for a runner that keeps no prompt checkpoints yet. It owns no
/// components, so the cache never restores model state through it: the
/// runners using it report `prefix_reuse = false` and every prompt is
/// prefilled from its start.
class NoCacheAdapter final : public cache::Adapter {
public:
  explicit NoCacheAdapter(cache::Identity identity)
      : identity_(std::move(identity)) {}

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {};
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return {};
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    return std::make_unique<NullSlot>();
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override {
    return {};
  }
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(const cache::Slot&,
                                                    cache::Rows first,
                                                    cache::Rows end)
      const override {
    std::vector<cache::Rows> plan;
    if (first < end) {
      plan.push_back(first);
      plan.push_back(end);
    }
    return plan;
  }
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override {
    throw std::logic_error("legacy runner has no component cache");
  }
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override {
    throw std::logic_error("legacy runner has no component cache");
  }
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId, cache::Rows,
                                              cache::Rows,
                                              std::span<std::byte>,
                                              cache::Stream&) override {
    throw std::logic_error("legacy runner has no component cache");
  }
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override {
    throw std::logic_error("legacy runner has no component cache");
  }
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override {
    throw std::logic_error("legacy runner has no component cache");
  }
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override {
    return false;
  }
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override { return true; }

private:
  cache::Identity identity_;
};

inline std::unique_ptr<cache::ComponentCacheResources> NoCacheResources(
    cache::Identity identity) {
  auto resources = std::make_unique<cache::ComponentCacheResources>();
  resources->adapter = std::make_unique<NoCacheAdapter>(std::move(identity));
  resources->stream = [] { return std::make_unique<NullStream>(); };
  return resources;
}

}  // namespace gufo::legacy

#endif  // GUFO_QWEN_LEGACY_CACHE_HPP_
