#ifndef GUFO_QWEN_LEGACY_SNAPSHOT_CACHE_HPP_
#define GUFO_QWEN_LEGACY_SNAPSHOT_CACHE_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/completion.hpp"

namespace gufo::legacy {

/// One component holding a session snapshot: the whole model state as the
/// engine's own versioned payload. The adapter copies it on capture and hands
/// it back on restore; the engine validates it.
template<typename Session>
class SnapshotAdapter final : public cache::Adapter {
public:
  struct Hooks {
    std::function<std::unique_ptr<Session>()> create;
    std::function<void(Session&)> reset;
    std::function<std::vector<std::uint8_t>(Session&)> capture;
    std::function<std::size_t(Session&, std::span<const std::uint8_t>)> restore;
    std::size_t state_bytes{0};
    cache::Identity identity;
  };

  struct Slot final : cache::Slot {
    Slot(std::unique_ptr<Session> session_in,
         std::function<void(Session&)> reset_in)
        : session(std::move(session_in)), reset(std::move(reset_in)) {}

    [[nodiscard]] bool IsValid() const noexcept override {
      return session != nullptr;
    }

    std::unique_ptr<Session> session;
    std::size_t position{0};
    std::size_t pending{0};
    bool restoring{false};
    std::function<void(Session&)> reset;
  };

  explicit SnapshotAdapter(Hooks hooks) : hooks_(std::move(hooks)) {
    if (!hooks_.create || !hooks_.reset || !hooks_.capture || !hooks_.restore ||
        hooks_.state_bytes == 0) {
      throw std::invalid_argument("incomplete snapshot adapter hooks");
    }
    component_.id = cache::ComponentId{1};
    component_.layout_version = 1;
    component_.kind = cache::ComponentKind::kPrivateState;
    component_.state_bytes = hooks_.state_bytes;
  }

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override {
    constexpr std::size_t kBlockBytes = std::size_t{2} << 20;
    constexpr std::size_t kMetadataPerBlock = 1024;
    constexpr std::size_t kMetadataBase = std::size_t{1} << 16;
    const std::size_t metadata =
        (ram_bytes / kBlockBytes) * kMetadataPerBlock + kMetadataBase;
    if (ram_bytes <= metadata) {
      return {};
    }
    const std::size_t blocks = (ram_bytes - metadata) / kBlockBytes;
    if (blocks == 0) {
      return {};
    }
    return {{kBlockBytes, blocks, metadata}};
  }

  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = true};
  }

  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return {&component_, 1};
  }

  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return hooks_.identity;
  }

  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override {
    return std::make_unique<Slot>(hooks_.create(), hooks_.reset);
  }

  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& base) const override {
    const auto& slot = dynamic_cast<const Slot&>(base);
    return {{component_.id, slot.position}};
  }

  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override {
    std::vector<cache::Rows> plan;
    if (first < end)
      plan.push_back(end);
    return plan;
  }

  void BeginRestore(
      cache::Slot& base,
      std::span<const cache::ComponentPosition> positions) override {
    auto& slot = dynamic_cast<Slot&>(base);
    if (positions.size() != 1 || positions.front().id != component_.id) {
      throw std::invalid_argument("snapshot restore needs one component");
    }
    slot.pending = positions.front().valid_rows;
    slot.restoring = true;
  }

  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot& base,
                                                 cache::ComponentId id,
                                                 std::span<std::byte> bytes,
                                                 cache::Stream&) override {
    const auto& slot = dynamic_cast<const Slot&>(base);
    if (id != component_.id || !slot.session) {
      throw std::invalid_argument("snapshot capture needs the state component");
    }
    const auto payload = hooks_.capture(*slot.session);
    if (bytes.size() < kHeaderBytes + payload.size()) {
      throw std::length_error("snapshot exceeds its component capacity");
    }
    std::memcpy(bytes.data(), kMagic.data(), kMagic.size());
    const auto length = static_cast<std::uint64_t>(payload.size());
    std::memcpy(bytes.data() + kMagic.size(), &length, sizeof(length));
    std::memcpy(bytes.data() + kHeaderBytes, payload.data(), payload.size());
    return Ready();
  }

  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId, cache::Rows,
                                              cache::Rows, std::span<std::byte>,
                                              cache::Stream&) override {
    throw std::logic_error("snapshot adapter has no append rows");
  }

  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override {
    throw std::logic_error("snapshot adapter has no append rows");
  }

  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& base,
                                              cache::ComponentId id,
                                              std::span<const std::byte> bytes,
                                              cache::Stream&) override {
    auto& slot = dynamic_cast<Slot&>(base);
    if (id != component_.id || !slot.session) {
      throw std::invalid_argument("snapshot restore needs the state component");
    }
    if (bytes.size() < kHeaderBytes ||
        std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0) {
      throw std::invalid_argument("snapshot payload header is invalid");
    }
    std::uint64_t length = 0;
    std::memcpy(&length, bytes.data() + kMagic.size(), sizeof(length));
    if (length > bytes.size() - kHeaderBytes) {
      throw std::invalid_argument("snapshot payload is truncated");
    }
    const auto position = hooks_.restore(
        *slot.session,
        std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(bytes.data()) + kHeaderBytes,
            length));
    slot.position = position;
    if (slot.restoring && position != slot.pending) {
      throw std::runtime_error("snapshot restored a different frontier");
    }
    return Ready();
  }

  [[nodiscard]] bool Validate(
      cache::Slot& base,
      std::span<const cache::ComponentPosition> positions) override {
    auto& slot = dynamic_cast<Slot&>(base);
    const bool ok = slot.restoring && positions.size() == 1 &&
                    positions.front().id == component_.id &&
                    positions.front().valid_rows == slot.position;
    slot.restoring = false;
    return ok;
  }

  [[nodiscard]] bool Invalidate(cache::Slot& base) noexcept override {
    auto& slot = dynamic_cast<Slot&>(base);
    try {
      if (slot.session) {
        slot.reset(*slot.session);
      }
    } catch (...) {
      return false;
    }
    slot.position = 0;
    slot.pending = 0;
    slot.restoring = false;
    return true;
  }

private:
  class ReadySignal final : public cache::CompletionSignal {
  public:
    [[nodiscard]] bool Ready() const noexcept override { return true; }
    [[nodiscard]] cache::TransferResult Wait() noexcept override {
      return cache::TransferResult::kSucceeded;
    }
  };

  [[nodiscard]] static cache::Completion Ready() {
    return cache::Completion(std::make_unique<ReadySignal>());
  }

  static constexpr std::array<std::uint8_t, 8> kMagic = {'G', 'U', 'F', 'O',
                                                         'S', 'N', 'P', '1'};
  static constexpr std::size_t kHeaderBytes =
      kMagic.size() + sizeof(std::uint64_t);

  Hooks hooks_;
  cache::ComponentDescriptor component_;
};

}  // namespace gufo::legacy

#endif  // GUFO_QWEN_LEGACY_SNAPSHOT_CACHE_HPP_
