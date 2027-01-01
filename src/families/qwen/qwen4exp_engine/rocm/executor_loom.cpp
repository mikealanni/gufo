#include <cstring>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/loom_import.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {
constexpr std::uint64_t kLoomFixedBytesPlain = 68607488;
constexpr std::uint64_t kLoomPageBytesPlain = 1363200;
constexpr std::uint64_t kLoomFixedBytesDraft = 68647424;
constexpr std::uint64_t kLoomPageBytesDraft = 1499776;
std::atomic<bool> g_loom_draft_layout{true};
std::uint64_t LoomFixedBytes() {
  return g_loom_draft_layout.load(std::memory_order_relaxed)
             ? kLoomFixedBytesDraft
             : kLoomFixedBytesPlain;
}
std::uint64_t LoomPageBytes() {
  return g_loom_draft_layout.load(std::memory_order_relaxed)
             ? kLoomPageBytesDraft
             : kLoomPageBytesPlain;
}
constexpr std::uint64_t kLoomDraftPlaneOffset = 1363200;
constexpr std::uint64_t kLoomDraftIndexOffset = 1494272;
constexpr std::uint64_t kLoomPageTokens = 64;
constexpr std::uint64_t kLoomPlaneBytes = 131072;
constexpr std::uint64_t kLoomIndexPlaneBytes = 4096;
constexpr std::uint64_t kLoomMainPlanes = 10;
constexpr std::uint64_t kLoomLinearStride = 2146304;
constexpr std::uint64_t kLoomConvOffset = 2097152;
constexpr std::uint64_t kLoomRawTailBase = 64536832;
constexpr std::uint64_t kLoomRawTailStride = 768;
constexpr std::uint64_t kLoomResidualRowBytes = 16384;
constexpr std::uint64_t kLoomPackedPlaneBytes = 1152;
constexpr std::uint64_t kLoomPleTokenBase = 64389120;
constexpr std::uint64_t kLoomPleHistoryBase = 64389376;
constexpr std::size_t kLoomRegisterStep = 512ull << 20;

float LoomBf16(const std::uint8_t* p) {
  std::uint16_t v;
  std::memcpy(&v, p, 2);
  return std::bit_cast<float>(std::uint32_t{v} << 16);
}
std::uint16_t LoomHalfBits(float f) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(f));
}
}  // namespace

void Executor::SetLoomDraftLayout(bool draft) {
  g_loom_draft_layout.store(draft, std::memory_order_relaxed);
}

bool Executor::LoomImageHasRow(std::size_t image_bytes, std::size_t tokens) {
  const std::uint64_t pages = (tokens + kLoomPageTokens - 1) / kLoomPageTokens;
  return image_bytes ==
         LoomFixedBytes() + pages * LoomPageBytes() + kLoomResidualRowBytes;
}

bool Executor::LoomHeadLogits(std::span<const std::uint8_t> row, float* logits,
                              std::string* error_msg) const {
  const Config& c = config();
  if (row.size() != kLoomResidualRowBytes ||
      row.size() != std::size_t{c.HcDim()} * 2) {
    AssignError(error_msg, "loom residual row has an unexpected size");
    return false;
  }
  std::vector<float> res(c.HcDim());
  for (std::size_t i = 0; i < res.size(); ++i)
    res[i] = LoomBf16(row.data() + i * 2);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  PrefillPhase head_phase(false);
  if (!Check(hipMemcpyAsync(s_.res, res.data(), res.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream_),
             "loom residual upload", error_msg) ||
      !Check(hipStreamSynchronize(stream_), "loom residual sync", error_msg))
    return false;
  if (!HcMix(model_->hc_head(), s_.res, false, s_.mixed, nullptr, 1,
             error_msg) ||
      !Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg))
    return false;
  return Check(hipMemcpyAsync(logits, s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "loom logits download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "loom logits sync", error_msg);
}

bool Executor::BuildLoomPayload(const Session& session,
                                std::span<const std::uint8_t> image,
                                std::span<const std::int32_t> tokens,
                                std::vector<std::uint8_t>* out,
                                std::size_t prefix,
                                std::string* error_msg) const {
  const auto position = static_cast<std::uint32_t>(tokens.size());
  if (position == 0) {
    AssignError(error_msg, "loom import needs at least one token");
    return false;
  }
  const std::uint64_t pages =
      (position + kLoomPageTokens - 1) / kLoomPageTokens;
  const std::uint64_t base_bytes = LoomFixedBytes() + pages * LoomPageBytes();
  if (image.size() != base_bytes &&
      image.size() != base_bytes + kLoomResidualRowBytes) {
    AssignError(error_msg, "loom image size does not match its position");
    return false;
  }
  SnapshotHeader h = MakeSnapshotHeader(config(), model_->trunk_heads(),
                                        session.mtp_enabled(), session);
  h.position = position;
  h.blocks = position / h.compress_ratio;
  h.ngram_prev = {tokens[position - 1], tokens[position - 2]};
  if (session.mtp_enabled())
    h.mtp_position = position;
  const auto bytes =
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; });
  h.payload_bytes = bytes;
  out->resize(prefix + bytes);
  std::uint8_t* const base = out->data() + prefix;
  std::memcpy(base, &h, sizeof(h));
  std::uint32_t linear = 0;
  std::uint32_t ordinal = 0;
  const std::uint8_t* img = image.data();
  std::vector<std::function<void()>> jobs;
  const auto visit = [&](void*, std::uint64_t offset, std::uint64_t,
                         const char* what, std::uint64_t, bool, bool) {
    std::uint8_t* dst = base + offset;
    const std::string_view w(what);
    if (w == "conv state") {
      const auto* src = img + linear * kLoomLinearStride + kLoomConvOffset;
      auto* f = reinterpret_cast<float*>(dst);
      jobs.emplace_back([=, &h] {
        for (std::uint32_t i = 0; i < h.conv_elems; ++i)
          f[i] = LoomBf16(src + 2 * i);
      });
    } else if (w == "recurrent state") {
      const auto* src = img + linear * kLoomLinearStride;
      jobs.emplace_back([=, &h] {
        std::memcpy(dst, src, std::uint64_t{h.state_elems} * sizeof(float));
      });
      ++linear;
    } else if (w == "K cache" || w == "V cache") {
      const bool is_key = w == "K cache";
      auto* o = reinterpret_cast<std::uint16_t*>(dst);
      const auto ord = ordinal;
      constexpr std::uint64_t kSlice = 256;
      for (std::uint64_t t0 = 0; t0 < position; t0 += kSlice) {
        jobs.emplace_back([=, &h] {
          const auto t1 = std::min<std::uint64_t>(t0 + kSlice, position);
          for (std::uint64_t t = t0; t < t1; ++t) {
            const auto page = t / kLoomPageTokens;
            const auto in_page = t % kLoomPageTokens;
            const auto pblk = in_page / 4;
            const auto member = in_page % 4;
            const auto* plane = img + LoomFixedBytes() +
                                page * LoomPageBytes() + ord * kLoomPlaneBytes;
            for (std::uint32_t head = 0; head < 2; ++head) {
              const auto* blk = plane + (pblk * 2 + head) * 4096;
              auto* row = o + t * h.kv_row + head * 256;
              if (is_key) {
                for (std::uint32_t grp = 0; grp < 16; ++grp) {
                  const auto* e = blk + (grp * 4 + member) * 32;
                  for (std::uint32_t comp = 0; comp < 16; ++comp)
                    row[grp * 16 + comp] = LoomHalfBits(LoomBf16(e + comp * 2));
                }
              } else {
                for (std::uint32_t ch = 0; ch < 256; ++ch)
                  std::memcpy(&row[ch], blk + 2048 + (ch * 4 + member) * 2, 2);
              }
            }
          }
        });
      }
    } else if (w == "indexer keys") {
      auto* f = reinterpret_cast<float*>(dst);
      const auto* src = img + kLoomRawTailBase + ordinal * kLoomRawTailStride;
      const auto rows = position - h.blocks * h.compress_ratio;
      const auto width = h.indexer_head_dim;
      jobs.emplace_back([=] {
        for (std::uint32_t r = 0; r < rows; ++r)
          for (std::uint32_t c = 0; c < width; ++c)
            f[std::uint64_t{r} * width + c] =
                LoomBf16(src + (std::uint64_t{r} * width + c) * 2);
      });
    } else if (w == "pooled block keys") {
      auto* o = reinterpret_cast<std::uint16_t*>(dst);
      const auto ord = ordinal;
      jobs.emplace_back([=, &h] {
        for (std::uint64_t b = 0; b < h.blocks; ++b) {
          const auto page = b / 16;
          const auto* src = img + LoomFixedBytes() + page * LoomPageBytes() +
                            kLoomMainPlanes * kLoomPlaneBytes +
                            ord * kLoomIndexPlaneBytes + (b % 16) * 256;
          for (std::uint32_t c = 0; c < h.indexer_head_dim; ++c)
            o[b * h.indexer_head_dim + c] = LoomHalfBits(LoomBf16(src + 2 * c));
        }
      });
      ++ordinal;
    }
    return true;
  };
  (void)WalkSnapshot(h, nullptr, visit);
  std::atomic<std::size_t> next{0};
  const auto worker = [&] {
    for (auto i = next++; i < jobs.size(); i = next++)
      jobs[i]();
  };
  const auto threads =
      std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (unsigned i = 1; i < threads; ++i)
    pool.emplace_back(worker);
  worker();
  for (auto& t : pool)
    t.join();
  return true;
}

void Executor::ImportLoomRegion(const std::uint8_t* image,
                                const SnapshotHeader& h, void* device,
                                std::uint64_t bytes, const char* what,
                                std::uint32_t& linear,
                                std::uint32_t& ordinal) const {
  const std::string_view w(what);
  const bool draft_layout = g_loom_draft_layout.load(std::memory_order_relaxed);
  const auto raw_tail = [&](std::uint32_t rows, bool wrap) {
    const std::uint64_t n = bytes / sizeof(float);
    const std::uint64_t skip =
        wrap ? std::uint64_t{rows} * h.indexer_head_dim - n : 0;
    LoomImportIndexer(image + kLoomRawTailBase + ordinal * kLoomRawTailStride +
                          skip * sizeof(std::uint16_t),
                      static_cast<float*>(device), n, stream_);
  };
  if (w == "conv state") {
    LoomImportConv(image + linear * kLoomLinearStride + kLoomConvOffset,
                   static_cast<float*>(device), h.conv_elems, stream_);
  } else if (w == "recurrent state") {
    LoomImportCopy(image + linear * kLoomLinearStride, device,
                   std::uint64_t{h.state_elems} * sizeof(float), stream_);
    ++linear;
  } else if (w == "K cache" || w == "V cache") {
    LoomImportKv(image, device, h.kv_row, loom_keep_[0], h.position,
                 LoomFixedBytes(), LoomPageBytes(), kLoomPlaneBytes, ordinal,
                 w == "K cache", stream_);
  } else if (w == "PLE history") {
    LoomImportConv(image + kLoomPleHistoryBase, static_cast<float*>(device),
                   h.ple_elems, stream_);
  } else if (w == "indexer tail" || w == "indexer wrap") {
    raw_tail(h.position - h.blocks * h.compress_ratio, w == "indexer wrap");
  } else if (w == "pooled block keys") {
    LoomImportPooled(image, device, h.indexer_head_dim, loom_keep_[2], h.blocks,
                     LoomFixedBytes(), LoomPageBytes(),
                     kLoomMainPlanes * kLoomPlaneBytes,
                     ordinal * kLoomIndexPlaneBytes, stream_);
    ++ordinal;
  } else if (draft_layout && (w == "draft K cache" || w == "draft V cache")) {
    LoomImportKv(image, device, h.kv_row, loom_keep_[1], h.mtp_position,
                 LoomFixedBytes() + kLoomDraftPlaneOffset, LoomPageBytes(),
                 kLoomPlaneBytes, 0, w == "draft K cache", stream_);
  } else if (draft_layout &&
             (w == "draft indexer tail" || w == "draft indexer wrap")) {
    raw_tail(h.mtp_position - h.mtp_blocks * h.compress_ratio,
             w == "draft indexer wrap");
  } else if (draft_layout && w == "draft pooled keys") {
    LoomImportPooled(image, device, h.indexer_head_dim, loom_keep_[3],
                     h.mtp_blocks, LoomFixedBytes(), LoomPageBytes(),
                     kLoomDraftIndexOffset, 0, stream_);
  } else if (bytes != 0) {
    (void)hipMemsetAsync(device, 0, bytes, stream_);
  }
}

void Executor::ReleaseLoomImage() const {
  if (loom_reg_ptr_ != nullptr)
    (void)hipHostUnregister(const_cast<std::uint8_t*>(loom_reg_ptr_));
  loom_reg_ptr_ = nullptr;
  loom_reg_len_ = 0;
}

std::uint8_t* Executor::RegisterLoomImage(std::span<const std::uint8_t> image,
                                          std::size_t capacity,
                                          std::string* error_msg) const {
  auto* const host = const_cast<std::uint8_t*>(image.data());
  if (image.data() != loom_reg_ptr_ || image.size() > loom_reg_len_) {
    ReleaseLoomImage();
    // Registering costs more than the import itself, so the image stays
    // registered and grows in whole steps.
    const auto registered =
        std::max(image.size(),
                 std::min(capacity, (image.size() + kLoomRegisterStep - 1) /
                                        kLoomRegisterStep * kLoomRegisterStep));
    if (!Check(hipHostRegister(host, registered,
                               hipHostRegisterMapped | hipHostRegisterPortable),
               "loom image register", error_msg))
      return nullptr;
    loom_reg_ptr_ = image.data();
    loom_reg_len_ = registered;
  }
  void* dev = nullptr;
  if (!Check(hipHostGetDevicePointer(&dev, host, 0),
             "loom image device pointer", error_msg))
    return nullptr;
  return static_cast<std::uint8_t*>(dev);
}

std::size_t Executor::LoomImageBytes(std::size_t tokens) {
  return LoomFixedBytes() +
         (tokens + kLoomPageTokens - 1) / kLoomPageTokens * LoomPageBytes() +
         kLoomResidualRowBytes;
}

void Executor::ReserveLoomImage(std::span<const std::uint8_t> image,
                                std::size_t tokens) const {
  const std::size_t bytes = LoomImageBytes(tokens);
  if (bytes <= image.size())
    (void)RegisterLoomImage(image.first(bytes), image.size(), nullptr);
}

void Executor::AdviseNgramRows(std::span<const std::int32_t> tokens,
                               std::size_t first, std::size_t last) const {
  if (ngram_ == nullptr)
    return;
  NgramHistory history;
  for (std::size_t i = 0; i < history.prev.size() && i < first; ++i)
    history.prev[i] = tokens[first - 1 - i];
  std::vector<std::uint32_t> rows((last - first) * config().ple_heads);
  HashNgramRows(config(), history, tokens.subspan(first, last - first), rows);
  ngram_->AdviseRows(rows);
}

std::size_t Executor::ExportLoomImage(Session& session,
                                      std::span<std::uint8_t> image,
                                      std::span<const std::int32_t> tokens,
                                      std::size_t held,
                                      std::string* error_msg) const {
  if (!MaterializeGdn(session, error_msg))
    return 0;
  SnapshotHeader h = MakeSnapshotHeader(config(), model_->trunk_heads(),
                                        session.mtp_enabled(), session);
  h.blocks = session.blocks_;
  if (session.mtp_enabled()) {
    h.mtp_position = session.mtp_.position;
    h.mtp_blocks = session.mtp_.blocks;
  }
  const std::uint64_t pages =
      (tokens.size() + kLoomPageTokens - 1) / kLoomPageTokens;
  const std::uint64_t bytes = LoomFixedBytes() + pages * LoomPageBytes();
  if (tokens.size() < 2 || h.position != tokens.size() || h.image_count != 0 ||
      bytes > image.size()) {
    AssignError(error_msg, "session does not match the loom image");
    return 0;
  }
  std::uint8_t* const dev =
      RegisterLoomImage(image.first(bytes), image.size(), error_msg);
  if (dev == nullptr)
    return 0;
  const bool draft_layout = g_loom_draft_layout.load(std::memory_order_relaxed);
  const auto fixed = LoomFixedBytes();
  const auto page = LoomPageBytes();
  const std::uint64_t first = held / kLoomPageTokens * kLoomPageTokens;
  const std::uint64_t first_block = first / h.compress_ratio;
  std::uint32_t linear = 0;
  std::uint32_t ordinal = 0;
  const auto raw_tail = [&](void* device, std::uint64_t n, std::uint32_t rows,
                            bool wrap) {
    const std::uint64_t skip =
        wrap ? std::uint64_t{rows} * h.indexer_head_dim - n : 0;
    LoomExportRows(static_cast<const float*>(device),
                   dev + kLoomRawTailBase + ordinal * kLoomRawTailStride +
                       skip * sizeof(std::uint16_t),
                   n, stream_);
  };
  const auto visit = [&](void* device, std::uint64_t, std::uint64_t region,
                         const char* what, std::uint64_t, bool, bool) {
    const std::string_view w(what);
    if (w == "conv state") {
      LoomExportRows(static_cast<const float*>(device),
                     dev + linear * kLoomLinearStride + kLoomConvOffset,
                     h.conv_elems, stream_);
    } else if (w == "recurrent state") {
      LoomImportCopy(device, dev + linear * kLoomLinearStride, region, stream_);
      ++linear;
    } else if (w == "PLE history") {
      LoomExportRows(static_cast<const float*>(device),
                     dev + kLoomPleHistoryBase, h.ple_elems, stream_);
    } else if (w == "K cache" || w == "V cache") {
      LoomExportKv(dev, device, h.kv_row, first, h.position, fixed, page,
                   kLoomPlaneBytes, ordinal, w == "K cache", stream_);
    } else if (w == "indexer tail" || w == "indexer wrap") {
      raw_tail(device, region / sizeof(float),
               h.position - h.blocks * h.compress_ratio, w == "indexer wrap");
    } else if (w == "pooled block keys") {
      LoomExportPooled(
          dev, device, h.indexer_head_dim, first_block, h.blocks, fixed, page,
          kLoomMainPlanes * kLoomPlaneBytes + ordinal * kLoomIndexPlaneBytes,
          kLoomMainPlanes * (kLoomPlaneBytes + kLoomIndexPlaneBytes) +
              ordinal * kLoomPackedPlaneBytes,
          stream_);
      ++ordinal;
    } else if (draft_layout && (w == "draft K cache" || w == "draft V cache")) {
      LoomExportKv(dev, device, h.kv_row, first, h.mtp_position,
                   fixed + kLoomDraftPlaneOffset, page, kLoomPlaneBytes, 0,
                   w == "draft K cache", stream_);
    } else if (draft_layout &&
               (w == "draft indexer tail" || w == "draft indexer wrap")) {
      raw_tail(device, region / sizeof(float),
               h.mtp_position - h.mtp_blocks * h.compress_ratio,
               w == "draft indexer wrap");
    } else if (draft_layout && w == "draft pooled keys") {
      LoomExportPooled(dev, device, h.indexer_head_dim, first_block,
                       h.mtp_blocks, fixed, page, kLoomDraftIndexOffset,
                       kLoomDraftIndexOffset + kLoomIndexPlaneBytes, stream_);
    }
    return true;
  };
  if (WalkSnapshot(h, &session, visit) == 0 ||
      !Check(hipStreamSynchronize(stream_), "loom export sync", error_msg))
    return 0;
  const std::int32_t recent[2] = {tokens[tokens.size() - 2], tokens.back()};
  std::memcpy(image.data() + kLoomPleTokenBase, recent, sizeof(recent));
  return bytes;
}

bool Executor::PrepareLoomGpuImport(
    const Session& session, std::span<const std::uint8_t> image,
    std::size_t image_capacity, std::span<const std::int32_t> tokens,
    std::vector<std::uint8_t>* out, std::size_t prefix,
    std::uint64_t* payload_bytes, std::size_t keep,
    std::string* error_msg) const {
  const auto position = static_cast<std::uint32_t>(tokens.size());
  if (position == 0) {
    AssignError(error_msg, "loom import needs at least one token");
    return false;
  }
  const std::uint64_t pages =
      (position + kLoomPageTokens - 1) / kLoomPageTokens;
  const std::uint64_t base_bytes = LoomFixedBytes() + pages * LoomPageBytes();
  if (image.size() != base_bytes &&
      image.size() != base_bytes + kLoomResidualRowBytes) {
    AssignError(error_msg, "loom image size does not match its position");
    return false;
  }
  std::uint8_t* const dev = RegisterLoomImage(image, image_capacity, error_msg);
  if (dev == nullptr)
    return false;
  SnapshotHeader h = MakeSnapshotHeader(config(), model_->trunk_heads(),
                                        session.mtp_enabled(), session);
  h.position = position;
  h.blocks = position / h.compress_ratio;
  h.ngram_prev = {tokens[position - 1], tokens[position - 2]};
  if (session.mtp_enabled()) {
    h.mtp_position = position;
    h.mtp_blocks = h.blocks;
  }
  const auto bytes =
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; });
  h.payload_bytes = bytes;
  out->assign(prefix + sizeof(h), 0);
  std::memcpy(out->data() + prefix, &h, sizeof(h));
  *payload_bytes = bytes;
  const auto kept = std::min(static_cast<std::uint32_t>(keep),
                             std::min(session.position_, position));
  const auto kept_draft =
      session.mtp_enabled() ? std::min(kept, session.mtp_.position) : 0;
  loom_keep_ = {kept, kept_draft, kept / h.compress_ratio,
                kept_draft / h.compress_ratio};
  loom_gpu_image_ = dev;
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
