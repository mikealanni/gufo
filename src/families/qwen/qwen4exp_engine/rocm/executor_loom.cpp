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
  if (w == "conv state") {
    LoomImportConv(image + linear * kLoomLinearStride + kLoomConvOffset,
                   static_cast<float*>(device), h.conv_elems, stream_);
  } else if (w == "recurrent state") {
    LoomImportCopy(image + linear * kLoomLinearStride, device,
                   std::uint64_t{h.state_elems} * sizeof(float), stream_);
    ++linear;
  } else if (w == "K cache" || w == "V cache") {
    LoomImportKv(image, device, h.kv_row, h.position, LoomFixedBytes(),
                 LoomPageBytes(), kLoomPlaneBytes, ordinal, w == "K cache",
                 stream_);
  } else if (w == "indexer keys") {
    const auto rows = h.position - h.blocks * h.compress_ratio;
    LoomImportIndexer(image + kLoomRawTailBase + ordinal * kLoomRawTailStride,
                      static_cast<float*>(device),
                      std::uint64_t{rows} * h.indexer_head_dim, stream_);
  } else if (w == "pooled block keys") {
    LoomImportPooled(image, device, h.indexer_head_dim, h.blocks,
                     LoomFixedBytes(), LoomPageBytes(),
                     kLoomMainPlanes * kLoomPlaneBytes,
                     ordinal * kLoomIndexPlaneBytes, stream_);
    ++ordinal;
  } else if (draft_layout && (w == "draft K cache" || w == "draft V cache")) {
    LoomImportKv(image, device, h.kv_row, h.mtp_position,
                 LoomFixedBytes() + kLoomDraftPlaneOffset, LoomPageBytes(),
                 kLoomPlaneBytes, 0, w == "draft K cache", stream_);
  } else if (draft_layout && w == "draft indexer keys") {
    const auto rows = h.mtp_position - h.mtp_blocks * h.compress_ratio;
    LoomImportIndexer(image + kLoomRawTailBase + ordinal * kLoomRawTailStride,
                      static_cast<float*>(device),
                      std::uint64_t{rows} * h.indexer_head_dim, stream_);
  } else if (draft_layout && w == "draft pooled keys") {
    LoomImportPooled(image, device, h.indexer_head_dim, h.mtp_blocks,
                     LoomFixedBytes(), LoomPageBytes(), kLoomDraftIndexOffset,
                     0, stream_);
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

bool Executor::PrepareLoomGpuImport(const Session& session,
                                    std::span<const std::uint8_t> image,
                                    std::span<const std::int32_t> tokens,
                                    std::vector<std::uint8_t>* out,
                                    std::size_t prefix,
                                    std::uint64_t* payload_bytes,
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
  if (image.data() != loom_reg_ptr_ || image.size() > loom_reg_len_) {
    ReleaseLoomImage();
    if (!Check(hipHostRegister(const_cast<std::uint8_t*>(image.data()),
                               image.size(),
                               hipHostRegisterMapped | hipHostRegisterPortable |
                                   hipHostRegisterReadOnly),
               "loom image register", error_msg))
      return false;
    loom_reg_ptr_ = image.data();
    loom_reg_len_ = image.size();
  }
  void* dev = nullptr;
  if (!Check(hipHostGetDevicePointer(
                 &dev, const_cast<std::uint8_t*>(image.data()), 0),
             "loom image device pointer", error_msg))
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
  loom_gpu_image_ = static_cast<const std::uint8_t*>(dev);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
