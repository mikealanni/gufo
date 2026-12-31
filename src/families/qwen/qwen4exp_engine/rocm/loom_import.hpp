#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOM_IMPORT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOM_IMPORT_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::rocm {

// Device-side conversion of a Loom prompt-state image
// (rocm/loom_import.hip.cpp): BF16 rows to F32, half rows to F16, and the paged
// KV/indexer layouts to the engine's cache geometry.

void LoomImportConv(const void* src, float* dst, std::uint64_t n,
                    hipStream_t stream);
void LoomImportCopy(const void* src, void* dst, std::uint64_t bytes,
                    hipStream_t stream);
void LoomImportKv(const void* img, void* o, std::uint32_t kv_row,
                  std::uint64_t first, std::uint64_t positions,
                  std::uint64_t fixed, std::uint64_t page_bytes,
                  std::uint64_t plane_bytes, std::uint32_t ord, bool is_key,
                  hipStream_t stream);
void LoomImportIndexer(const void* src, float* dst, std::uint64_t n,
                       hipStream_t stream);
void LoomImportPooled(const void* img, void* o, std::uint32_t width,
                      std::uint64_t first, std::uint64_t blocks,
                      std::uint64_t fixed, std::uint64_t page_bytes,
                      std::uint64_t base, std::uint64_t plane,
                      hipStream_t stream);

void LoomExportRows(const float* src, void* dst, std::uint64_t n,
                    hipStream_t stream);
void LoomExportKv(void* img, const void* rows, std::uint32_t kv_row,
                  std::uint64_t first, std::uint64_t positions,
                  std::uint64_t fixed, std::uint64_t page_bytes,
                  std::uint64_t plane_bytes, std::uint32_t ord, bool is_key,
                  hipStream_t stream);
void LoomExportPooled(void* img, const void* rows, std::uint32_t width,
                      std::uint64_t first, std::uint64_t blocks,
                      std::uint64_t fixed, std::uint64_t page_bytes,
                      std::uint64_t plane, std::uint64_t packed_plane,
                      hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_LOOM_IMPORT_HPP_