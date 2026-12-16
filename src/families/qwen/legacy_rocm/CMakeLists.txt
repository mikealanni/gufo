# Fork-era Qwen HIP support kept for the ported Inkling, Ling-3.2 and Raon-1
# extensions: the Flash-Next ROCm launchers, their vendored MMQ tier and the
# XDNA2 NPU GEMM. Upstream replaced these with the qwen4exp engine, so they
# live here, outside every upstream target, and are built only when one of the
# ported models links them.

set(QWEN_LEGACY_MMQ_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mmq")
set(QWEN_LEGACY_MMQ_SOURCES
  ${QWEN_LEGACY_MMQ_DIR}/qfn_ggml_stubs.hip.cpp
  ${QWEN_LEGACY_MMQ_DIR}/qfn_mmq.hip.cpp
  ${QWEN_LEGACY_MMQ_DIR}/mmid.hip.cpp
  ${QWEN_LEGACY_MMQ_DIR}/mmvq.hip.cpp
  ${QWEN_LEGACY_MMQ_DIR}/moe_wave64.hip.cpp
  ${QWEN_LEGACY_MMQ_DIR}/quantize.hip.cpp)

add_library(gufo_qwen_legacy_mmq STATIC EXCLUDE_FROM_ALL ${QWEN_LEGACY_MMQ_SOURCES})
set_source_files_properties(${QWEN_LEGACY_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
set_source_files_properties(${QWEN_LEGACY_MMQ_DIR}/moe_wave64.hip.cpp
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
set_target_properties(gufo_qwen_legacy_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(gufo_qwen_legacy_mmq PRIVATE GGML_HIP_NO_VMM)
target_compile_options(gufo_qwen_legacy_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_legacy_mmq SYSTEM PUBLIC ${QWEN_LEGACY_MMQ_DIR})
target_link_libraries(gufo_qwen_legacy_mmq PUBLIC hip::host roc::hipblas)

set(QWEN_LEGACY_DS4_MMQ_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ds4_mmq")
set(QWEN_LEGACY_DS4_MMQ_SOURCES
  ${QWEN_LEGACY_DS4_MMQ_DIR}/ds4_ggml_stubs.hip.cpp
  ${QWEN_LEGACY_DS4_MMQ_DIR}/ds4_mmq.hip.cpp
  ${QWEN_LEGACY_DS4_MMQ_DIR}/ds4_mmq_d2r.hip.cpp
  ${QWEN_LEGACY_DS4_MMQ_DIR}/mmid.hip.cpp
  ${QWEN_LEGACY_DS4_MMQ_DIR}/mmvq.hip.cpp
  ${QWEN_LEGACY_DS4_MMQ_DIR}/quantize.hip.cpp)

add_library(gufo_qwen_legacy_ds4_mmq STATIC EXCLUDE_FROM_ALL
  ${QWEN_LEGACY_DS4_MMQ_SOURCES})
set_source_files_properties(${QWEN_LEGACY_DS4_MMQ_SOURCES}
  PROPERTIES LANGUAGE HIP)
set_target_properties(gufo_qwen_legacy_ds4_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(gufo_qwen_legacy_ds4_mmq PRIVATE
  GGML_USE_HIP
  GGML_HIP_NO_VMM
  DS4_ROCM_WMMA_MMQ_Y=64)
target_compile_options(gufo_qwen_legacy_ds4_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_legacy_ds4_mmq SYSTEM PUBLIC
  ${QWEN_LEGACY_DS4_MMQ_DIR})
target_link_libraries(gufo_qwen_legacy_ds4_mmq PUBLIC hip::host roc::hipblas)

set(QWEN_LEGACY_NPU_SOURCES)
if(TARGET XRT::xrt_coreutil)
  list(APPEND QWEN_LEGACY_NPU_SOURCES npu_gemm.cpp)
else()
  list(APPEND QWEN_LEGACY_NPU_SOURCES npu_gemm_stub.cpp)
endif()

add_library(gufo_qwen_legacy_rocm STATIC EXCLUDE_FROM_ALL
  kernels.hip.cpp
  w8a8_wave64.hip
  glm_matvec.hip.cpp
  weight_upload.cpp
  ${QWEN_LEGACY_NPU_SOURCES})
set_source_files_properties(kernels.hip.cpp w8a8_wave64.hip glm_matvec.hip.cpp
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(w8a8_wave64.hip
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
set_target_properties(gufo_qwen_legacy_rocm PROPERTIES
  HIP_STANDARD 20
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(gufo_qwen_legacy_rocm PRIVATE ENGINE_ENABLE_HIP=1)
target_compile_options(gufo_qwen_legacy_rocm PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>
  $<$<COMPILE_LANGUAGE:CXX>:${GUFO_CLANG_OPTION}-O2>)
target_include_directories(gufo_qwen_legacy_rocm PUBLIC ${PROJECT_SOURCE_DIR})
target_include_directories(gufo_qwen_legacy_rocm SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR}
  ${ROCWMMA_INCLUDE_DIR})
target_link_libraries(gufo_qwen_legacy_rocm PUBLIC
  gufo_qwen_legacy_mmq
  gufo_qwen_legacy_ds4_mmq
  gufo_qwen_hip_common
  gufo_core
  hip::host
  roc::hipblas)
if(TARGET XRT::xrt_coreutil)
  target_link_libraries(gufo_qwen_legacy_rocm PUBLIC XRT::xrt_coreutil)
endif()
