# The fork's qwen4exp kernel tier and draft-sampling helpers, retained for the
# Flint, Laguna and GLM-5.3-Flash model extensions: quantized GEMMs,
# routed-expert kernels, W8A8, the vendored MMQ tier, blasLt, the optional
# XDNA2 NPU path and MTP verification.

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

option(GUFO_ENABLE_NPU "Offload dense prefill work to the XDNA2 NPU" OFF)

set(QWEN4EXP_LEGACY_MMQ_DIR "${GUFO_EXTENSION_BUILD_ROOT}/mmq")
set(QWEN4EXP_LEGACY_MMQ_SOURCES
  ${QWEN4EXP_LEGACY_MMQ_DIR}/qfn_ggml_stubs.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/qfn_mmq.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/mmid.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/mmvq.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/moe_wave64.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/quantize.hip.cpp)

gufo_extension_target(
  NAME gufo_qwen4exp_legacy_mmq
  SOURCES ${QWEN4EXP_LEGACY_MMQ_SOURCES}
  LINK_LIBRARIES
    hip::host
    roc::hipblas
)
if(TARGET gufo_qwen4exp_legacy_mmq)
  set_source_files_properties(${QWEN4EXP_LEGACY_MMQ_SOURCES}
    PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${QWEN4EXP_LEGACY_MMQ_DIR}/moe_wave64.hip.cpp
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  set_target_properties(gufo_qwen4exp_legacy_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_qwen4exp_legacy_mmq PRIVATE
    GGML_HIP_NO_VMM)
  target_compile_options(gufo_qwen4exp_legacy_mmq PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen4exp_legacy_mmq SYSTEM PUBLIC
    ${QWEN4EXP_LEGACY_MMQ_DIR})
endif()

gufo_extension_target(
  NAME gufo_qwen4exp_legacy
  SOURCES
    blaslt.cpp
    qwen35moe_prefill.cpp
  LINK_LIBRARIES
    gufo_qwen4exp_legacy_mmq
    gufo_qwen_kernels
    gufo_qwen_hip_common
    gufo_core
    hip::host
    roc::hipblas
    roc::hipblaslt
)
if(TARGET gufo_qwen4exp_legacy)
  if (GUFO_ENABLE_NPU)
    target_sources(gufo_qwen4exp_legacy PRIVATE ${GUFO_EXTENSION_BUILD_ROOT}/npu_gemm.cpp)
    target_compile_definitions(gufo_qwen4exp_legacy PUBLIC GUFO_NPU=1)
    target_link_libraries(gufo_qwen4exp_legacy PUBLIC XRT::xrt_coreutil)
    target_sources(gufo_qwen4exp_legacy PRIVATE
      ${GUFO_EXTENSION_BUILD_ROOT}/d1_npu.hip.cpp)
    set_source_files_properties(${GUFO_EXTENSION_BUILD_ROOT}/d1_npu.hip.cpp
      PROPERTIES LANGUAGE HIP)
    target_link_libraries(gufo_qwen4exp_legacy PRIVATE gufo::lfm3_hip)
  else()
    target_sources(gufo_qwen4exp_legacy PRIVATE ${GUFO_EXTENSION_BUILD_ROOT}/npu_gemm_stub.cpp)
  endif()
  target_sources(gufo_qwen4exp_legacy PRIVATE
    ${GUFO_EXTENSION_BUILD_ROOT}/kernels.hip.cpp
    ${GUFO_EXTENSION_BUILD_ROOT}/w8a8_wave64.hip)
  set_source_files_properties(
    ${GUFO_EXTENSION_BUILD_ROOT}/kernels.hip.cpp
    ${GUFO_EXTENSION_BUILD_ROOT}/w8a8_wave64.hip
    PROPERTIES LANGUAGE HIP)
  set_source_files_properties(${GUFO_EXTENSION_BUILD_ROOT}/w8a8_wave64.hip
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
  target_compile_definitions(gufo_qwen4exp_legacy PRIVATE QFN_ROCM_BUILD=1)
  target_compile_options(gufo_qwen4exp_legacy PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${GUFO_CLANG_OPTION}-O2>
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen4exp_legacy SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
endif()

gufo_extension_target(
  NAME gufo_qwen4exp_legacy_runner
  SOURCES
    legacy_runner.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_hip
    gufo_cache_hip
    gufo_core
)
if(TARGET gufo_qwen4exp_legacy_runner)
  target_include_directories(gufo_qwen4exp_legacy_runner PUBLIC
    ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_export(TARGET gufo_qwen4exp_legacy NAME qwen4exp_legacy)
gufo_extension_export(TARGET gufo_qwen4exp_legacy_runner
  NAME qwen4exp_legacy_runner)
