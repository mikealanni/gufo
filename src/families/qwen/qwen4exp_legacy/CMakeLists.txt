# The fork's qwen4exp kernel tier, kept for the model extensions ported from
# the fork tree (Flint, Laguna, GLM-5.3-Flash). These are the quantized GEMM,
# routed-expert, W8A8, draft-sampling and NPU helpers those engines call.

add_library(gufo_qwen_qwen4exp_legacy_host INTERFACE)
target_include_directories(gufo_qwen_qwen4exp_legacy_host INTERFACE
  ${PROJECT_SOURCE_DIR})

if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

set(QWEN4EXP_LEGACY_MMQ_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mmq")
set(QWEN4EXP_LEGACY_MMQ_SOURCES
  ${QWEN4EXP_LEGACY_MMQ_DIR}/qfn_ggml_stubs.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/qfn_mmq.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/mmid.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/mmvq.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/moe_wave64.hip.cpp
  ${QWEN4EXP_LEGACY_MMQ_DIR}/quantize.hip.cpp)

add_library(gufo_qwen_qwen4exp_legacy_mmq STATIC ${QWEN4EXP_LEGACY_MMQ_SOURCES})
set_source_files_properties(${QWEN4EXP_LEGACY_MMQ_SOURCES}
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(${QWEN4EXP_LEGACY_MMQ_DIR}/moe_wave64.hip.cpp
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
set_target_properties(gufo_qwen_qwen4exp_legacy_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(gufo_qwen_qwen4exp_legacy_mmq PRIVATE
  GGML_HIP_NO_VMM)
target_compile_options(gufo_qwen_qwen4exp_legacy_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_qwen4exp_legacy_mmq SYSTEM PUBLIC
  ${QWEN4EXP_LEGACY_MMQ_DIR})
target_link_libraries(gufo_qwen_qwen4exp_legacy_mmq PUBLIC
  hip::host roc::hipblas)

add_library(gufo_qwen_qwen4exp_legacy STATIC blaslt.cpp)
if (GUFO_ENABLE_NPU)
  target_sources(gufo_qwen_qwen4exp_legacy PRIVATE npu_gemm.cpp)
else()
  target_sources(gufo_qwen_qwen4exp_legacy PRIVATE npu_gemm_stub.cpp)
endif()
target_sources(gufo_qwen_qwen4exp_legacy PRIVATE
  kernels.hip.cpp
  w8a8_wave64.hip)
set_source_files_properties(kernels.hip.cpp w8a8_wave64.hip
  PROPERTIES LANGUAGE HIP)
set_source_files_properties(w8a8_wave64.hip
  PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
target_compile_definitions(gufo_qwen_qwen4exp_legacy PRIVATE QFN_ROCM_BUILD=1)
target_compile_options(gufo_qwen_qwen4exp_legacy PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${GUFO_CLANG_OPTION}-O2>
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
target_include_directories(gufo_qwen_qwen4exp_legacy SYSTEM PUBLIC
  ${HIPCUB_INCLUDE_DIR}
  ${ROCPRIM_INCLUDE_DIR}
  ${ROCWMMA_INCLUDE_DIR})
target_link_libraries(gufo_qwen_qwen4exp_legacy PUBLIC
  gufo_qwen_qwen4exp_legacy_mmq
  gufo_qwen_qwen4exp_legacy_host
  gufo_qwen_kernels
  gufo_qwen_hip_common
  gufo_core
  hip::host roc::hipblas roc::hipblaslt)

add_library(gufo_qwen_qwen4exp_legacy_runner STATIC legacy_runner.cpp)
target_link_libraries(gufo_qwen_qwen4exp_legacy_runner PUBLIC
  gufo_qwen_qwen4exp_legacy_host
  gufo_ext_runtime
  gufo_ext_hip
  gufo_cache_hip
  gufo_core)

# Optional XDNA2 offload of wide-batch dense projections, as in the fork's
# qwen38 engine (npu_gemm.hpp). The stub above defines the null object when
# this is off; exactly one of the two is compiled.
option(GUFO_ENABLE_NPU "Offload dense prefill work to the XDNA2 NPU" OFF)
if (GUFO_ENABLE_NPU)
  target_sources(gufo_qwen_qwen4exp_legacy PRIVATE npu_gemm.cpp)
  target_compile_definitions(gufo_qwen_qwen4exp_legacy PUBLIC GUFO_NPU=1)
  target_link_libraries(gufo_qwen_qwen4exp_legacy PUBLIC XRT::xrt_coreutil)
endif()
