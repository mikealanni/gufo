# Inkling model extension: configuration, chat template and CPU reference on
# the host; the ROCm engine, its IU4 expert path and GPTQ tooling in HIP builds.

gufo_extension_target(
  NAME gufo_inkling
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    reference.cpp
    runtime/config.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)
if(TARGET gufo_inkling)
  target_include_directories(gufo_inkling PUBLIC ${PROJECT_SOURCE_DIR})
endif()

if(ENGINE_ENABLE_HIP)
  find_package(rocsolver REQUIRED)
endif()

gufo_extension_target(
  NAME gufo_inkling_hip
  SOURCES
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_inkling
    gufo_qwen_legacy_rocm
    gufo_core
    gufo_cache_hip
    gufo_ext_hip
    hip::host
    roc::rocblas
    roc::rocsolver
)
if(TARGET gufo_inkling_hip)
  target_include_directories(gufo_inkling_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  gufo_extension_hip_sources(gufo_inkling_hip
    SOURCES
      gpu/engine.hip.cpp
      gpu/iu4_experts.hip.cpp
      gpu/gptq.hip.cpp
  )
  target_compile_options(gufo_inkling_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
endif()

gufo_extension_target(
  NAME gufo_inkling_ref_check
  SOURCES
    reference_check.cpp
  LINK_LIBRARIES
    gufo_inkling
)

gufo_extension_target(
  NAME gufo_inkling_gpu_check
  SOURCES
    gpu_check.cpp
  LINK_LIBRARIES
    gufo_inkling_hip
    gufo_qwen_text
    hip::host
)

gufo_extension_target(
  NAME gufo_inkling_npu_expert_probe
  SOURCES
    npu_expert_probe.cpp
  LINK_LIBRARIES
    gufo_inkling_hip
    gufo_qwen_legacy_rocm
    XRT::xrt_coreutil
)

gufo_extension_target(
  NAME gufo_inkling_npu_probe
  SOURCES
    npu_probe.cpp
  LINK_LIBRARIES
    gufo_inkling_hip
    gufo_qwen_legacy_rocm
    XRT::xrt_coreutil
)

gufo_extension_target(
  NAME gufo_inkling_attn_probe
  SOURCES
    inkling_attn_probe.cpp
  LINK_LIBRARIES
    gufo_qwen_legacy_rocm
    gufo_core
    XRT::xrt_coreutil
)
