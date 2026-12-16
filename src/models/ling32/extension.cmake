# Ling-3.2-Air (bailingmoe3) model extension: configuration, chat template and
# CPU reference on the host; the ROCm trunk engine and its legacy Qwen kernels
# in HIP builds.

gufo_extension_target(
  NAME gufo_ling32
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    reference.cpp
    runtime/config.cpp
    runtime/manifest.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)
if(TARGET gufo_ling32)
  target_include_directories(gufo_ling32 PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME gufo_ling32_hip
  SOURCES
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_ling32
    gufo_qwen_legacy_rocm
    gufo_core
    gufo_cache_hip
    gufo_ext_hip
    hip::host
    roc::hipblas
)
if(TARGET gufo_ling32_hip)
  target_include_directories(gufo_ling32_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  gufo_extension_hip_sources(gufo_ling32_hip
    SOURCES
      gpu/engine.hip.cpp
      gpu/kernels.hip.cpp
  )
  target_compile_options(gufo_ling32_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O2;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-command-line-argument>)
endif()

gufo_extension_target(
  NAME gufo_ling32_probe
  SOURCES
    probe_main.cpp
  LINK_LIBRARIES
    gufo_ling32
)

gufo_extension_target(
  NAME gufo_ling32_gpu_check
  SOURCES
    gpu_check.cpp
  LINK_LIBRARIES
    gufo_ling32_hip
    gufo_qwen_text
    hip::host
)
