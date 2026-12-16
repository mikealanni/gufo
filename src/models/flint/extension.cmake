# Flint model extension: CPU-side configuration, chat template, tool syntax
# and reference, plus the ROCm engine when HIP is enabled.

gufo_extension_target(
  NAME gufo_flint
  SOURCES
    runtime/config.cpp
    chat_template.cpp
    tool_calls.cpp
    reference.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_text
)
if(TARGET gufo_flint)
  target_include_directories(gufo_flint PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_flint_hip
  SOURCES
    gpu/device_model.cpp
    gpu/engine.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_flint
    gufo_qwen_qwen4exp_legacy
    gufo_qwen_qwen4exp_legacy_runner
    gufo_qwen_hip
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_flint_hip)
  gufo_extension_hip_sources(gufo_flint_hip
    SOURCES
      gpu/kernels/kernels.hip.cpp
  )
  target_compile_options(gufo_flint_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_flint_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
