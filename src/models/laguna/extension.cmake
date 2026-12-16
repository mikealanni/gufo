# Laguna model extension: CPU-side configuration, chat template and
# reference, plus the ROCm engine when HIP is enabled.

gufo_extension_target(
  NAME gufo_laguna
  SOURCES
    runtime/config.cpp
    chat_template.cpp
    reference.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_text
)
if(TARGET gufo_laguna)
  target_include_directories(gufo_laguna PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_laguna_hip
  SOURCES
    gpu/device_model.cpp
    gpu/engine.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_laguna
    gufo::qwen4exp_legacy
    gufo::qwen4exp_legacy_runner
    gufo_qwen_hip
    gufo_ext_hip
    hip::host
)
if(TARGET gufo_laguna_hip)
  gufo_extension_hip_sources(gufo_laguna_hip
    SOURCES
      gpu/kernels/kernels.hip.cpp
  )
  target_compile_options(gufo_laguna_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_laguna_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
