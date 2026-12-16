# LFM3 support library: GGUF config, weight table, tokenizer and chat
# template over the shared Qwen text front-end. The NPU decode engine
# (npu/engine.cpp) builds with the XRT-based gufo-npu/gufo-gen binaries and
# stays out of this manifest; the FP32 host reference and decision forward
# serve the d1 judge and the lfm3 checks.

gufo_extension_target(
  NAME gufo_lfm3
  SOURCES
    config.cpp
    weights.cpp
    tokenizer.cpp
    chat_template.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_text
    gufo_qwen_control_tokens
)
if(TARGET gufo_lfm3)
  target_include_directories(gufo_lfm3 PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME gufo_lfm3_hip
  SOURCES
    hip/ops.hip
  LINK_LIBRARIES
    gufo_lfm3
    gufo_ext_hip
    gufo_qwen_kernels
    hip::host
)
if(TARGET gufo_lfm3_hip)
  target_compile_options(gufo_lfm3_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3>)
  target_include_directories(gufo_lfm3_hip PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME gufo_lfm3_reference
  SOURCES
    reference.cpp
    decision_forward.cpp
  LINK_LIBRARIES
    gufo_lfm3
)
if(TARGET gufo_lfm3_reference)
  target_compile_options(gufo_lfm3_reference PRIVATE -O2)
endif()

gufo_extension_export(TARGET gufo_lfm3 NAME lfm3)
gufo_extension_export(TARGET gufo_lfm3_hip NAME lfm3_hip)
gufo_extension_export(TARGET gufo_lfm3_reference NAME lfm3_reference)

gufo_extension_target(
  NAME gufo_lfm3_decision_forward_check
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/lfm3/decision_forward_check.cpp
  LINK_LIBRARIES
    gufo_lfm3_reference
    gufo_ext_runtime
)
gufo_extension_target(
  NAME gufo_lfm3_generate_check
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/lfm3/generate_check.cpp
  LINK_LIBRARIES
    gufo_lfm3_reference
    gufo_ext_runtime
)
gufo_extension_target(
  NAME gufo_lfm3_rowcheck
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/lfm3/rowcheck.cpp
  LINK_LIBRARIES
    gufo_lfm3_reference
    gufo_ext_runtime
)