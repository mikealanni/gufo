# D1 judge support library: question packing, prompt building and the
# yes/no Judge over an lfm3 decision model. The forward is injected by the
# caller (NPU backbone in serving, FP32 host oracle in the checks).

gufo_extension_target(
  NAME gufo_d1_prompt
  SOURCES
    prompt.cpp
    packing.cpp
    judge.cpp
  LINK_LIBRARIES
    gufo::lfm3
    gufo_ext_runtime
    gufo_core
)
if(TARGET gufo_d1_prompt)
  target_include_directories(gufo_d1_prompt PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_export(TARGET gufo_d1_prompt NAME d1)

gufo_extension_target(
  NAME gufo_d1_decide_check
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/d1/decide_check.cpp
  LINK_LIBRARIES
    gufo::d1_prompt
    gufo::lfm3_reference
    gufo_ext_runtime
)
gufo_extension_target(
  NAME gufo_d1_judge_check
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/d1/judge_check.cpp
  LINK_LIBRARIES
    gufo::d1_prompt
    gufo::lfm3_reference
    gufo_ext_runtime
)
gufo_extension_target(
  NAME gufo_d1_trace_check
  SOURCES
    ${PROJECT_SOURCE_DIR}/tests/models/d1/trace_check.cpp
  LINK_LIBRARIES
    gufo::d1_prompt
    gufo::lfm3_reference
    gufo_ext_runtime
)