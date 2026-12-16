# jev support library: the rule-based reasoning pre-gate, finish detector and
# goal tracker used by serving, plus the resident yes/no judge. The judge
# answers through the machine's guard (GUFO_JEV_PORT) or a locally loaded
# lfm3 decision model (GUFO_JEV_MODEL) over the FP32 host decision oracle.

gufo_extension_target(
  NAME gufo_jev
  SOURCES
    jev_gate.cpp
    jev_finish.cpp
    jev_goal.cpp
    jev_judge.cpp
  LINK_LIBRARIES
    gufo::lfm3
    gufo::d1
    gufo_lfm3_reference
    gufo_ext_runtime
)
if(TARGET gufo_jev)
  target_include_directories(gufo_jev PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_export(TARGET gufo_jev NAME jev)
