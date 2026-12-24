# Loom model packages (https://huggingface.co/loom-fun) as Gufo text models,
# on the package's own Loom kernels through libloom_text_embed, which the
# runner loads when the first package opens (loom_api.hpp).

gufo_extension_target(
  NAME gufo_loom
  SOURCES
    loom_runner.cpp
    loom_chat.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_cache
    gufo_platform
)

if(TARGET gufo_loom)
  target_include_directories(gufo_loom PRIVATE
    ${GUFO_EXTENSION_BUILD_ROOT}
    ${GUFO_EXTENSION_BUILD_ROOT}/embed
  )
  include(${GUFO_EXTENSION_BUILD_ROOT}/runtime.cmake)
  add_dependencies(gufo_loom gufo_loom_runtime)
  target_compile_definitions(gufo_loom PRIVATE
    "GUFO_LOOM_BUILD_LIBRARY=\"${GUFO_LOOM_LIBRARY}\"")

  if(TARGET gufo_npu AND NOT WIN32)
    add_library(gufo_loom_npu_job MODULE ${GUFO_EXTENSION_BUILD_ROOT}/npu/nx_job.cpp)
    target_include_directories(gufo_loom_npu_job PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(gufo_loom_npu_job PRIVATE gufo_npu)
    set_target_properties(gufo_npu gufo_platform PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_options(gufo_loom_npu_job PRIVATE "LINKER:-Bsymbolic" "LINKER:--no-undefined"
      "LINKER:--version-script=${GUFO_EXTENSION_BUILD_ROOT}/npu/nx_job.map")
    set_target_properties(gufo_loom_npu_job PROPERTIES CXX_VISIBILITY_PRESET hidden)
    add_dependencies(gufo_loom gufo_loom_npu_job)
    install(TARGETS gufo_loom_npu_job LIBRARY DESTINATION lib/gufo)
  endif()

  install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
    DESTINATION share/licenses/gufo/extensions/loom)
endif()
