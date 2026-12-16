# Raon-1 mini model extension: configuration and CPU reference on the host;
# the ROCm decode executor and mHC/RDA kernels in HIP builds.

gufo_extension_target(
  NAME gufo_raon1
  SOURCES
    extension.cpp
    probe.cpp
    reference.cpp
    runtime/config.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)
if(TARGET gufo_raon1)
  target_include_directories(gufo_raon1 PUBLIC ${PROJECT_SOURCE_DIR})
endif()

gufo_extension_target(
  NAME gufo_raon1_hip
  SOURCES
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_raon1
    gufo_qwen_legacy_rocm
    gufo_core
    gufo_cache_hip
    gufo_ext_hip
    hip::host
    roc::hipblas
)
if(TARGET gufo_raon1_hip)
  target_include_directories(gufo_raon1_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
  gufo_extension_hip_sources(gufo_raon1_hip
    SOURCES
      kernels/rocm/raon.hip.cpp
      kernels/rocm/executor.cpp
      engine.cpp
  )
  target_compile_options(gufo_raon1_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;-Wno-unused-command-line-argument>)
endif()

gufo_extension_target(
  NAME gufo_raon1_ref_check
  SOURCES
    reference_check.cpp
  LINK_LIBRARIES
    gufo_raon1
)

gufo_extension_target(
  NAME gufo_raon1_gpu_check
  SOURCES
    gpu_check.cpp
  LINK_LIBRARIES
    gufo_raon1_hip
    hip::host
)
