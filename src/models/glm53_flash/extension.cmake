#GLM - 5.3 - Flash(`glm5 - next`).The CPU side owns metadata, \
    the tensor manifest
#and the tokenizer - adjacent contracts; \
    GPU kernels live under kernels / rocm and
#the vendored quantized tier under kernels / rocm / mmq.

gufo_extension_target(
    NAME gufo_glm53_flash SOURCES runtime / config.cpp runtime /
    manifest.cpp runtime /
    layout.cpp chat_template.cpp reference.cpp extension.cpp LINK_LIBRARIES
        gufo_ext_runtime gufo_core gufo_qwen_text) if (TARGET gufo_glm53_flash)
    target_include_directories(gufo_glm53_flash PUBLIC ${PROJECT_SOURCE_DIR} ${
        GUFO_EXTENSION_BUILD_ROOT}) endif()

        set(GLM53_MMQ_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm/mmq") set(
            GLM53_MMQ_SOURCES ${GLM53_MMQ_DIR} /
            ds4_ggml_stubs.hip.cpp ${GLM53_MMQ_DIR} /
            ds4_mmq.hip.cpp ${GLM53_MMQ_DIR} /
            ds4_mmq_d2r.hip.cpp ${GLM53_MMQ_DIR} /
            mmid.hip.cpp ${GLM53_MMQ_DIR} / mmvq.hip.cpp ${GLM53_MMQ_DIR} /
            quantize.hip
                .cpp) gufo_extension_target(NAME gufo_glm53_flash_mmq SOURCES ${
            GLM53_MMQ_SOURCES} LINK_LIBRARIES hip::host roc::
                                                hipblas) if (TARGET
                                                                 gufo_glm53_flash_mmq)
            set_source_files_properties(${GLM53_MMQ_SOURCES} PROPERTIES LANGUAGE HIP) set_target_properties(
                gufo_glm53_flash_mmq PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED
                    ON POSITION_INDEPENDENT_CODE
                        ON) target_compile_definitions(gufo_glm53_flash_mmq
                                                           PRIVATE GGML_USE_HIP
                                                               GGML_HIP_NO_VMM
                                                                   DS4_ROCM_WMMA_MMQ_Y =
                                                                       64)
                target_compile_options(
                    gufo_glm53_flash_mmq PRIVATE $<
                        $<COMPILE_LANGUAGE : HIP> : ${GUFO_CLANG_OPTION} - O3;
                        ${GUFO_CLANG_OPTION} - ffast - math;
                        ${GUFO_CLANG_OPTION} - fno - finite - math - only;
                        -Wno - unused - value;
                        -Wno - unused - command - line -
                        argument>) target_include_directories(gufo_glm53_flash_mmq
                                                                  SYSTEM PUBLIC ${
                                                                      GLM53_MMQ_DIR}) endif()

                    set(GLM53_ROCM_SOURCES ${GUFO_EXTENSION_BUILD_ROOT} /
                        kernels / rocm /
                        matvec.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} / kernels /
                        rocm / mhc.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} /
                        kernels /
                        rocm / kda.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} /
                        kernels /
                        rocm / dsa.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} /
                        kernels /
                        rocm / moe.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} /
                        kernels / rocm /
                        npu_decode.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} /
                        kernels / rocm /
                        router.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} / kernels /
                        rocm /
                        embed.hip.cpp ${GUFO_EXTENSION_BUILD_ROOT} / kernels /
                        rocm / mtp.hip.cpp)
                        gufo_extension_target(
                            NAME gufo_glm53_flash_rocm SOURCES ${GLM53_ROCM_SOURCES} LINK_LIBRARIES
                                gufo_glm53_flash gufo_glm53_flash_mmq
                                    gufo_qwen4exp_legacy hip::
                                        host) if (TARGET
                                                      gufo_glm53_flash_rocm) set_source_files_properties(${
                            GLM53_ROCM_SOURCES} PROPERTIES LANGUAGE HIP)
                            set_target_properties(
                                gufo_glm53_flash_rocm PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED
                                    ON POSITION_INDEPENDENT_CODE ON)
                                target_compile_definitions(
                                    gufo_glm53_flash_rocm PRIVATE GGML_USE_HIP
                                        GGML_HIP_NO_VMM
                                            DS4_ROCM_WMMA_MMQ_Y = 64)
                                    target_compile_options(
                                        gufo_glm53_flash_rocm PRIVATE $<
                                            $<COMPILE_LANGUAGE : HIP> : ${GUFO_CLANG_OPTION} -
                                                O3;
                                            ${GUFO_CLANG_OPTION} - ffast - math;
                                            ${GUFO_CLANG_OPTION} - fno -
                                            finite - math -
                                            only;
                                            -Wno - unused -
                                            value;
                                            -Wno -
                                            unused - command - line - argument>)
                                        target_include_directories(
                                            gufo_glm53_flash_rocm PUBLIC
                                                ${PROJECT_SOURCE_DIR}) endif()

                                            gufo_extension_target(
                                                NAME gufo_glm53_flash_engine SOURCES
                                                    kernels /
                                                rocm /
                                                executor
                                                    .cpp engine
                                                    .cpp provider.cpp LINK_LIBRARIES gufo_glm53_flash_rocm
                                                        gufo_glm53_flash gufo_qwen4exp_legacy gufo_qwen4exp_legacy_runner
                                                            gufo_qwen_hip gufo_core
                                                                hip::host roc::
                                                                    hipblas) if (TARGET
                                                                                     gufo_glm53_flash_engine)
                                                target_compile_options(
                                                    gufo_glm53_flash_engine PRIVATE $<
                                                        $<COMPILE_LANGUAGE : CXX> : ${GUFO_CLANG_OPTION} -
                                                        O2>)
                                                    target_include_directories(
                                                        gufo_glm53_flash_engine PUBLIC ${
                                                            PROJECT_SOURCE_DIR} ${
                                                            GUFO_EXTENSION_BUILD_ROOT}) endif()

                                                        gufo_extension_target(
                                                            NAME gufo_glm53_probe SOURCES
                                                                probe_main.cpp LINK_LIBRARIES
                                                                    gufo_glm53_flash) if (TARGET
                                                                                              gufo_glm53_probe)
                                                            set_target_properties(
                                                                gufo_glm53_probe
                                                                    PROPERTIES
                                                                        EXCLUDE_FROM_ALL
                                                                            TRUE)
                                                                endif()
