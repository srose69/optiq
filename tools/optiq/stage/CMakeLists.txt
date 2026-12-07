# the OptiQ engine (CUDA, cuBLAS) and the per-layer driver; built only with GGML_CUDA
if (GGML_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(optiq-engine STATIC optiq-engine.cu)
    set_target_properties(optiq-engine PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}" POSITION_INDEPENDENT_CODE ON)
    target_include_directories(optiq-engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    # every host thread has its own default stream: workers driving one device overlap
    target_compile_options(optiq-engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3> $<$<COMPILE_LANGUAGE:CUDA>:--resource-usage> "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:--default-stream per-thread>")
    target_link_libraries(optiq-engine PUBLIC CUDA::cudart CUDA::cublas)

    set(TARGET optiq-stage)
    add_executable(${TARGET} optiq-stage.cpp ../arch/registry.cpp)
    target_link_libraries(${TARGET} PRIVATE optiq-engine llama-common ggml ggml-base ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(${TARGET} PRIVATE cxx_std_17)

    set(TARGET optiq-layer)
    add_executable(${TARGET} ../layer/optiq-layer.cpp optiq-stage.cpp ../arch/registry.cpp)
    target_compile_definitions(${TARGET} PRIVATE OPTIQ_STAGE_NO_MAIN)
    target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${TARGET} PRIVATE optiq-engine llama-common llama ggml ggml-base ${CMAKE_THREAD_LIBS_INIT})
    target_compile_features(${TARGET} PRIVATE cxx_std_17)
endif()

# host check of the block layouts of optiq-fmt.h against ggml
add_executable(optiq-fmt-test optiq-fmt-test.cpp)
target_include_directories(optiq-fmt-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(optiq-fmt-test PRIVATE ggml ggml-base)
target_compile_features(optiq-fmt-test PRIVATE cxx_std_17)
