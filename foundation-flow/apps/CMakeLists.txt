if(NOT FOUNDATIONFLOW_WITH_TORCH)
    return()
endif()

add_executable(ff_demo ff_demo.cpp)
target_compile_options(ff_demo PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(ff_demo PRIVATE ff_inference_lib)
set_target_properties(ff_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_executable(ff_batch ff_batch.cpp)
target_compile_options(ff_batch PRIVATE ${PROJECT_WARNING_FLAGS})
target_link_libraries(ff_batch PRIVATE ff_inference_lib)
set_target_properties(ff_batch PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

if(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    add_executable(ff_hybrid_demo ff_hybrid_demo.cpp)
    target_compile_options(ff_hybrid_demo PRIVATE ${PROJECT_WARNING_FLAGS} ${TORCH_CXX_FLAGS})
    target_include_directories(ff_hybrid_demo PRIVATE
        "${PROJECT_SOURCE_DIR}/apps"
        "${PROJECT_SOURCE_DIR}/src/models"
    )
    target_include_directories(ff_hybrid_demo SYSTEM PRIVATE
        ${TORCH_INCLUDE_DIRS}
        ${ONNXRUNTIME_INCLUDE_DIR}
    )
    target_link_libraries(ff_hybrid_demo PRIVATE ff_inference_lib)
    set_target_properties(ff_hybrid_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    if(ONNXRUNTIME_LIBRARY_DIR)
        set_target_properties(ff_hybrid_demo PROPERTIES BUILD_RPATH "${ONNXRUNTIME_LIBRARY_DIR}")
    endif()
endif()
