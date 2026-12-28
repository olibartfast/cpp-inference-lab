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
