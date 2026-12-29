add_executable(unit_tests
    unit/test_preprocessing.cpp
    unit/test_postprocessing.cpp
    unit/test_depth_frontend.cpp
)
if(FOUNDATIONFLOW_WITH_TORCH)
    target_sources(unit_tests PRIVATE unit/test_engine.cpp unit/test_demo_io.cpp)
    target_include_directories(unit_tests PRIVATE "${PROJECT_SOURCE_DIR}/apps" "${PROJECT_SOURCE_DIR}/src/models")
    target_link_libraries(unit_tests PRIVATE nlohmann_json::nlohmann_json)
endif()
target_compile_options(unit_tests PRIVATE ${PROJECT_WARNING_FLAGS})
target_include_directories(unit_tests PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(unit_tests PRIVATE ff_inference_lib GTest::gtest_main)

add_test(NAME UnitTests COMMAND unit_tests)

add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    DEPENDS unit_tests
    WORKING_DIRECTORY "${CMAKE_BINARY_DIR}")
