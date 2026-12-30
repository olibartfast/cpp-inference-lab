cmake_minimum_required(VERSION 3.21)
project(foundationflow_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(FOUNDATIONFLOW_IS_TOP_LEVEL ON)
else()
    set(FOUNDATIONFLOW_IS_TOP_LEVEL OFF)
endif()

option(FOUNDATIONFLOW_BUILD_TESTS "Build FoundationFlow C++ tests" ${FOUNDATIONFLOW_IS_TOP_LEVEL})

include(cmake/Dependencies.cmake)

if(FOUNDATIONFLOW_BUILD_TESTS)
    enable_testing()
endif()

add_subdirectory(src)

if(FOUNDATIONFLOW_BUILD_TESTS)
    add_subdirectory(tests)
endif()

if(FOUNDATIONFLOW_WITH_TORCH)
    add_subdirectory(apps)
endif()
