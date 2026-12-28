cmake_minimum_required(VERSION 3.21)
project(depthanythingv2_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(DEPTHANYTHINGV2_IS_TOP_LEVEL ON)
else()
    set(DEPTHANYTHINGV2_IS_TOP_LEVEL OFF)
endif()

option(DEPTHANYTHINGV2_BUILD_APPS "Build Depth Anything V2 CLI applications" ${DEPTHANYTHINGV2_IS_TOP_LEVEL})
option(DEPTHANYTHINGV2_BUILD_TESTS "Build Depth Anything V2 tests" ${DEPTHANYTHINGV2_IS_TOP_LEVEL})
option(DEPTHANYTHINGV2_WERROR "Treat Depth Anything V2 warnings as errors" OFF)
option(DEPTHANYTHINGV2_WITH_ONNX_RUNTIME "Build Depth Anything V2 ONNX Runtime inference" ON)
set(DEPTHANYTHINGV2_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime installation root (include/ and lib/)")

set(PROJECT_WARNING_FLAGS
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wnull-dereference -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
)
if(DEPTHANYTHINGV2_WERROR)
    list(APPEND PROJECT_WARNING_FLAGS -Werror)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
message(STATUS "OpenCV: ${OpenCV_VERSION} (${OpenCV_INCLUDE_DIRS})")

if(DEPTHANYTHINGV2_WITH_ONNX_RUNTIME)
    if(NOT DEPTHANYTHINGV2_ONNXRUNTIME_ROOT AND DEFINED ENV{DEPTHANYTHINGV2_ONNXRUNTIME_ROOT})
        set(DEPTHANYTHINGV2_ONNXRUNTIME_ROOT "$ENV{DEPTHANYTHINGV2_ONNXRUNTIME_ROOT}")
    endif()
    if(NOT DEPTHANYTHINGV2_ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
        set(DEPTHANYTHINGV2_ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
    endif()
    find_path(DEPTHANYTHINGV2_ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS
            "${DEPTHANYTHINGV2_ONNXRUNTIME_ROOT}/include"
            "/usr/include"
            "/usr/local/include"
    )
    find_file(DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY
        NAMES libonnxruntime.so libonnxruntime.so.1.28.0 libonnxruntime.so.1.23.2 libonnxruntime.so.1.21.0
              libonnxruntime.so.1.19.2 onnxruntime.lib
        HINTS
            "${DEPTHANYTHINGV2_ONNXRUNTIME_ROOT}/lib"
            "/usr/lib"
            "/usr/local/lib"
    )
    if(NOT DEPTHANYTHINGV2_ONNXRUNTIME_INCLUDE_DIR OR NOT DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR
            "DEPTHANYTHINGV2_WITH_ONNX_RUNTIME=ON requires ONNX Runtime headers and library. "
            "Set -DDEPTHANYTHINGV2_ONNXRUNTIME_ROOT=/path/to/onnxruntime or ONNXRUNTIME_ROOT.")
    endif()
    get_filename_component(DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY_DIR
                           "${DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY}" DIRECTORY)
    message(STATUS "ONNX Runtime: ${DEPTHANYTHINGV2_ONNXRUNTIME_LIBRARY} "
                   "(headers: ${DEPTHANYTHINGV2_ONNXRUNTIME_INCLUDE_DIR})")
endif()

if(DEPTHANYTHINGV2_BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG release-1.12.1
            GIT_SHALLOW TRUE
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
endif()

add_subdirectory(src)
if(DEPTHANYTHINGV2_BUILD_APPS)
    add_subdirectory(apps)
endif()
if(DEPTHANYTHINGV2_BUILD_TESTS)
    add_subdirectory(tests)
endif()
