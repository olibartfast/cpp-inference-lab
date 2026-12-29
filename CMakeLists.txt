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
option(DEPTHANYTHINGV2_USE_TENSORRT "Build Depth Anything V2 native TensorRT inference" OFF)
set(DEPTHANYTHINGV2_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime installation root (include/ and lib/)")
set(DEPTHANYTHINGV2_TENSORRT_ROOTDIR "" CACHE PATH "TensorRT installation root (include/ and lib/)")

if(DEPTHANYTHINGV2_WITH_ONNX_RUNTIME AND DEPTHANYTHINGV2_USE_TENSORRT)
    message(FATAL_ERROR
        "Enable only one Depth Anything V2 backend: DEPTHANYTHINGV2_WITH_ONNX_RUNTIME=ON or "
        "DEPTHANYTHINGV2_USE_TENSORRT=ON.")
endif()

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

# --- Native TensorRT backend (optional; TensorRT 11, strongly typed) ---
# Pinned to the same version as the DA3 and rf-detr C++ repositories:
# TensorRT 11.2.1.2 built against CUDA 13.3. The 11.x Linux tarball is
# zstd-compressed and named
#   TensorRT-Enterprise-<version>-Linux-x86_64-cuda-<cuda>-Release-external.tar.zst
# and unpacks to TensorRT-<version>/. `cmake -E tar` detects the compression on
# extraction. A pre-staged prefix via DEPTHANYTHINGV2_TENSORRT_ROOTDIR or the
# TENSORRT_ROOTDIR environment variable wins over the in-build download.
if(DEPTHANYTHINGV2_USE_TENSORRT)
    message(STATUS "Configuring Depth Anything V2 TensorRT backend...")

    set(DEPTHANYTHINGV2_TRT_VERSION "11.2.1.2" CACHE STRING "TensorRT version (four-component)")
    set(DEPTHANYTHINGV2_TRT_CUDA_VERSION "13.3" CACHE STRING "CUDA series TensorRT is built against")
    string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" DEPTHANYTHINGV2_TRT_SHORT_VERSION
                 "${DEPTHANYTHINGV2_TRT_VERSION}")
    if(DEPTHANYTHINGV2_TRT_VERSION VERSION_LESS 11)
        message(FATAL_ERROR
            "DEPTHANYTHINGV2_TRT_VERSION=${DEPTHANYTHINGV2_TRT_VERSION}: only TensorRT 11 is supported")
    endif()

    set(DEPTHANYTHINGV2_TRT_ARCHIVE_NAME
        "TensorRT-Enterprise-${DEPTHANYTHINGV2_TRT_VERSION}-Linux-x86_64-cuda-${DEPTHANYTHINGV2_TRT_CUDA_VERSION}-Release-external.tar.zst")
    set(DEPTHANYTHINGV2_TRT_URL
        "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/${DEPTHANYTHINGV2_TRT_SHORT_VERSION}/tars/${DEPTHANYTHINGV2_TRT_ARCHIVE_NAME}")

    if(NOT DEPTHANYTHINGV2_TENSORRT_ROOTDIR AND DEFINED ENV{DEPTHANYTHINGV2_TENSORRT_ROOTDIR})
        set(DEPTHANYTHINGV2_TENSORRT_ROOTDIR "$ENV{DEPTHANYTHINGV2_TENSORRT_ROOTDIR}")
    endif()
    if(NOT DEPTHANYTHINGV2_TENSORRT_ROOTDIR AND DEFINED ENV{TENSORRT_ROOTDIR})
        set(DEPTHANYTHINGV2_TENSORRT_ROOTDIR "$ENV{TENSORRT_ROOTDIR}")
    endif()

    set(DEPTHANYTHINGV2_TRT_DEPS_DIR "${CMAKE_BINARY_DIR}/_deps")
    set(DEPTHANYTHINGV2_TRT_DOWNLOAD_PATH
        "${DEPTHANYTHINGV2_TRT_DEPS_DIR}/${DEPTHANYTHINGV2_TRT_ARCHIVE_NAME}")
    set(DEPTHANYTHINGV2_TRT_INSTALL_DIR
        "${DEPTHANYTHINGV2_TRT_DEPS_DIR}/TensorRT-${DEPTHANYTHINGV2_TRT_VERSION}")

    if(DEPTHANYTHINGV2_TENSORRT_ROOTDIR AND NOT EXISTS "${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}/include/NvInfer.h")
        message(FATAL_ERROR
            "DEPTHANYTHINGV2_TENSORRT_ROOTDIR=${DEPTHANYTHINGV2_TENSORRT_ROOTDIR} does not contain "
            "include/NvInfer.h; unset it to download TensorRT or point at a valid pre-staged prefix.")
    endif()
    if(DEPTHANYTHINGV2_TENSORRT_ROOTDIR AND EXISTS "${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}/include/NvInfer.h")
        message(STATUS "Using pre-staged TensorRT at: ${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}")
        set(DEPTHANYTHINGV2_TRT_INSTALL_DIR "${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}")
    elseif(NOT EXISTS "${DEPTHANYTHINGV2_TRT_INSTALL_DIR}/include/NvInfer.h")
        message(STATUS "TensorRT not found; downloading and extracting...")
        file(MAKE_DIRECTORY "${DEPTHANYTHINGV2_TRT_DEPS_DIR}")
        if(NOT EXISTS "${DEPTHANYTHINGV2_TRT_DOWNLOAD_PATH}")
            message(STATUS "Downloading TensorRT from ${DEPTHANYTHINGV2_TRT_URL}...")
            file(DOWNLOAD ${DEPTHANYTHINGV2_TRT_URL} ${DEPTHANYTHINGV2_TRT_DOWNLOAD_PATH}
                 SHOW_PROGRESS TIMEOUT 600 STATUS download_status)
            list(GET download_status 0 download_code)
            list(GET download_status 1 download_message)
            if(NOT download_code EQUAL 0)
                message(FATAL_ERROR "TensorRT download failed: ${download_message}")
            endif()
        else()
            message(STATUS "Using existing TensorRT archive: ${DEPTHANYTHINGV2_TRT_DOWNLOAD_PATH}")
        endif()
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E tar xf "${DEPTHANYTHINGV2_TRT_DOWNLOAD_PATH}"
            WORKING_DIRECTORY "${DEPTHANYTHINGV2_TRT_DEPS_DIR}"
            RESULT_VARIABLE extract_result
        )
        if(NOT extract_result EQUAL 0)
            message(FATAL_ERROR "TensorRT extraction failed with result: ${extract_result}")
        endif()
        if(NOT EXISTS "${DEPTHANYTHINGV2_TRT_INSTALL_DIR}/include/NvInfer.h")
            message(FATAL_ERROR
                "TensorRT extraction failed: expected ${DEPTHANYTHINGV2_TRT_INSTALL_DIR}")
        endif()
        set(DEPTHANYTHINGV2_TENSORRT_ROOTDIR "${DEPTHANYTHINGV2_TRT_INSTALL_DIR}" CACHE PATH
            "TensorRT installation root (include/ and lib/)" FORCE)
    else()
        set(DEPTHANYTHINGV2_TENSORRT_ROOTDIR "${DEPTHANYTHINGV2_TRT_INSTALL_DIR}" CACHE PATH
            "TensorRT installation root (include/ and lib/)" FORCE)
    endif()

    set(DEPTHANYTHINGV2_TENSORRT_INCLUDE_DIR "${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}/include")
    set(DEPTHANYTHINGV2_TENSORRT_LIBRARY "${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}/lib/libnvinfer.so")
    set(DEPTHANYTHINGV2_TENSORRT_ONNX_PARSER
        "${DEPTHANYTHINGV2_TENSORRT_ROOTDIR}/lib/libnvonnxparser.so")

    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(DEPTHANYTHINGV2_CUDA_RUNTIME_LIBRARY CUDA::cudart)
    else()
        find_package(CUDA QUIET)
        if(NOT CUDA_FOUND)
            find_library(DEPTHANYTHINGV2_CUDA_RUNTIME_LIBRARY cudart
                HINTS
                    /usr/local/cuda-${DEPTHANYTHINGV2_TRT_CUDA_VERSION}/lib64
                    /usr/local/cuda/lib64
                    /usr/lib/x86_64-linux-gnu
                PATH_SUFFIXES lib lib64
            )
        else()
            set(DEPTHANYTHINGV2_CUDA_RUNTIME_LIBRARY ${CUDA_LIBRARIES})
        endif()
    endif()

    if(NOT EXISTS "${DEPTHANYTHINGV2_TENSORRT_INCLUDE_DIR}/NvInfer.h")
        message(FATAL_ERROR
            "TensorRT include directory not found at: ${DEPTHANYTHINGV2_TENSORRT_INCLUDE_DIR}")
    endif()
    if(NOT EXISTS "${DEPTHANYTHINGV2_TENSORRT_LIBRARY}")
        message(FATAL_ERROR "TensorRT library not found: ${DEPTHANYTHINGV2_TENSORRT_LIBRARY}")
    endif()
    if(NOT EXISTS "${DEPTHANYTHINGV2_TENSORRT_ONNX_PARSER}")
        message(FATAL_ERROR
            "TensorRT ONNX parser library not found: ${DEPTHANYTHINGV2_TENSORRT_ONNX_PARSER}")
    endif()
    if(NOT DEPTHANYTHINGV2_CUDA_RUNTIME_LIBRARY)
        message(FATAL_ERROR "CUDA runtime library not found. Please install the CUDA toolkit.")
    endif()

    message(STATUS "TensorRT include directory: ${DEPTHANYTHINGV2_TENSORRT_INCLUDE_DIR}")
    message(STATUS "TensorRT library: ${DEPTHANYTHINGV2_TENSORRT_LIBRARY}")
    message(STATUS "TensorRT ONNX parser: ${DEPTHANYTHINGV2_TENSORRT_ONNX_PARSER}")
    message(STATUS "CUDA runtime library: ${DEPTHANYTHINGV2_CUDA_RUNTIME_LIBRARY}")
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
