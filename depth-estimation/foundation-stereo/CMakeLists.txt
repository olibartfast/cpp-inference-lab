cmake_minimum_required(VERSION 3.21)
project(foundationstereo_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    set(FOUNDATIONSTEREO_IS_TOP_LEVEL ON)
else()
    set(FOUNDATIONSTEREO_IS_TOP_LEVEL OFF)
endif()

option(FOUNDATIONSTEREO_BUILD_APPS "Build FoundationStereo CLI applications" ${FOUNDATIONSTEREO_IS_TOP_LEVEL})
option(FOUNDATIONSTEREO_BUILD_TESTS "Build FoundationStereo tests" ${FOUNDATIONSTEREO_IS_TOP_LEVEL})
option(FOUNDATIONSTEREO_WERROR "Treat FoundationStereo warnings as errors" OFF)
option(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME "Build FoundationStereo ONNX Runtime inference" ON)
option(FOUNDATIONSTEREO_USE_TENSORRT "Build FoundationStereo native TensorRT inference" OFF)
set(FOUNDATIONSTEREO_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime installation root (include/ and lib/)")
set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "" CACHE PATH "TensorRT installation root (include/ and lib/)")

if(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME AND FOUNDATIONSTEREO_USE_TENSORRT)
    message(FATAL_ERROR
        "Enable only one FoundationStereo backend: FOUNDATIONSTEREO_WITH_ONNX_RUNTIME=ON or "
        "FOUNDATIONSTEREO_USE_TENSORRT=ON.")
endif()

set(PROJECT_WARNING_FLAGS
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wnull-dereference -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
)
if(FOUNDATIONSTEREO_WERROR)
    list(APPEND PROJECT_WARNING_FLAGS -Werror)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
message(STATUS "OpenCV: ${OpenCV_VERSION} (${OpenCV_INCLUDE_DIRS})")

if(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME)
    if(NOT FOUNDATIONSTEREO_ONNXRUNTIME_ROOT AND DEFINED ENV{FOUNDATIONSTEREO_ONNXRUNTIME_ROOT})
        set(FOUNDATIONSTEREO_ONNXRUNTIME_ROOT "$ENV{FOUNDATIONSTEREO_ONNXRUNTIME_ROOT}")
    endif()
    if(NOT FOUNDATIONSTEREO_ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
        set(FOUNDATIONSTEREO_ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
    endif()
    find_path(FOUNDATIONSTEREO_ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS
            "${FOUNDATIONSTEREO_ONNXRUNTIME_ROOT}/include"
            "/usr/include"
            "/usr/local/include"
    )
    find_file(FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY
        NAMES libonnxruntime.so libonnxruntime.so.1.28.0 libonnxruntime.so.1.23.2 libonnxruntime.so.1.21.0
              libonnxruntime.so.1.19.2 onnxruntime.lib
        HINTS
            "${FOUNDATIONSTEREO_ONNXRUNTIME_ROOT}/lib"
            "/usr/lib"
            "/usr/local/lib"
    )
    if(NOT FOUNDATIONSTEREO_ONNXRUNTIME_INCLUDE_DIR OR NOT FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR
            "FOUNDATIONSTEREO_WITH_ONNX_RUNTIME=ON requires ONNX Runtime headers and library. "
            "Set -DFOUNDATIONSTEREO_ONNXRUNTIME_ROOT=/path/to/onnxruntime or ONNXRUNTIME_ROOT.")
    endif()
    get_filename_component(FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY_DIR
                           "${FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY}" DIRECTORY)
    message(STATUS "ONNX Runtime: ${FOUNDATIONSTEREO_ONNXRUNTIME_LIBRARY} "
                   "(headers: ${FOUNDATIONSTEREO_ONNXRUNTIME_INCLUDE_DIR})")
endif()

# --- Native TensorRT backend (optional; TensorRT 11, strongly typed) ---
# Pinned to the same version as the DA3 and rf-detr C++ repositories:
# TensorRT 11.2.1.2 built against CUDA 13.3. The 11.x Linux tarball is
# zstd-compressed and named
#   TensorRT-Enterprise-<version>-Linux-x86_64-cuda-<cuda>-Release-external.tar.zst
# and unpacks to TensorRT-<version>/. `cmake -E tar` detects the compression on
# extraction. A pre-staged prefix via FOUNDATIONSTEREO_TENSORRT_ROOTDIR or the
# TENSORRT_ROOTDIR environment variable wins over the in-build download.
if(FOUNDATIONSTEREO_USE_TENSORRT)
    message(STATUS "Configuring FoundationStereo TensorRT backend...")

    set(FOUNDATIONSTEREO_TRT_VERSION "11.2.1.2" CACHE STRING "TensorRT version (four-component)")
    set(FOUNDATIONSTEREO_TRT_CUDA_VERSION "13.3" CACHE STRING "CUDA series TensorRT is built against")
    string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" FOUNDATIONSTEREO_TRT_SHORT_VERSION
                 "${FOUNDATIONSTEREO_TRT_VERSION}")
    if(FOUNDATIONSTEREO_TRT_VERSION VERSION_LESS 11)
        message(FATAL_ERROR
            "FOUNDATIONSTEREO_TRT_VERSION=${FOUNDATIONSTEREO_TRT_VERSION}: only TensorRT 11 is supported")
    endif()

    set(FOUNDATIONSTEREO_TRT_ARCHIVE_NAME
        "TensorRT-Enterprise-${FOUNDATIONSTEREO_TRT_VERSION}-Linux-x86_64-cuda-${FOUNDATIONSTEREO_TRT_CUDA_VERSION}-Release-external.tar.zst")
    set(FOUNDATIONSTEREO_TRT_URL
        "https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/${FOUNDATIONSTEREO_TRT_SHORT_VERSION}/tars/${FOUNDATIONSTEREO_TRT_ARCHIVE_NAME}")

    if(NOT FOUNDATIONSTEREO_TENSORRT_ROOTDIR AND DEFINED ENV{FOUNDATIONSTEREO_TENSORRT_ROOTDIR})
        set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "$ENV{FOUNDATIONSTEREO_TENSORRT_ROOTDIR}")
    endif()
    if(NOT FOUNDATIONSTEREO_TENSORRT_ROOTDIR AND DEFINED ENV{TENSORRT_ROOTDIR})
        set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "$ENV{TENSORRT_ROOTDIR}")
    endif()

    set(FOUNDATIONSTEREO_TRT_DEPS_DIR "${CMAKE_BINARY_DIR}/_deps")
    set(FOUNDATIONSTEREO_TRT_DOWNLOAD_PATH
        "${FOUNDATIONSTEREO_TRT_DEPS_DIR}/${FOUNDATIONSTEREO_TRT_ARCHIVE_NAME}")
    set(FOUNDATIONSTEREO_TRT_INSTALL_DIR
        "${FOUNDATIONSTEREO_TRT_DEPS_DIR}/TensorRT-${FOUNDATIONSTEREO_TRT_VERSION}")

    if(FOUNDATIONSTEREO_TENSORRT_ROOTDIR AND NOT EXISTS "${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}/include/NvInfer.h")
        message(FATAL_ERROR
            "FOUNDATIONSTEREO_TENSORRT_ROOTDIR=${FOUNDATIONSTEREO_TENSORRT_ROOTDIR} does not contain "
            "include/NvInfer.h; unset it to download TensorRT or point at a valid pre-staged prefix.")
    endif()
    if(FOUNDATIONSTEREO_TENSORRT_ROOTDIR AND EXISTS "${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}/include/NvInfer.h")
        message(STATUS "Using pre-staged TensorRT at: ${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}")
        set(FOUNDATIONSTEREO_TRT_INSTALL_DIR "${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}")
    elseif(NOT EXISTS "${FOUNDATIONSTEREO_TRT_INSTALL_DIR}/include/NvInfer.h")
        message(STATUS "TensorRT not found; downloading and extracting...")
        file(MAKE_DIRECTORY "${FOUNDATIONSTEREO_TRT_DEPS_DIR}")
        if(NOT EXISTS "${FOUNDATIONSTEREO_TRT_DOWNLOAD_PATH}")
            message(STATUS "Downloading TensorRT from ${FOUNDATIONSTEREO_TRT_URL}...")
            file(DOWNLOAD ${FOUNDATIONSTEREO_TRT_URL} ${FOUNDATIONSTEREO_TRT_DOWNLOAD_PATH}
                 SHOW_PROGRESS TIMEOUT 600 STATUS download_status)
            list(GET download_status 0 download_code)
            list(GET download_status 1 download_message)
            if(NOT download_code EQUAL 0)
                message(FATAL_ERROR "TensorRT download failed: ${download_message}")
            endif()
        else()
            message(STATUS "Using existing TensorRT archive: ${FOUNDATIONSTEREO_TRT_DOWNLOAD_PATH}")
        endif()
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E tar xf "${FOUNDATIONSTEREO_TRT_DOWNLOAD_PATH}"
            WORKING_DIRECTORY "${FOUNDATIONSTEREO_TRT_DEPS_DIR}"
            RESULT_VARIABLE extract_result
        )
        if(NOT extract_result EQUAL 0)
            message(FATAL_ERROR "TensorRT extraction failed with result: ${extract_result}")
        endif()
        if(NOT EXISTS "${FOUNDATIONSTEREO_TRT_INSTALL_DIR}/include/NvInfer.h")
            message(FATAL_ERROR
                "TensorRT extraction failed: expected ${FOUNDATIONSTEREO_TRT_INSTALL_DIR}")
        endif()
        set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "${FOUNDATIONSTEREO_TRT_INSTALL_DIR}" CACHE PATH
            "TensorRT installation root (include/ and lib/)" FORCE)
    else()
        set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "${FOUNDATIONSTEREO_TRT_INSTALL_DIR}" CACHE PATH
            "TensorRT installation root (include/ and lib/)" FORCE)
    endif()

    set(FOUNDATIONSTEREO_TENSORRT_INCLUDE_DIR "${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}/include")
    set(FOUNDATIONSTEREO_TENSORRT_LIBRARY "${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}/lib/libnvinfer.so")
    set(FOUNDATIONSTEREO_TENSORRT_ONNX_PARSER
        "${FOUNDATIONSTEREO_TENSORRT_ROOTDIR}/lib/libnvonnxparser.so")

    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        set(FOUNDATIONSTEREO_CUDA_RUNTIME_LIBRARY CUDA::cudart)
    else()
        find_package(CUDA QUIET)
        if(NOT CUDA_FOUND)
            find_library(FOUNDATIONSTEREO_CUDA_RUNTIME_LIBRARY cudart
                HINTS
                    /usr/local/cuda-${FOUNDATIONSTEREO_TRT_CUDA_VERSION}/lib64
                    /usr/local/cuda/lib64
                    /usr/lib/x86_64-linux-gnu
                PATH_SUFFIXES lib lib64
            )
        else()
            set(FOUNDATIONSTEREO_CUDA_RUNTIME_LIBRARY ${CUDA_LIBRARIES})
        endif()
    endif()

    if(NOT EXISTS "${FOUNDATIONSTEREO_TENSORRT_INCLUDE_DIR}/NvInfer.h")
        message(FATAL_ERROR
            "TensorRT include directory not found at: ${FOUNDATIONSTEREO_TENSORRT_INCLUDE_DIR}")
    endif()
    if(NOT EXISTS "${FOUNDATIONSTEREO_TENSORRT_LIBRARY}")
        message(FATAL_ERROR "TensorRT library not found: ${FOUNDATIONSTEREO_TENSORRT_LIBRARY}")
    endif()
    if(NOT EXISTS "${FOUNDATIONSTEREO_TENSORRT_ONNX_PARSER}")
        message(FATAL_ERROR
            "TensorRT ONNX parser library not found: ${FOUNDATIONSTEREO_TENSORRT_ONNX_PARSER}")
    endif()
    if(NOT FOUNDATIONSTEREO_CUDA_RUNTIME_LIBRARY)
        message(FATAL_ERROR "CUDA runtime library not found. Please install the CUDA toolkit.")
    endif()

    message(STATUS "TensorRT include directory: ${FOUNDATIONSTEREO_TENSORRT_INCLUDE_DIR}")
    message(STATUS "TensorRT library: ${FOUNDATIONSTEREO_TENSORRT_LIBRARY}")
    message(STATUS "TensorRT ONNX parser: ${FOUNDATIONSTEREO_TENSORRT_ONNX_PARSER}")
    message(STATUS "CUDA runtime library: ${FOUNDATIONSTEREO_CUDA_RUNTIME_LIBRARY}")
endif()

if(FOUNDATIONSTEREO_BUILD_TESTS)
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
if(FOUNDATIONSTEREO_BUILD_APPS)
    add_subdirectory(apps)
endif()
if(FOUNDATIONSTEREO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
