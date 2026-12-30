# --- Compiler warnings and options ---
set(PROJECT_WARNING_FLAGS
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wold-style-cast
    -Wcast-align -Wunused -Woverloaded-virtual -Wconversion -Wsign-conversion
    -Wnull-dereference -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
)

option(FOUNDATIONFLOW_WERROR "Treat compiler warnings as errors" OFF)
if(FOUNDATIONFLOW_WERROR)
    list(APPEND PROJECT_WARNING_FLAGS -Werror)
endif()

option(FOUNDATIONFLOW_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(FOUNDATIONFLOW_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# --- System dependencies ---
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
message(STATUS "OpenCV: ${OpenCV_VERSION} (${OpenCV_INCLUDE_DIRS})")

# --- LibTorch engine (optional; required for ff_demo) ---
option(FOUNDATIONFLOW_WITH_TORCH "Build the LibTorch C++ FoundationFlow engine and ff_demo" OFF)
if(FOUNDATIONFLOW_WITH_TORCH)
    find_package(Torch REQUIRED)
    message(STATUS "Torch: ${TORCH_VERSION} (${Torch_DIR})")

    # JSON parser for the safetensors header (system package preferred, pinned FetchContent fallback)
    find_package(nlohmann_json 3.10 QUIET)
    if(nlohmann_json_FOUND)
        message(STATUS "nlohmann_json: ${nlohmann_json_VERSION} (system package)")
    else()
        message(STATUS "nlohmann_json: system package not found; fetching v3.12.0")
        include(FetchContent)
        set(JSON_SystemInclude ON CACHE INTERNAL "")
        FetchContent_Declare(nlohmann_json
            URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
            URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
        )
        FetchContent_MakeAvailable(nlohmann_json)
    endif()

    # safetensors reader/writer (installed package, local sibling checkout, or pinned FetchContent)
    set(FOUNDATIONFLOW_SAFETENSORS_IO_DIR "" CACHE PATH
        "Optional local safetensors-io checkout (default: installed package, sibling ../safetensors-io, or pinned fetch)")
    if(NOT FOUNDATIONFLOW_SAFETENSORS_IO_DIR AND EXISTS "${CMAKE_SOURCE_DIR}/../safetensors-io/CMakeLists.txt")
        set(FOUNDATIONFLOW_SAFETENSORS_IO_DIR "${CMAKE_SOURCE_DIR}/../safetensors-io")
    endif()
    set(STIO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(STIO_BUILD_CLI OFF CACHE BOOL "" FORCE)
    set(STIO_WITH_TORCH ON CACHE BOOL "" FORCE)
    set(STIO_WERROR ${FOUNDATIONFLOW_WERROR} CACHE BOOL "" FORCE)
    if(FOUNDATIONFLOW_SAFETENSORS_IO_DIR)
        add_subdirectory("${FOUNDATIONFLOW_SAFETENSORS_IO_DIR}"
            "${CMAKE_BINARY_DIR}/_deps/safetensors-io" EXCLUDE_FROM_ALL)
        message(STATUS "safetensors-io: ${FOUNDATIONFLOW_SAFETENSORS_IO_DIR} (local checkout)")
    else()
        find_package(safetensors-io 0.2 CONFIG QUIET)
        if(TARGET stio::core)
            message(STATUS "safetensors-io: installed package")
        else()
            message(STATUS "safetensors-io: fetching v0.2.0")
            include(FetchContent)
            FetchContent_Declare(safetensors_io
                GIT_REPOSITORY https://github.com/olibartfast/safetensors-io.git
                GIT_TAG v0.2.0
                GIT_SHALLOW TRUE
            )
            FetchContent_MakeAvailable(safetensors_io)
        endif()
    endif()
endif()

# --- Runtime-switchable depth frontend (optional ONNX Runtime) ---
option(FOUNDATIONFLOW_WITH_ONNX_RUNTIME "Build runtime-switchable ONNX Runtime depth backends" OFF)
set(FOUNDATIONFLOW_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime installation root (include/ and lib/)")
if(FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
    if(NOT FOUNDATIONFLOW_ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
        set(FOUNDATIONFLOW_ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
    endif()
    find_path(ONNXRUNTIME_INCLUDE_DIR
        NAMES onnxruntime_cxx_api.h
        HINTS
            "${FOUNDATIONFLOW_ONNXRUNTIME_ROOT}/include"
            "/usr/include"
            "/usr/local/include"
    )
    find_file(ONNXRUNTIME_LIBRARY
        NAMES libonnxruntime.so libonnxruntime.so.1.28.0 libonnxruntime.so.1.19.2 onnxruntime.lib
        HINTS
            "${FOUNDATIONFLOW_ONNXRUNTIME_ROOT}/lib"
            "/usr/lib"
            "/usr/local/lib"
    )
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR
            "FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON requires ONNX Runtime headers and library. "
            "Set -DFOUNDATIONFLOW_ONNXRUNTIME_ROOT=/path/to/onnxruntime.")
    endif()
    get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
    message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIBRARY} (headers: ${ONNXRUNTIME_INCLUDE_DIR})")
endif()

# --- Opt-in external depth repositories (FetchContent, pinned) ---
option(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS
       "Use pinned external DA2/DA3/FoundationStereo C++ libraries via FetchContent" OFF)
option(FOUNDATIONFLOW_DEPTH_USE_TENSORRT
       "Build the fetched external depth libraries with their native TensorRT 11 backend" OFF)
set(FOUNDATIONFLOW_TENSORRT_ROOTDIR "" CACHE PATH
    "Pre-staged TensorRT 11 installation root (include/ and lib/) for FOUNDATIONFLOW_DEPTH_USE_TENSORRT")
if(FOUNDATIONFLOW_DEPTH_USE_TENSORRT AND NOT FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
    message(FATAL_ERROR
        "FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON requires FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON "
        "(the native TensorRT depth backends live in the fetched depth libraries).")
endif()
if(FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS)
    if(FOUNDATIONFLOW_DEPTH_USE_TENSORRT)
        # Native TensorRT depth backends replace ONNX Runtime in the fetched libraries; the
        # parent build does not need ONNX Runtime (it may still be enabled for other uses).
        if(NOT FOUNDATIONFLOW_TENSORRT_ROOTDIR AND DEFINED ENV{FOUNDATIONFLOW_TENSORRT_ROOTDIR})
            set(FOUNDATIONFLOW_TENSORRT_ROOTDIR "$ENV{FOUNDATIONFLOW_TENSORRT_ROOTDIR}")
        endif()
        if(NOT FOUNDATIONFLOW_TENSORRT_ROOTDIR AND DEFINED ENV{TENSORRT_ROOTDIR})
            set(FOUNDATIONFLOW_TENSORRT_ROOTDIR "$ENV{TENSORRT_ROOTDIR}")
        endif()
        if(NOT FOUNDATIONFLOW_TENSORRT_ROOTDIR)
            message(FATAL_ERROR
                "FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON requires FOUNDATIONFLOW_TENSORRT_ROOTDIR "
                "(or TENSORRT_ROOTDIR in the environment) pointing at a pre-staged TensorRT 11 "
                "installation (include/NvInfer.h, lib/libnvinfer.so, lib/libnvonnxparser.so).")
        endif()
        foreach(_ff_trt_required include/NvInfer.h lib/libnvinfer.so lib/libnvonnxparser.so)
            if(NOT EXISTS "${FOUNDATIONFLOW_TENSORRT_ROOTDIR}/${_ff_trt_required}")
                message(FATAL_ERROR
                    "FOUNDATIONFLOW_TENSORRT_ROOTDIR=${FOUNDATIONFLOW_TENSORRT_ROOTDIR} is missing "
                    "${_ff_trt_required}; a pre-staged TensorRT 11 installation is required.")
            endif()
        endforeach()
        message(STATUS "Depth backend: native TensorRT 11 (root: ${FOUNDATIONFLOW_TENSORRT_ROOTDIR})")
    else()
        if(NOT FOUNDATIONFLOW_WITH_ONNX_RUNTIME)
            message(FATAL_ERROR
                "FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON requires "
                "FOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON unless FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON.")
        endif()
        if(NOT FOUNDATIONFLOW_ONNXRUNTIME_ROOT)
            message(FATAL_ERROR
                "FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON requires FOUNDATIONFLOW_ONNXRUNTIME_ROOT "
                "(or ONNXRUNTIME_ROOT in the environment) so the external depth targets share the same "
                "ONNX Runtime installation.")
        endif()
        message(STATUS "Depth backend: ONNX Runtime (root: ${FOUNDATIONFLOW_ONNXRUNTIME_ROOT})")
    endif()

    include(FetchContent)

    # Keep the external repositories library-only and configure their compile-time backend.
    set(DEPTHANYTHINGV2_BUILD_APPS OFF CACHE BOOL "" FORCE)
    set(DEPTHANYTHINGV2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(DA3_BUILD_APPS OFF CACHE BOOL "" FORCE)
    set(DA3_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(FOUNDATIONSTEREO_BUILD_APPS OFF CACHE BOOL "" FORCE)
    set(FOUNDATIONSTEREO_BUILD_TESTS OFF CACHE BOOL "" FORCE)

    if(FOUNDATIONFLOW_DEPTH_USE_TENSORRT)
        set(DEPTHANYTHINGV2_WITH_ONNX_RUNTIME OFF CACHE BOOL "" FORCE)
        set(DEPTHANYTHINGV2_USE_TENSORRT ON CACHE BOOL "" FORCE)
        set(DEPTHANYTHINGV2_TENSORRT_ROOTDIR "${FOUNDATIONFLOW_TENSORRT_ROOTDIR}" CACHE PATH "" FORCE)

        # DA3's CMake uses unprefixed USE_ONNX_RUNTIME / USE_TENSORRT / TENSORRT_ROOTDIR.
        set(USE_ONNX_RUNTIME OFF CACHE BOOL "" FORCE)
        set(USE_TENSORRT ON CACHE BOOL "" FORCE)
        set(TENSORRT_ROOTDIR "${FOUNDATIONFLOW_TENSORRT_ROOTDIR}" CACHE PATH "" FORCE)
        set(DA3_DOWNLOAD_ONNXRUNTIME OFF CACHE BOOL "" FORCE)

        set(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME OFF CACHE BOOL "" FORCE)
        set(FOUNDATIONSTEREO_USE_TENSORRT ON CACHE BOOL "" FORCE)
        set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "${FOUNDATIONFLOW_TENSORRT_ROOTDIR}" CACHE PATH "" FORCE)
    else()
        set(DEPTHANYTHINGV2_WITH_ONNX_RUNTIME ON CACHE BOOL "" FORCE)
        set(DEPTHANYTHINGV2_USE_TENSORRT OFF CACHE BOOL "" FORCE)
        set(DEPTHANYTHINGV2_ONNXRUNTIME_ROOT "${FOUNDATIONFLOW_ONNXRUNTIME_ROOT}" CACHE PATH "" FORCE)

        set(USE_ONNX_RUNTIME ON CACHE BOOL "" FORCE)
        set(USE_TENSORRT OFF CACHE BOOL "" FORCE)
        set(DA3_DOWNLOAD_ONNXRUNTIME OFF CACHE BOOL "" FORCE)
        set(DA3_ONNXRUNTIME_ROOT "${FOUNDATIONFLOW_ONNXRUNTIME_ROOT}" CACHE PATH "" FORCE)

        set(FOUNDATIONSTEREO_WITH_ONNX_RUNTIME ON CACHE BOOL "" FORCE)
        set(FOUNDATIONSTEREO_USE_TENSORRT OFF CACHE BOOL "" FORCE)
        set(FOUNDATIONSTEREO_ONNXRUNTIME_ROOT "${FOUNDATIONFLOW_ONNXRUNTIME_ROOT}" CACHE PATH "" FORCE)
    endif()

    FetchContent_Declare(depthanythingv2_inference
        GIT_REPOSITORY https://github.com/olibartfast/depth-anything-v2-cpp-inference.git
        GIT_TAG db01b58e06b05e9c30c937b0055331eed7eda5ee
    )
    FetchContent_Declare(da3_inference
        GIT_REPOSITORY https://github.com/olibartfast/depth-anything-3-cpp-inference.git
        GIT_TAG d9f8b3fd4fd15372774f555d25fb86ce8bc257c3
    )
    FetchContent_Declare(foundationstereo_inference
        GIT_REPOSITORY https://github.com/olibartfast/foundation-stereo-cpp-inference.git
        GIT_TAG fe39e25d34285d707126f4e6dc130d5b8a4eac06
    )
    FetchContent_MakeAvailable(depthanythingv2_inference da3_inference foundationstereo_inference)
    if(FOUNDATIONFLOW_DEPTH_USE_TENSORRT)
        message(STATUS "External depth repositories: DA2 + DA3 + FoundationStereo (pinned FetchContent, TensorRT 11)")
    else()
        message(STATUS "External depth repositories: DA2 + DA3 + FoundationStereo (pinned FetchContent)")
    endif()
endif()

# --- GoogleTest (system package preferred, pinned FetchContent fallback) ---
if(FOUNDATIONFLOW_BUILD_TESTS)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        message(STATUS "GoogleTest: system package")
    else()
        message(STATUS "GoogleTest: system package not found; fetching release-1.12.1")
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
