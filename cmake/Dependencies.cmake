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

# --- LibTorch engine (optional in Wave 0; required for ff_demo) ---
option(FOUNDATIONFLOW_WITH_TORCH "Build the LibTorch C++ FoundationFlow engine and ff_demo" OFF)
if(FOUNDATIONFLOW_WITH_TORCH)
    find_package(Torch REQUIRED)
    message(STATUS "Torch: ${TORCH_VERSION} (${Torch_DIR})")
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
