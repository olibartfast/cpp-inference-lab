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
