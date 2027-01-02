cmake_minimum_required(VERSION 3.12)
project(optical-flow-estimation)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV package
find_package(OpenCV REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")

# Check for OpenCV optional modules
if(OpenCV_VERSION VERSION_GREATER_EQUAL "4.0")
    # Check for optflow module (contains DIS)
    find_package(OpenCV COMPONENTS optflow)
    if(OpenCV_optflow_FOUND)
        message(STATUS "OpenCV optflow module found")
        add_compile_definitions(HAVE_OPENCV_OPTFLOW)
    else()
        message(STATUS "OpenCV optflow module NOT found - DIS will not be available")
    endif()

    # Check for CUDA optflow module
    find_package(OpenCV COMPONENTS cudaoptflow)
    if(OpenCV_cudaoptflow_FOUND)
        message(STATUS "OpenCV cudaoptflow module found")
        add_compile_definitions(HAVE_OPENCV_CUDAOPTFLOW)
    else()
        message(STATUS "OpenCV cudaoptflow module NOT found - GPU Farneback will not be available")
    endif()
endif()

# Use a caller-provided Torch_DIR or CMAKE_PREFIX_PATH when available. Preserve the original
# $HOME/libtorch location as a convenience fallback for standalone builds.
if(NOT Torch_DIR AND NOT CMAKE_PREFIX_PATH AND
   EXISTS "$ENV{HOME}/libtorch/share/cmake/Torch/TorchConfig.cmake")
    set(Torch_DIR "$ENV{HOME}/libtorch/share/cmake/Torch")
endif()
message(STATUS "Torch_DIR: ${Torch_DIR}")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Find CUDA
find_package(CUDA)
if(CUDA_FOUND)
    message(STATUS "CUDA found: Enabling CUDA support")
    add_compile_definitions(TORCH_CUDA_AVAILABLE)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${TORCH_CUDA_FLAGS}")
else()
    message(STATUS "CUDA not found: Building CPU-only version")
endif()

# Source files
set(SOURCES
    src/optical_flow_model_strategy.cpp
    src/dense_flow_strategy.cpp
    src/sparse_flow_strategy.cpp
    main.cpp
)

# Include directories
include_directories(${CMAKE_SOURCE_DIR})

# Create the executable
add_executable(optical-flow-benchmark ${SOURCES})

# Link against OpenCV and Torch libraries
target_link_libraries(optical-flow-benchmark
    ${OpenCV_LIBS}
    ${TORCH_LIBRARIES}
)

# Optional: Print build type and flags for debugging
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "CXX FLAGS: ${CMAKE_CXX_FLAGS}")
if(CUDA_FOUND)
    message(STATUS "CUDA FLAGS: ${CMAKE_CUDA_FLAGS}")
endif()

# Installation
install(TARGETS optical-flow-benchmark
        RUNTIME DESTINATION bin)

message(STATUS "")
message(STATUS "===================================")
message(STATUS "Optical Flow Estimation Build Info")
message(STATUS "===================================")
message(STATUS "Executable: optical-flow-benchmark")
message(STATUS "===================================")
message(STATUS "")
