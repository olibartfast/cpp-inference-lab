# Multi-stage Dockerfile for Optical Flow Estimation
# Supports both CPU and GPU (CUDA) versions

ARG CUDA_VERSION=11.8.0
ARG UBUNTU_VERSION=22.04

# Stage 1: Base image with dependencies
FROM nvidia/cuda:${CUDA_VERSION}-cudnn8-devel-ubuntu${UBUNTU_VERSION} as base

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    pkg-config \
    libgtk-3-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    gfortran \
    openexr \
    libatlas-base-dev \
    python3-dev \
    python3-pip \
    libtbb2 \
    libtbb-dev \
    libdc1394-dev \
    libopenexr-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer1.0-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Stage 2: Build OpenCV with contrib modules
FROM base as opencv-builder

ARG OPENCV_VERSION=4.8.0

# Download OpenCV and opencv_contrib
RUN wget -O opencv.zip https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip && \
    wget -O opencv_contrib.zip https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION}.zip && \
    unzip opencv.zip && \
    unzip opencv_contrib.zip && \
    mv opencv-${OPENCV_VERSION} opencv && \
    mv opencv_contrib-${OPENCV_VERSION} opencv_contrib

# Build OpenCV with CUDA and contrib modules
RUN cd opencv && mkdir build && cd build && \
    cmake -D CMAKE_BUILD_TYPE=RELEASE \
          -D CMAKE_INSTALL_PREFIX=/usr/local \
          -D OPENCV_EXTRA_MODULES_PATH=/workspace/opencv_contrib/modules \
          -D WITH_CUDA=ON \
          -D WITH_CUDNN=ON \
          -D OPENCV_DNN_CUDA=ON \
          -D ENABLE_FAST_MATH=ON \
          -D CUDA_FAST_MATH=ON \
          -D CUDA_ARCH_BIN="7.0,7.5,8.0,8.6,8.9" \
          -D WITH_CUBLAS=ON \
          -D WITH_TBB=ON \
          -D WITH_V4L=ON \
          -D WITH_QT=OFF \
          -D WITH_OPENGL=ON \
          -D WITH_GSTREAMER=ON \
          -D BUILD_opencv_cudacodec=OFF \
          -D BUILD_EXAMPLES=OFF \
          -D BUILD_TESTS=OFF \
          -D BUILD_PERF_TESTS=OFF \
          -D BUILD_opencv_java=OFF \
          -D BUILD_opencv_python2=OFF \
          -D BUILD_opencv_python3=ON \
          .. && \
    make -j$(nproc) && \
    make install && \
    ldconfig

# Stage 3: Install LibTorch
FROM base as libtorch-installer

COPY --from=opencv-builder /usr/local /usr/local
RUN ldconfig

ARG TORCH_VERSION=2.1.0
ARG CUDA_VERSION_SHORT=cu118

# Download and install LibTorch (CUDA version)
RUN wget https://download.pytorch.org/libtorch/${CUDA_VERSION_SHORT}/libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}%2B${CUDA_VERSION_SHORT}.zip && \
    unzip libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}+${CUDA_VERSION_SHORT}.zip -d /opt && \
    rm libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}+${CUDA_VERSION_SHORT}.zip

# Create symlink for easier access
RUN ln -s /opt/libtorch /root/libtorch

# Set environment variables
ENV Torch_DIR=/root/libtorch/share/cmake/Torch
ENV LD_LIBRARY_PATH=/root/libtorch/lib:$LD_LIBRARY_PATH

# Stage 4: Final runtime image
FROM libtorch-installer as runtime

# Copy project files
COPY . /workspace/optical-flow-estimation

# Set working directory
WORKDIR /workspace/optical-flow-estimation

# Create build directory and build the project
RUN mkdir -p build && cd build && \
    cmake .. && \
    cmake --build . -j$(nproc)

# Create directories for input/output
RUN mkdir -p /workspace/input /workspace/output /workspace/models

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["/bin/bash"]

# Stage 5: CPU-only version (lightweight)
FROM ubuntu:${UBUNTU_VERSION} as cpu-only

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install system dependencies (CPU only)
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    pkg-config \
    libgtk-3-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    gfortran \
    openexr \
    libatlas-base-dev \
    python3-dev \
    python3-pip \
    libtbb2 \
    libtbb-dev \
    libdc1394-dev \
    libopenexr-dev \
    libgstreamer-plugins-base1.0-dev \
    libgstreamer1.0-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Build OpenCV (CPU only, simpler)
ARG OPENCV_VERSION=4.8.0

RUN wget -O opencv.zip https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip && \
    wget -O opencv_contrib.zip https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION}.zip && \
    unzip opencv.zip && \
    unzip opencv_contrib.zip && \
    mv opencv-${OPENCV_VERSION} opencv && \
    mv opencv_contrib-${OPENCV_VERSION} opencv_contrib && \
    cd opencv && mkdir build && cd build && \
    cmake -D CMAKE_BUILD_TYPE=RELEASE \
          -D CMAKE_INSTALL_PREFIX=/usr/local \
          -D OPENCV_EXTRA_MODULES_PATH=/workspace/opencv_contrib/modules \
          -D BUILD_EXAMPLES=OFF \
          -D BUILD_TESTS=OFF \
          -D BUILD_PERF_TESTS=OFF \
          -D BUILD_opencv_java=OFF \
          -D BUILD_opencv_python2=OFF \
          -D BUILD_opencv_python3=ON \
          .. && \
    make -j$(nproc) && \
    make install && \
    ldconfig && \
    cd /workspace && \
    rm -rf opencv opencv_contrib opencv.zip opencv_contrib.zip

# Download and install LibTorch (CPU version)
ARG TORCH_VERSION=2.1.0

RUN wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}%2Bcpu.zip && \
    unzip libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}+cpu.zip -d /opt && \
    rm libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}+cpu.zip && \
    ln -s /opt/libtorch /root/libtorch

# Set environment variables
ENV Torch_DIR=/root/libtorch/share/cmake/Torch
ENV LD_LIBRARY_PATH=/root/libtorch/lib:$LD_LIBRARY_PATH

# Copy project files
COPY . /workspace/optical-flow-estimation

# Set working directory
WORKDIR /workspace/optical-flow-estimation

# Create build directory and build the project
RUN mkdir -p build && cd build && \
    cmake .. && \
    cmake --build . -j$(nproc)

# Create directories for input/output
RUN mkdir -p /workspace/input /workspace/output /workspace/models

# Default command
CMD ["/bin/bash"]
