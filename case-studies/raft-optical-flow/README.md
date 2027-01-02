# RAFT Optical Flow

This case study contains an experimental C++ application for optical flow inference using a
TorchScript-exported RAFT model. It is maintained in the [C++ Inference Lab](../../README.md).

The current application in `main.cpp` accepts either a video or a pair of images, loads a
TorchScript model, and writes a colorized flow visualization. The repository also contains an
experimental TensorRT path in `flow_trt_main.cpp`. Model accuracy, numerical parity, and runtime
performance have not yet been established in the lab.

## Build

Requirements are a C++17 compiler, CMake, OpenCV development files, and a LibTorch C++ distribution
compatible with the project. The upstream notes name LibTorch 2.5.1. The lab has compile-checked
the CPU application with GCC 15.2, LibTorch 2.10.0+cpu, and OpenCV 4.10.0. That build does not
validate model behavior or parity. See the [migration validation record](specs/features/2027-01-02-lab-migration/validation.md).

Configure with the Torch CMake package directory or prefix supplied explicitly. For a Python
installation that includes LibTorch CMake files, use `torch.utils.cmake_prefix_path`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build --parallel
```

The executable usage is:

```text
build/torchscript-raft-optical-flow video <model.pt> <video>
build/torchscript-raft-optical-flow image <model.pt> <image1> <image2>
```

`Torch_DIR` can also be passed directly with `-DTorch_DIR=/path/to/share/cmake/Torch`. If neither
it nor `CMAKE_PREFIX_PATH` is set, CMake checks `$HOME/libtorch/share/cmake/Torch` as a convenience
fallback.

## Scope and gaps

The [RAFT notes](docs/raft.md) and [export guide](docs/raft_model_export.md) preserve upstream
project documentation. The repository does not currently include an automated test suite or
tracked input/model pair for a reproducible reference comparison. Export script behavior and the
TensorRT path need separate validation before they can support correctness or performance claims.
