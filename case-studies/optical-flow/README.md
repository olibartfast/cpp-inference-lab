# Optical Flow

This case study contains an experimental C++ optical flow framework using Strategy and Factory
patterns. It is maintained in the [C++ Inference Lab](../../README.md).

The application in `main.cpp` processes videos, image pairs, or algorithm benchmarks. It supports
the TorchScript Optical Flow model through LibTorch (`optical-flow` algorithm) plus OpenCV dense
and sparse algorithms: Farneback, Farneback-CUDA, DIS presets, and Lucas-Kanade. The repository
also contains a separate experimental TensorRT path in `flow_trt_main.cpp` and `flow_trt_main.sh`.
Model accuracy, numerical parity, and runtime performance have not yet been established in the lab.

## Build

Requirements are a C++17 compiler, CMake, OpenCV development files with the optional `optflow`
and `cudaoptflow` modules for DIS/Farneback-CUDA, and a LibTorch C++ distribution compatible with
the project. The lab has compile-checked the CPU application with LibTorch and OpenCV. That build
does not validate model behavior or parity. See the
[update validation record](specs/features/2027-01-02-optical-flow-update/validation.md).

Configure with the Torch CMake package directory or prefix supplied explicitly. For a Python
installation that includes LibTorch CMake files, use `torch.utils.cmake_prefix_path`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build --parallel
```

The executable usage is:

```text
build/optical-flow-benchmark --list
build/optical-flow-benchmark -m video -a farneback -v <video>
build/optical-flow-benchmark -m image -a optical-flow -p <model.pt> -1 <image1> -2 <image2>
build/optical-flow-benchmark -m benchmark -a farneback -a dis -a lk -v <video> --csv <results.csv>
```

`Torch_DIR` can also be passed directly with `-DTorch_DIR=/path/to/share/cmake/Torch`. If neither
it nor `CMAKE_PREFIX_PATH` is set, CMake checks `$HOME/libtorch/share/cmake/Torch` as a convenience
fallback.

## Scope and gaps

Upstream project documentation is preserved under [docs](docs/), including the architecture,
quickstart, Docker guide and implementation summary. The repository does not currently include an
automated test suite or tracked input/model pair for a reproducible reference comparison. Export
script behavior, the TensorRT path, and parity/performance claims remain pending validation.
