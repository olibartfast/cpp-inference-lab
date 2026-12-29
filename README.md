# Depth Anything V2 C++ Inference

C++20 ONNX Runtime inference wrapper, CLI, and reusable CMake library target for
**Depth Anything V2 Metric** models (`Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf`).
This repository intentionally contains only the Depth Anything V2 metric frontend
(separate from the DA3 repository).

The library implements the ONNX contract used by FoundationFlow and neuriplo-tasks:

- **Input `pixel_values`**: `[1, 3, H, W]` `float32` (batch `1` or dynamic), direct bilinear
  resize (no aspect preservation), `BGR→RGB`, `[0, 1]` scaling, and ImageNet normalization
  (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Output `predicted_depth`**: `[1, H, W]` `float32` metric depth in **metres** (already
  metric; no additional scale factor).
- **Postprocessing**: cubic resize (`INTER_CUBIC`) to the original image dimensions and
  sanitization of non-finite or non-positive (`<= 0`) values to `0.0`.

Model weights and exported ONNX files are not bundled in this repository; see
[License](#license) for upstream checkpoint terms.

## Requirements

- CMake >= 3.21
- C++20 compiler (GCC or Clang; `CMakeLists.txt` currently uses GCC/Clang warning flags)
- OpenCV (`core`, `imgproc`, `imgcodecs`)
- ONNX Runtime C++ SDK (when `DEPTHANYTHINGV2_WITH_ONNX_RUNTIME=ON`; `cuda` and `tensorrt`
  execution providers require a GPU build of ONNX Runtime plus the corresponding runtime
  libraries)
- Ninja (optional; used in the build examples below)
- GoogleTest (optional when `DEPTHANYTHINGV2_BUILD_TESTS=ON`; system `GTest` is used if
  found, otherwise CMake fetches `googletest` via `FetchContent` at configure time)

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDEPTHANYTHINGV2_ONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
ctest --test-dir build --output-on-failure
```

ONNX Runtime can be pointed to with `-DDEPTHANYTHINGV2_ONNXRUNTIME_ROOT=/path/to/onnxruntime`
or via the `DEPTHANYTHINGV2_ONNXRUNTIME_ROOT` / `ONNXRUNTIME_ROOT` environment variables
(CMake also searches `/usr` and `/usr/local`). The root directory must contain
`include/onnxruntime_cxx_api.h` and `lib/libonnxruntime.so` (or one of the versioned library
filenames listed in `CMakeLists.txt`).

To build and test the preprocessing/postprocessing helpers without ONNX Runtime, configure
with `-DDEPTHANYTHINGV2_WITH_ONNX_RUNTIME=OFF`; calling `DepthAnythingV2::create()` then
throws a clear `std::runtime_error`.

### CMake options

| Option | Default | Description |
| --- | --- | --- |
| `DEPTHANYTHINGV2_WITH_ONNX_RUNTIME` | `ON` | Enable ONNX Runtime inference support |
| `DEPTHANYTHINGV2_ONNXRUNTIME_ROOT` | `""` | Path to ONNX Runtime root (`include/` and `lib/`) |
| `DEPTHANYTHINGV2_BUILD_APPS` | `ON` (top-level) / `OFF` (subproject) | Build `depth_anything_v2_app` CLI |
| `DEPTHANYTHINGV2_BUILD_TESTS` | `ON` (top-level) / `OFF` (subproject) | Build GoogleTest unit tests |
| `DEPTHANYTHINGV2_WERROR` | `OFF` | Treat compiler warnings as errors |

## Model export (ahead-of-time)

Nothing is downloaded at C++ runtime. Export a Hugging Face checkpoint to ONNX ahead of
time (downloads from Hugging Face unless `--model-id` points to a local directory):

```bash
pip install torch transformers onnx
# Optional, needed only if passing --test:
# pip install onnxruntime

python3 scripts/export_onnx.py \
  --model-id depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf \
  --output depth_anything_v2_metric_indoor_small.onnx \
  --image-height 518 --image-width 518 --opset 18
```

- The exporter writes `pixel_values` → `predicted_depth` with fixed spatial dimensions
  (`518×518` by default; custom sizes should be multiples of 14 to match the DINOv2 patch
  size) and dynamic batch size.
- Pass `--test` to run a validation pass with ONNX Runtime if installed.
- For the outdoor variant, use `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf`.

## CLI

```bash
./build/apps/depth_anything_v2_app \
  --model depth_anything_v2_metric_indoor_small.onnx \
  --image frame.png \
  --device cpu \
  --out-depth depth.npy
```

Options:

- `--model <path>` (required): path to the exported `.onnx` model.
- `--image <path>` (required): input image path readable by OpenCV.
- `--device <cpu|cuda|tensorrt>` (default: `cpu`): ONNX Runtime execution provider. Throws an
  error if the requested provider is not available in the linked ONNX Runtime build.
- `--process-res <N>` (default: `518`, minimum `14`): square input resolution used only for
  dynamic-spatial ONNX exports.
- `--out-depth <path>` (default: `depth.npy`): output file path.
- `-h`, `--help`: print usage.

The CLI writes a 2D little-endian `float32` (`<f4`) NumPy `.npy` array of shape `(H, W)`
matching the input image dimensions, with metric depth values in metres.

## C++ API

```cpp
#include <depthanythingv2/depth_anything_v2.hpp>

depthanythingv2::Config config;
config.device = "cpu";     // "cpu", "cuda", or "tensorrt"
config.process_res = 518;  // used only for dynamic-spatial ONNX exports

auto model = depthanythingv2::DepthAnythingV2::create(
    "depth_anything_v2_metric_indoor_small.onnx", config);
cv::Mat depth_m = model->estimate_depth(frame_bgr);
```

- `frame_bgr` must be a non-empty `CV_8UC3` BGR `cv::Mat`.
- `estimate_depth()` returns a `CV_32FC1` `cv::Mat` at the input image's resolution containing
  metric depth in metres (non-finite and non-positive values are set to `0.0f`).
- Invalid arguments or configuration throw `std::invalid_argument`; missing ONNX Runtime
  support, unavailable providers, or session/inference failures throw `std::runtime_error`.
- Additional public API in `namespace depthanythingv2`:
  - `compiled_with_onnx_runtime()` — returns whether ONNX Runtime support was compiled in.
  - `DepthAnythingV2::input_width()`, `input_height()`, and `config()`.
  - `make_image_tensor()` and `resize_depth_to_frame()` — standalone preprocessing and
    postprocessing helpers for custom pipelines.

## CMake FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(depthanythingv2_inference
    GIT_REPOSITORY https://github.com/olibartfast/depth-anything-v2-cpp-inference.git
    GIT_TAG main  # pin to a release tag or commit SHA for reproducible builds
)
FetchContent_MakeAvailable(depthanythingv2_inference)

target_link_libraries(your_target PRIVATE depthanythingv2::depth_anything_v2)
```

Pass `-DDEPTHANYTHINGV2_ONNXRUNTIME_ROOT=/path/to/onnxruntime` at configure time or set the
`ONNXRUNTIME_ROOT` environment variable before invoking CMake. The library exports the
namespaced alias target `depthanythingv2::depth_anything_v2`; apps and tests default to
`OFF` when consumed as a subproject.

## License

The original code and documentation in this repository are released under the MIT License
in [`LICENSE`](LICENSE). This does not change the terms of upstream Depth Anything V2 code or
pretrained model weights, and no weights are bundled in this repository.

Depth Anything V2 Small metric checkpoints
([Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf),
[Outdoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf))
are released under Apache-2.0 per their upstream model cards; Base and Large checkpoints
carry different upstream terms (CC-BY-NC-4.0). Review upstream model cards before
redistribution.
