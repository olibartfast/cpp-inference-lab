# Depth Anything V2 C++ Inference

C++20 ONNX Runtime inference wrapper and CLI for **Depth Anything V2 Metric** models
(`Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf`), with a reusable CMake library target.

The library implements the ONNX contract used by FoundationFlow and neuriplo-tasks:
- Input `pixel_values`: `[1, 3, H, W]` float32, direct resize (no aspect preservation),
  BGR→RGB, `[0, 1]` scaling + ImageNet normalization.
- Output `predicted_depth`: `[1, H, W]` metric depth in **metres** (already metric; no
  additional scale factor).
- Postprocessing: cubic resize to the original image size and sanitization of
  non-finite/non-positive values to zero.

Model weights and exported ONNX files are not bundled. DA V2 Small metric checkpoints are
Apache-2.0; review upstream model cards before redistribution.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDEPTHANYTHINGV2_WERROR=ON \
  -DDEPTHANYTHINGV2_ONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
ctest --test-dir build --output-on-failure
```

`DEPTHANYTHINGV2_ONNXRUNTIME_ROOT` must contain `include/onnxruntime_cxx_api.h` and
`lib/libonnxruntime.so*` (or set `ONNXRUNTIME_ROOT`). For helpers/tests only, configure with
`-DDEPTHANYTHINGV2_WITH_ONNX_RUNTIME=OFF`; runtime model creation then reports a clear error.
`--device cpu|cuda|tensorrt` selects the ONNX Runtime execution provider if available.

## Model export (offline)

```bash
pip install torch transformers onnx
python scripts/export_onnx.py \
  --model-id depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf \
  --output depth_anything_v2_metric_indoor_small.onnx \
  --image-height 518 --image-width 518 --opset 18
```

The exporter produces `pixel_values` → `predicted_depth` with fixed spatial dimensions
`518×518` and dynamic batch. `--test` validates the graph with ONNX Runtime if installed.
Use `Depth-Anything-V2-Metric-Outdoor-Small-hf` for the outdoor variant.

## CLI

```bash
./build/apps/depth_anything_v2_app \
  --model depth_anything_v2_metric_indoor_small.onnx \
  --image frame.png --device cuda --out-depth depth.npy
```

The CLI writes a float32 `.npy` metric depth map in metres. For dynamic-spatial ONNX exports,
pass `--process-res 518`.

## C++ API

```cpp
#include <depthanythingv2/depth_anything_v2.hpp>

depthanythingv2::Config config;
config.device = "cuda";
config.process_res = 518;  // used only for dynamic-spatial ONNX exports
auto model = depthanythingv2::DepthAnythingV2::create("depth_anything_v2_metric_indoor_small.onnx", config);
cv::Mat depth_m = model->estimate_depth(frame_bgr);
```

`make_image_tensor()` and `resize_depth_to_frame()` are public helpers for custom pipelines.

## CMake FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(depthanythingv2_inference
    GIT_REPOSITORY https://github.com/olibartfast/depth-anything-v2-cpp-inference.git
    GIT_TAG main
)
set(DEPTHANYTHINGV2_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(DEPTHANYTHINGV2_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(DEPTHANYTHINGV2_ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}" CACHE PATH "" FORCE)
FetchContent_MakeAvailable(depthanythingv2_inference)
target_link_libraries(your_target PRIVATE depthanythingv2::depth_anything_v2)
```

The library exports the namespaced alias target `depthanythingv2::depth_anything_v2`;
apps/tests default OFF when consumed as a subproject. This repo intentionally contains only
the DA V2 metric frontend, separate from the DA3 repository.

## License

The original C++ code and documentation in this repository are released under the MIT License
in [`LICENSE`](LICENSE). This does not change the terms of upstream Depth Anything V2 code or
pretrained model weights; DA V2 Small metric checkpoints are Apache-2.0 per their upstream
model cards, and no weights are bundled in this repository.
