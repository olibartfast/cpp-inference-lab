# FoundationStereo C++ Inference

C++20 ONNX Runtime inference wrapper for
[NVlabs/FoundationStereo](https://github.com/NVlabs/FoundationStereo) (`23-51-11` ViT-L stereo
checkpoint), exposing a small reusable CMake library plus a CLI.

The library accepts rectified left/right BGR images and a fixed-shape FoundationStereo ONNX
model (`left`, `right` → `disp`), converts disparity in pixels to metric depth
(`depth = fx_model * baseline_m / disparity`) and returns a `CV_32FC1` depth map at the left
frame resolution.

**FoundationStereo is stereo only** and requires rectified/undistorted left/right images plus a
positive baseline. Model weights and exported ONNX files are not bundled; the upstream
FoundationStereo code and `23-51-11` checkpoint are under NVIDIA's non-commercial license.

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONSTEREO_WERROR=ON \
  -DFOUNDATIONSTEREO_ONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
ctest --test-dir build --output-on-failure
```

`FOUNDATIONSTEREO_ONNXRUNTIME_ROOT` must contain `include/onnxruntime_cxx_api.h` and
`lib/libonnxruntime.so*` (or pass `ONNXRUNTIME_ROOT` through the environment). To compile only
the preprocessing/postprocessing helpers without ONNX Runtime use
`-DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF`; runtime model loading then throws a clear error.
On Linux, `--device cpu|cuda|tensorrt` selects the ONNX Runtime execution provider if present.

## Model export (offline, GPU)

1. Clone `NVlabs/FoundationStereo` and download its `23-51-11` checkpoint
   (`cfg.yaml` + `model_best_bp2.pth`, SHA-256
   `60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1`) into
   `<checkout>/pretrained_models/23-51-11/` following its README.
2. In an environment with PyTorch + CUDA and the FoundationStereo dependencies:

```bash
python scripts/export_onnx.py \
  --foundationstereo /path/to/FoundationStereo \
  --output foundation_stereo.onnx \
  --height 448 --width 672 --valid-iters 16
```

The script applies PyTorch 2.x compatibility patches in memory (trusted `torch.hub` repo and
`torch.load(weights_only=False)` after SHA-256 verification) and exports a fixed-spatial-shape
ONNX graph with `left`/`right` float32 RGB inputs in `[0, 255]` and `disp` output in pixels.

## CLI

```bash
./build/apps/foundation_stereo_app \
  --model foundation_stereo.onnx \
  --left left.png --right right.png \
  --intrinsics K.txt --baseline-m 0.063 \
  --device cuda --out-depth depth.npy
```

`K.txt` is a 3×3 pinhole intrinsics matrix; only `fx` is needed for stereo depth. The CLI writes
a float32 `.npy` depth map in metres.

## C++ API

```cpp
#include <foundationstereo/foundation_stereo.hpp>

foundationstereo::Config config;
config.device = "cuda";
config.baseline_m = 0.063F;
config.min_disparity = 0.5F;
auto stereo = foundationstereo::FoundationStereo::create("foundation_stereo.onnx", config);
cv::Mat depth_m = stereo->estimate_depth(left_bgr, right_bgr, /*focal_x_px=*/754.668F);
```

`depth_from_disparity()` and `make_image_tensor()` are public helpers for custom pipelines and
unit tests. The model output is sanitized so non-finite or non-positive depths become `0`.

## CMake FetchContent

`src/CMakeLists.txt` exports the alias target `foundationstereo::foundation_stereo`; the
top-level app/tests options default OFF when consumed as a subproject. Example:

```cmake
include(FetchContent)
FetchContent_Declare(foundationstereo_inference
    GIT_REPOSITORY https://github.com/olibartfast/foundation-stereo-cpp-inference.git
    GIT_TAG main
)
set(FOUNDATIONSTEREO_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(FOUNDATIONSTEREO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(FOUNDATIONSTEREO_ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}" CACHE PATH "" FORCE)
FetchContent_MakeAvailable(foundationstereo_inference)
target_link_libraries(your_target PRIVATE foundationstereo::foundation_stereo)
```

## Scope

This repository provides ONNX Runtime execution only (no TensorRT engine builder). It was
validated against the official `23-51-11` checkpoint exported at 448×672 with the FoundationFlow
runtime contract; see FoundationFlow's `docs/depth-frontends.md` and evidence. No weights or
generated media are stored in Git.

## License

The original C++ code and documentation in this repository are released under the MIT License
in [`LICENSE`](LICENSE). This does not change the terms of upstream NVlabs/FoundationStereo code
or its `23-51-11` checkpoint, which are under NVIDIA's non-commercial license; no weights are
bundled in this repository.
