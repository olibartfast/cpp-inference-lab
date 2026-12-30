# FoundationStereo C++ Inference

C++20 inference wrapper (ONNX Runtime or native TensorRT 11) for
[NVlabs/FoundationStereo][upstream-repo] ([`23-51-11`][upstream-weights] ViT-L stereo
checkpoint), exposing a small reusable CMake library plus a CLI.

From the lab root, enter this project before running its commands with `cd case-studies/foundation-stereo`.

The library accepts rectified left/right `CV_8UC3` BGR images of equal size and a
fixed-spatial-shape FoundationStereo ONNX model (`left`, `right` → `disp`), converts
model-resolution disparity in pixels to metric depth
(`depth = fx_model * baseline_m / disparity`, where `fx_model = fx * model_width / image_width`),
and returns a `CV_32FC1` depth map in metres at the left frame resolution.

**FoundationStereo is stereo only** and requires rectified/undistorted left/right images plus a
positive baseline. The left image is the reference view; do **not** swap left and right. Upstream
recommends lossless images (e.g. PNG) with horizontal epipolar lines. Model weights and exported
ONNX files are not bundled; upstream FoundationStereo code and the `23-51-11` checkpoint are under
[NVIDIA's non-commercial license][upstream-license].

## Inference contract (matches upstream ONNX/TRT README)

The preprocessing matches [upstream's ONNX/TRT README][upstream-onnx-trt]
([`scripts/run_demo_tensorrt.py`][upstream-run-demo-trt]): both images are resized directly
(without padding) to the exported fixed `(width, height)` with linear interpolation, converted
BGR→RGB, and passed as float32 NCHW tensors in `[0, 255]` with no ImageNet normalization. The
single output `disp` is disparity in pixels at the model resolution.

The C++ runtime executes one fixed-shape forward pass equivalent to upstream
`test_mode=True`, `hiera=0`, with `valid_iters` baked into the exported ONNX graph. Upstream's
hierarchical inference ([`run_demo.py`][upstream-run-demo] `--hiera 1`) and `--scale`
preprocessing are not implemented by this wrapper; choose the export/image resolution accordingly.
The ONNX Runtime build's `--device tensorrt` selects ONNX Runtime's TensorRT execution provider on
the ONNX graph; the optional native TensorRT 11 build (below) builds and caches its own engine
instead. Validated against the official [`23-51-11`][upstream-weights] checkpoint exported at
448×672.

## Build

Prerequisites:

- Linux with a C++20 compiler (GCC or Clang)
- [CMake][cmake] >= 3.21 (and [Ninja][ninja] if using `-G Ninja`)
- [OpenCV][opencv] (`core`, `imgproc`, `imgcodecs`)
- [ONNX Runtime C++ SDK][onnxruntime-releases] (`include/onnxruntime_cxx_api.h` and
  `lib/libonnxruntime.so`) when `FOUNDATIONSTEREO_WITH_ONNX_RUNTIME=ON` (default); use the GPU
  package for `cuda`/`tensorrt`
- [TensorRT][tensorrt] 11.2.1.2 with the CUDA 13.3 toolkit when
  `FOUNDATIONSTEREO_USE_TENSORRT=ON` (Linux x86_64 with an NVIDIA GPU; pre-staged via
  `FOUNDATIONSTEREO_TENSORRT_ROOTDIR` or the `TENSORRT_ROOTDIR` environment variable, otherwise
  downloaded at configure time)
- [GoogleTest][googletest] (optional; fetched via CMake `FetchContent` if not installed locally
  when `FOUNDATIONSTEREO_BUILD_TESTS=ON`)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONSTEREO_WERROR=ON \
  -DFOUNDATIONSTEREO_ONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
ctest --test-dir build --output-on-failure
```

`FOUNDATIONSTEREO_ONNXRUNTIME_ROOT` can also be supplied via the `FOUNDATIONSTEREO_ONNXRUNTIME_ROOT`
or `ONNXRUNTIME_ROOT` environment variables (standard `/usr` and `/usr/local` prefixes are searched
automatically). To compile only the preprocessing/postprocessing helpers without ONNX Runtime, pass
`-DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF` (and `-DFOUNDATIONSTEREO_USE_TENSORRT=OFF`); runtime
model loading then throws a clear error and `compiled_with_onnx_runtime()` returns `false`.

### Native TensorRT backend (optional)

Set `-DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF -DFOUNDATIONSTEREO_USE_TENSORRT=ON` to build the
same library and CLI on TensorRT 11 instead of ONNX Runtime (enable exactly one backend):

```bash
cmake -S . -B build-trt -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF \
  -DFOUNDATIONSTEREO_USE_TENSORRT=ON \
  -DFOUNDATIONSTEREO_TENSORRT_ROOTDIR=/path/to/TensorRT-11.2.1.2
cmake --build build-trt
ctest --test-dir build-trt --output-on-failure
```

- The TensorRT backend is FP32 strongly typed (engine precision follows the ONNX graph).
  TensorRT 11 on Ampere has no kernel for the FP16 Conv3D in the upstream autocast export, so
  export the ONNX with `--fp32` (below) for this backend; `.engine`/`.trt`/`.plan` files must
  also use float32 I/O. The feature/correlation volume subgraphs need a larger workspace, so the
  builder allows up to 16 GiB. Requires the ONNX input spatial dimensions to be fixed (the
  default 448×672 export); a dynamic batch axis (the default exporter output) is profiled to
  batch 1.
- Passing a `.onnx` model builds an engine the first time and caches it next to the model as
  `<model-stem>.engine` (the `.onnx` extension replaced by `.engine`); subsequent loads
  deserialize the cache. `.engine`, `.trt`, and `.plan` paths
  load a pre-built engine directly.
- `Config.device` / `--device` are ignored by the TensorRT build, which always executes on the
  GPU (`device 0`); use the ONNX Runtime build for CPU/CUDA-provider selection. The CUDA runtime
  and TensorRT libraries must be resolvable at runtime (the build sets the TensorRT rpath; CUDA
  libraries may need `LD_LIBRARY_PATH`).
- `FOUNDATIONSTEREO_TENSORRT_ROOTDIR` must contain `include/NvInfer.h`, `lib/libnvinfer.so`, and
  `lib/libnvonnxparser.so`; when omitted, CMake downloads the pinned TensorRT 11.2.1.2 CUDA 13.3
  archive into the build directory.

## Model export (PyTorch + CUDA)

1. Clone [NVlabs/FoundationStereo][upstream-repo] and download its [`23-51-11`][upstream-weights]
   checkpoint (`cfg.yaml` + `model_best_bp2.pth`, SHA-256
   `60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1`) into
   `<checkout>/pretrained_models/23-51-11/` following its
   [Model Weights instructions][upstream-weights].
2. In an environment with [PyTorch][pytorch] + CUDA and the FoundationStereo dependencies (matching
   [upstream's ONNX/TRT inference section][upstream-onnx-trt]; a cold `torch.hub` cache requires
   network access on the first run):

```bash
python scripts/export_onnx.py \
  --foundationstereo /path/to/FoundationStereo \
  --output foundation_stereo.onnx \
  --height 448 --width 672 --valid-iters 20
```

The defaults in [`scripts/export_onnx.py`](scripts/export_onnx.py) mirror the
[upstream README ONNX command][upstream-onnx-trt]
(`XFORMERS_DISABLED=1 python scripts/make_onnx.py ... --height 448 --width 672 --valid_iters 20`,
opset 16): `--valid-iters` defaults to 20, `XFORMERS_DISABLED=1` is set by the script, and the
`valid_iters` value is baked into the graph. (Upstream [`make_onnx.py`][upstream-make-onnx]'s
argparse default is 16; pass `--valid-iters 16` if you want that value.) `--ckpt-dir`/`--ckpt_dir`
accepts either the checkpoint directory (`cfg.yaml` + `model_best_bp2.pth`) or the checkpoint file
path; `--output`/`--save-path`/`--save_path` are aliases. Pass `--skip-sha-check` if exporting a
checkpoint other than `23-51-11`.

The script applies PyTorch 2.x compatibility patches in memory (`trust_repo=True` for
`torch.hub.load` and `torch.load(..., weights_only=False)` after SHA-256 verification), uses the
legacy TorchScript exporter when available (`dynamo=False`), and exports a fixed-spatial-shape
ONNX graph (with dynamic batch axis) taking `left`/`right` float32 RGB inputs in `[0, 255]` and
producing `disp` in pixels.

By default the export matches upstream and wraps the traced forward pass in
`torch.amp.autocast` with the checkpoint config's `mixed_precision: true`, so the ONNX graph is
mixed FP16/FP32 (fine for ONNX Runtime). For the native TensorRT 11 backend, pass `--fp32`:

```bash
python scripts/export_onnx.py \
  --foundationstereo /path/to/FoundationStereo \
  --output foundation_stereo_fp32.onnx \
  --height 448 --width 672 --valid-iters 16 --fp32
```

`--fp32` disables both the outer autocast and `cfg.mixed_precision`, producing a pure FP32
graph. TensorRT 11's strongly typed builder then builds an FP32 engine (the mixed graph contains
an FP16 Conv3D that TensorRT 11 could not instantiate on the tested A6000).

## CLI

Source: [`apps/foundation_stereo_app.cpp`](apps/foundation_stereo_app.cpp).

```bash
./build/apps/foundation_stereo_app \
  --model foundation_stereo.onnx \
  --left left.png --right right.png \
  --intrinsics K.txt --baseline-m 0.063 \
  --device cuda --out-depth depth.npy
```

- `--model`: path to the exported `.onnx` stereo model, or to a `.engine`/`.trt`/`.plan` engine
  in the native TensorRT build.
- `--intrinsics`: text file containing 9 whitespace-separated floats for the row-major 3×3 pinhole
  intrinsics matrix `K`; only the first entry (`fx`, in pixels at the input image resolution) is
  used.
- `--baseline-m`: required positive stereo baseline in metres.
- `--min-disparity`: disparities at or below this threshold (in pixels at model resolution) are
  masked to `0.0` (default: `0.5`).
- `--device`: ONNX Runtime execution provider: `cpu` (default), `cuda`, or `tensorrt` (FP32,
  `device_id = 0`). Requesting an unavailable provider throws an error listing available providers
  rather than falling back to CPU. Ignored by the native TensorRT build, which always runs on the
  GPU.
- `--out-depth`: output path (default: `depth.npy`). Writes a float32 `.npy` depth map in metres
  with shape `(H, W)` matching the left image; masked or invalid pixels are `0.0`.

## C++ API

Header: [`include/foundationstereo/foundation_stereo.hpp`](include/foundationstereo/foundation_stereo.hpp).

```cpp
#include <foundationstereo/foundation_stereo.hpp>

foundationstereo::Config config;
config.device = "cuda";
config.baseline_m = 0.063F;  // required (> 0)
config.min_disparity = 0.5F; // pixels at model resolution
auto stereo = foundationstereo::FoundationStereo::create("foundation_stereo.onnx", config);

// Metric depth in metres at left_bgr resolution (focal_x_px is at left_bgr resolution).
cv::Mat depth_m = stereo->estimate_depth(left_bgr, right_bgr, /*focal_x_px=*/754.668F);

// Or raw disparity in pixels at the model's fixed resolution (input_width() x input_height()).
cv::Mat disp_px = stereo->estimate_disparity(left_bgr, right_bgr);
```

- `left_bgr` and `right_bgr` must be non-empty `CV_8UC3` BGR images of identical size.
- `estimate_depth()` rescales `focal_x_px` from `left_bgr.cols` to `input_width()` internally,
  resizes the depth map back to `left_bgr.size()`, and sets disparities `<= min_disparity` as well
  as non-finite or non-positive values to `0.0`.
- Public helpers: `make_image_tensor()`, `depth_from_disparity()` (expects `focal_px` already at
  the disparity map's resolution), and `compiled_with_onnx_runtime()` /
  `compiled_with_tensorrt()`.

## CMake FetchContent

[`src/CMakeLists.txt`](src/CMakeLists.txt) exports the alias target
`foundationstereo::foundation_stereo`. `FOUNDATIONSTEREO_BUILD_APPS` and
`FOUNDATIONSTEREO_BUILD_TESTS` default to `OFF` when consumed as a subproject. Pin `GIT_TAG` to a
commit SHA or tag for reproducible builds:

```cmake
include(FetchContent)
FetchContent_Declare(foundationstereo_inference
    GIT_REPOSITORY https://github.com/olibartfast/cpp-inference-lab.git
    GIT_TAG main  # replace with an immutable tag or commit SHA for reproducible builds
    SOURCE_SUBDIR case-studies/foundation-stereo
)
# Optional if ONNXRUNTIME_ROOT is set in the environment or installed under /usr or /usr/local:
set(FOUNDATIONSTEREO_ONNXRUNTIME_ROOT "/path/to/onnxruntime" CACHE PATH "")
# Or build the native TensorRT backend instead (mutually exclusive with ONNX Runtime):
# set(FOUNDATIONSTEREO_USE_TENSORRT ON CACHE BOOL "")
# set(FOUNDATIONSTEREO_TENSORRT_ROOTDIR "/path/to/TensorRT-11.2.1.2" CACHE PATH "")
FetchContent_MakeAvailable(foundationstereo_inference)
target_link_libraries(your_target PRIVATE foundationstereo::foundation_stereo)
```

## License

The original code and documentation in this repository are released under the MIT License in
[`LICENSE`](LICENSE). This does not change the terms of upstream
[NVlabs/FoundationStereo][upstream-repo] code or its `23-51-11` checkpoint, which are under
[NVIDIA's non-commercial license][upstream-license]; no weights or generated media are stored in
this repository.

[cmake]: https://cmake.org/
[googletest]: https://github.com/google/googletest
[ninja]: https://ninja-build.org/
[onnxruntime]: https://onnxruntime.ai/
[onnxruntime-releases]: https://github.com/microsoft/onnxruntime/releases
[opencv]: https://opencv.org/
[pytorch]: https://pytorch.org/
[tensorrt]: https://developer.nvidia.com/tensorrt
[upstream-license]: https://github.com/NVlabs/FoundationStereo/blob/master/LICENSE
[upstream-make-onnx]: https://github.com/NVlabs/FoundationStereo/blob/master/scripts/make_onnx.py
[upstream-onnx-trt]: https://github.com/NVlabs/FoundationStereo#onnxtensorrttrt-inference
[upstream-repo]: https://github.com/NVlabs/FoundationStereo
[upstream-run-demo]: https://github.com/NVlabs/FoundationStereo/blob/master/scripts/run_demo.py
[upstream-run-demo-trt]: https://github.com/NVlabs/FoundationStereo/blob/master/scripts/run_demo_tensorrt.py
[upstream-weights]: https://github.com/NVlabs/FoundationStereo#model-weights
