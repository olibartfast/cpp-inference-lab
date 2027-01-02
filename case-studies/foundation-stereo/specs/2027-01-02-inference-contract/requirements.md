# FoundationStereo C++ inference contract

Date: 2027-01-02

## Scope and provenance

This specification captures the local stereo disparity and metric-depth wrapper contract at lab
source commit `6a90b4a`. It targets the official NVlabs FoundationStereo ViT-L `23-51-11`
checkpoint. The checkpoint files are `cfg.yaml` and `model_best_bp2.pth`; the recorded checkpoint
SHA-256 is `60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1`. The upstream Git
revision is not pinned in this checkout; its
[repository](https://github.com/NVlabs/FoundationStereo) is used by the exporter at runtime.

The original model-specific engine and parity record lives in
[FoundationFlow's TensorRT depth-backend validation](../../../foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md).
That record includes the pure-FP32 ONNX artifact exported at 448×672 with `valid_iters=16`
(SHA-256 `6a4f576cfae3c2fafee1f371c2f46d42d621a412a961c76f95fc3f6cc06ab983`). That GPU run used
an RTX A6000, driver 595.91.07, CUDA 13.3, and TensorRT 11.2.1.2. This citation preserves the
original evidence; this specification pass did not rerun it.

## Contract

| Stage | Contract |
| --- | --- |
| Source pair | Equal-size, rectified/undistorted left and right OpenCV `CV_8UC3` BGR images. Horizontal epipolar lines and lossless input are upstream recommendations. Left is the reference image; never swap pair order |
| Model inputs | Named ONNX float32 inputs `left` and `right`, NCHW `[1,3,H,W]`; matching shapes. Default exported spatial size is height 448, width 672. Resize each image directly to the exported fixed dimensions with linear interpolation, convert BGR→RGB, and preserve pixel scale `[0,255]`; no ImageNet normalization |
| Export graph | One disparity output named `disp`, float32, values in pixel units at model resolution. `valid_iters` is baked into the export. Default export uses upstream mixed precision; `--fp32` disables autocast and checkpoint mixed precision for native TensorRT |
| Disparity API | `estimate_disparity(left,right)` returns a float32 single-channel disparity map at output/model spatial resolution |
| Metric depth | `fx_model = fx_input_px × model_width / input_width`; valid positive disparities strictly greater than `min_disparity` produce `z_m = fx_model × baseline_m / disparity_px`. Non-finite or too-small disparity and invalid/non-positive depth become `0`. The depth map is bilinearly resized to the left image dimensions |
| Calibration | Positive finite baseline in metres and positive finite horizontal focal length in pixels at the original input image resolution. Intrinsics file contains a row-major 3×3 matrix; only `fx` is used |
| ONNX Runtime | Default compiled backend; supports `cpu`, `cuda`, or ONNX Runtime `tensorrt` provider selection. An unavailable requested provider errors rather than falling back |
| Native TensorRT | Mutually exclusive with ONNX Runtime. TensorRT 11.2.1.2/CUDA 13.3 is documented. Uses FP32 strongly typed graph, fixed spatial inputs, batch 1, and 16 GiB builder workspace. Builds/caches an engine from `.onnx` or loads `.engine`, `.trt`, or `.plan`; always executes on GPU device 0 |

The wrapper does not implement upstream hierarchical inference (`hiera=1`) or `--scale`
preprocessing. Model resolution, `valid_iters`, upstream source revision, exact CMake/compiler
environment for the historical run, and disparity parity tolerances for all providers remain
unresolved beyond the cited artifact and machine.

## Requirements and acceptance checks

| ID | Requirement | Acceptance check |
| --- | --- | --- |
| R1 | Validate the pinned stereo graph contract | Confirm ONNX input names/types/shapes and output name/type/spatial shape for the exact checkpoint/export hash; require matched left/right shapes and fixed model dimensions |
| R2 | Preserve image and calibration contract | Model-free tests validate direct resize, BGR→RGB, float `[0,255]` NCHW layout, pair dimension checks, and positive finite baseline/focal inputs |
| R3 | Preserve disparity-to-depth math | Model-free tests verify `fx_model` scaling, `fx×baseline/disparity`, threshold boundary, and invalid-value sanitization in metres |
| R4 | Establish export/backend compatibility | For the exact ONNX hash, record mixed-precision ORT result and FP32 export/TensorRT build separately; do not imply mixed graph works in strongly typed TRT |
| R5 | Establish numerical parity with a pinned pair | Compare C++ and Python ORT on the same ONNX and rectified pair, record image dimensions/calibration, disparity and depth errors, and a predeclared numeric tolerance |
| R6 | Keep hardware/performance claims scoped | Any result states provider/backend, GPU, precision, model shape, warm-up/repetitions, statistic, and engine build timing separately |

## Out of scope

This wrapper is stereo-only and does not rectify images, infer camera calibration, or measure
dataset accuracy. A parity result for one checkpoint/export/pair does not establish accuracy on
other cameras or scenes.
