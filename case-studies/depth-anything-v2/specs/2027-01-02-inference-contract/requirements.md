# Depth Anything V2 Metric inference contract

Date: 2027-01-02

## Scope and provenance

This specification records the local C++ contract at lab source commit `6a90b4a` for the Hugging Face Depth Anything V2 Metric
Indoor Small and Outdoor Small checkpoints. The selected model IDs are documented in the
[project README](../../README.md). Neither an upstream checkpoint commit nor a specific exported
ONNX revision is pinned by this project. The upstream implementation is
[Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2). Preserve that revision
gap until an export is pinned with its source revision and hashes.

A prior cross-backend integration record compared the indoor-small ONNX artifact (SHA-256
`e994951688ccb2ba6b5a87155bdab2cc7905b01e2d51f46acb29aba56f95c3bd`) against Python ONNX Runtime.
That evidence is historical and is linked in [validation](validation.md). This specification does
not assert the exact sibling source revision used by that run.

## Contract

| Stage | Contract |
| --- | --- |
| Source image | Non-empty OpenCV `CV_8UC3`, BGR, original dimensions `H0 × W0` |
| Model input | ONNX tensor `pixel_values`, float32 NCHW `[1, 3, H, W]`; batch may be dynamic. Resize directly to `W × H` without aspect-ratio preservation, convert BGR to RGB, scale to `[0,1]`, then apply ImageNet normalization with means `[0.485, 0.456, 0.406]` and standard deviations `[0.229, 0.224, 0.225]` |
| Export shape | Export defaults to fixed `H=W=518` with dynamic batch. Custom dimensions should be multiples of 14. `process_res` applies only when the ONNX graph has dynamic spatial dimensions |
| Model output | ONNX tensor `predicted_depth`, float32 metric depth in metres at model resolution. No scale factor is applied |
| C++ postprocessing | Resize to original image dimensions with cubic interpolation. Set non-finite and non-positive values to zero. API returns `CV_32FC1`; CLI writes little-endian float32 NumPy shape `(H0,W0)` |
| ONNX Runtime | Compile-time choice. `cpu` is default. `cuda` and `tensorrt` are ONNX Runtime execution providers and require a compatible GPU build/runtime. Requested unavailable providers error instead of falling back |
| Native TensorRT | Mutually exclusive with ONNX Runtime. TensorRT 11.2.1.2 with CUDA 13.3 is documented. Strongly typed FP32 follows graph precision, requires fixed spatial dimensions, profiles dynamic batch to one, and has a 4 GiB workspace. `.onnx` builds/caches `<stem>.engine`; prebuilt `.engine`, `.trt`, and `.plan` load directly. Always runs on GPU device 0 |

The public API and implementation are documented in the [header](../../include/depthanythingv2/depth_anything_v2.hpp)
and [runtime source](../../src/depth_anything_v2.cpp). The framework checkpoint license is documented in its Hugging Face model card. Model weights and
exported ONNX files are not tracked here. Exact checkpoint revision, export environment/package
versions, preprocessing parity against a pinned upstream call, and hardware-specific support beyond
the documented TensorRT target remain unknown.

## Requirements and acceptance checks

| ID | Requirement | Acceptance check |
| --- | --- | --- |
| R1 | Validate exported model tensor metadata before inference | A pinned ONNX export has `pixel_values` float32 rank 4 with 3 channels and a `predicted_depth` float32 output of the documented spatial form |
| R2 | Preserve image preprocessing contract | Model-free tests verify direct resize, channel order, scaling, and each normalization constant against an independent small image fixture |
| R3 | Preserve metric depth postprocessing | Model-free tests verify cubic resize and sanitization of NaN, infinity, zero, and negative values |
| R4 | Keep backend behavior explicit | Tests confirm ONNX Runtime and native TensorRT are mutually exclusive and unavailable providers fail clearly |
| R5 | Establish numerical parity only against a pinned reference | Compare C++ and Python ONNX Runtime on the same ONNX, original checkpoint provenance, input image, CPU/GPU provider, and declared metre tolerance before claiming parity |
| R6 | Keep performance evidence scoped | Any latency result names hardware, backend, input shape, warm-up, repeat count, and statistic; model load and engine build are separate from steady inference |

## Out of scope

This specification does not claim dataset accuracy or a universal metric-depth accuracy threshold.
TensorRT parity and timing records already in FoundationFlow remain historical evidence, not proof
for a different export, backend build, or commit.
