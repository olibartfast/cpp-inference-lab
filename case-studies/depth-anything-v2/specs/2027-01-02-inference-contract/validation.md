# Depth Anything V2 Metric contract validation

Date: 2027-01-02. Current lab source revision: `6a90b4a`.

## Current checks run

| Check | Command from the case-study directory | Result |
| --- | --- | --- |
| Configure helper-only build | `cmake -S . -B /tmp/da2-spec-2027-01-02 -G Ninja -DCMAKE_BUILD_TYPE=Release -DDEPTHANYTHINGV2_WITH_ONNX_RUNTIME=OFF -DDEPTHANYTHINGV2_WERROR=ON -DDEPTHANYTHINGV2_BUILD_APPS=OFF` | PASS; GCC 15.2, OpenCV 4.10.0, no ONNX Runtime download |
| Build | `cmake --build /tmp/da2-spec-2027-01-02 -j2` | PASS |
| CTest | `ctest --test-dir /tmp/da2-spec-2027-01-02 --output-on-failure` | PASS; 1/1 target |
| Direct unit binary | `/tmp/da2-spec-2027-01-02/tests/depth_anything_v2_tests` | PASS; 5/5 GoogleTest cases across preprocessing, postprocessing, config, and compiled-backend reporting |

These are model-free helper and configuration checks. They do not execute an ONNX or TensorRT
model.

## Historical evidence

The original task is marked verified as T6 in [FoundationFlow's active wave record](../../../foundation-flow/specs/waves/current.md). Its broader historical evidence is in [FoundationFlow's TensorRT depth backend validation](../../../foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md).
It records a DA V2 Metric Indoor Small ONNX SHA-256, native TensorRT 11.2.1.2 build on an RTX A6000,
and Python CPU ONNX Runtime comparisons. In that run, two 1280×720 demo frames had max absolute
depth differences of 0.008428 m and 0.006940 m. The existing [comparison JSON](../../../foundation-flow/evidence/depth_runtime/trt_backends/trt_da2/da2_check2.json)
records the second frame. Earlier CPU ONNX Runtime evidence for a 320×180 image reports max
absolute difference `1.36e-5 m` in [FoundationFlow's runtime evaluation](../../../foundation-flow/specs/2026-12-28-runtime-evaluation/validation.md).
These records apply to their stated source and assets and were not rerun by this contract pass.

## Pending checks and unknowns

- Pin the Hugging Face model revision and identify a checked-in or otherwise reproducible input
  image. The C++ repository does not track model weights or ONNX files.
- Re-run a real-model CPU ONNX Runtime parity check on the current case-study commit and record
  source/checkpoint/export hashes, providers, compared stages, and a predeclared tolerance.
- Re-run TensorRT engine build and parity only on the stated TensorRT/CUDA/GPU target if that
  backend is part of an acceptance claim.
- Dataset accuracy and performance evaluation are not part of this packet and remain unclaimed.
