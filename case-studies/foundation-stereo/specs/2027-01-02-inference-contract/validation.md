# FoundationStereo inference contract validation

## Current lab checkout

- **Source revision:** lab commit `6a90b4a` (2027-01-02).
- **Environment:** Linux x86_64, GCC 15.2.0, CMake/Ninja, OpenCV 4.10.0, local GoogleTest.
- **Configuration:** helper-only Release build with `FOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF`,
  `FOUNDATIONSTEREO_USE_TENSORRT=OFF`, `FOUNDATIONSTEREO_WERROR=ON`, and apps disabled.
- **Commands:** the three configure, build, and CTest commands in `plan.md`, using
  `/tmp/fs-spec-2027-01-02`.
- **Result:** PASS. Configure succeeded, all four build steps succeeded, and CTest passed
  `FoundationStereoTests` (1/1 CTest target; five GoogleTest cases).
- **Scope:** this verifies the helper-only build and current unit tests. No ONNX model, checkpoint,
  stereo pair, ONNX Runtime provider, or TensorRT engine was used.

## Historical model evidence

The original GPU validation is recorded in
[`foundation-flow` TensorRT depth backend validation](../../../foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md).
It used the official ViT-L `23-51-11` checkpoint with SHA-256
`60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1`, exported a pure-FP32
448×672 ONNX graph with `valid_iters=16` and SHA-256
`6a4f576cfae3c2fafee1f371c2f46d42d621a412a961c76f95fc3f6cc06ab983`, and ran TensorRT 11.2.1.2
on an NVIDIA RTX A6000 with CUDA 13.3 and driver 595.91.07. Against the Python ONNX Runtime CPU
reference on a 960×540 rectified pair with 0.063 m baseline and 0.5 px minimum disparity, recorded
depth max absolute difference was 0.01006 m and mean absolute difference was 3.05e-5 m, with zero
non-zero mismatch pixels under the recorded 1.0 m limit. Repeated TensorRT inference had max
absolute difference 0.0. These results belong to that historical source and artifact.

The GPU run used `FETCHCONTENT_SOURCE_DIR_*` overrides. The FoundationStereo FetchContent pin was
updated later to sibling commit `fe39e25`. The historical results do not prove that exact pinned
revision was the tested source.

## Pending

- Pin the exact upstream NVlabs/FoundationStereo source revision used for export. The current
  wrapper's exporter references the upstream repository but this checkout does not record an
  immutable upstream revision.
- Reconfirm tensor names, types, and shapes against the exact checkpoint and exported ONNX hash.
- Run current ONNX Runtime and native TensorRT builds and their model-free test suites on this
  checkout. The current check only compiled the no-backend helper path.
- Repeat pair-level parity on a pinned rectified input for each claimed provider. Record exact
  graph, input pair, calibration, provider, precision, and tolerance before comparison.
- Do not infer dataset accuracy from one pair. Re-run performance only with stated target
  hardware, engine-build separation, warm-up, repetitions, and statistic.
