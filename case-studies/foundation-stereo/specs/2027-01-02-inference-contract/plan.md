# FoundationStereo inference contract plan

## Work items

1. **Freeze the wrapper contract.** Review `README.md`, the public header, preprocessing and
   postprocessing in `src/foundation_stereo.cpp`, and the CLI calibration path. Record source and
   output tensors, image ordering and color conversion, units, resize behavior, and backend limits
   in `requirements.md`.
2. **Trace existing model evidence.** Link the historical FoundationStereo engine/parity record
   in `case-studies/foundation-flow/specs/2026-12-29-tensorrt-depth-backends/validation.md`.
   Preserve the recorded ONNX/checkpoint hashes, hardware, precision, and tolerance with that
   evidence. Do not copy its result as validation of this lab commit or the later FetchContent pin.
3. **Run the supported model-free CPU check.** Configure with ONNX Runtime and native TensorRT
   disabled, apps disabled, and warnings as errors. Build and run the existing unit suite from a
   temporary build directory. This checks helper behavior and the no-backend compilation path.
4. **Keep unresolved checks explicit.** Pin the exact upstream FoundationStereo source revision,
   verify the graph and export provenance, and run current ONNX Runtime and native TensorRT
   parity on a pinned pair before making broader correctness or performance claims.

## Validation commands

Run from `case-studies/foundation-stereo/`.

```bash
cmake -S . -B /tmp/fs-spec-2027-01-02 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONSTEREO_WITH_ONNX_RUNTIME=OFF \
  -DFOUNDATIONSTEREO_USE_TENSORRT=OFF \
  -DFOUNDATIONSTEREO_WERROR=ON \
  -DFOUNDATIONSTEREO_BUILD_APPS=OFF
cmake --build /tmp/fs-spec-2027-01-02 --parallel 2
ctest --test-dir /tmp/fs-spec-2027-01-02 --output-on-failure
```

This is the helper-only CI configuration. It does not load a model or demonstrate model parity.
