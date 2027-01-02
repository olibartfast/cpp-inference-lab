# EdgeCrafter inference contract validation

Date: 2027-01-02. Current lab source revision: `6a90b4a`.

## Current checks run

| Check | Command from `case-studies/edgecrafter/` | Result |
| --- | --- | --- |
| ONNX Runtime CPU build | `cmake -S . -B /tmp/edgecrafter-spec-6a90b4a -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/edgecrafter-spec-6a90b4a --parallel 2` | PASS; GCC 15.2, ONNX Runtime 1.21.0, OpenCV 4.10.0. Build only |

The build check used the stated lab source revision. The source project has no automated test
target, so no C++ tests ran. It does not load a model or verify an export.

## Existing evidence status

There is no pinned ONNX/checkpoint pair or recorded PyTorch-to-C++ parity result in this case
study. Checked-in image/output examples are not treated as correctness evidence. No TensorRT engine
build or inference result is claimed by this validation.

## Pending checks and unknowns

- Pin the upstream source/config/checkpoint revision and hash for each task export.
- Inspect the pinned ONNX metadata and compare preprocessing, boxes, masks, and keypoint values
  against the upstream path on pinned images.
- Add model-free coverage for the decoder/preprocessing contract, then rerun the model-specific
  C++ tests.
- TensorRT version, engine precision, target GPU, and backend parity remain pending. Dataset
  accuracy and performance are unmeasured.
