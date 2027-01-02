# EdgeCrafter inference contract plan

1. Select one detection, segmentation, and pose checkpoint/config from immutable upstream
   revisions; record hashes and package versions.
2. Inspect each ONNX export's tensor names, ranks, dtypes, dimensions, and coordinate units against
   the code's schema checks. Resolve whether output coordinates are original-image or model-space
   values and pin mask/keypoint semantics.
3. Add model-free coverage for preprocessing, score filtering, optional boxes, mask resizing and
   thresholding, and keypoint/pose-box decoding.
4. Compare the three C++ outputs with the matching upstream PyTorch/export path on pinned images;
   compare each stage and name tolerances before the run.
5. Test TensorRT only with an engine built from each pinned export on a stated supported TensorRT
   version and GPU. Record engine precision and provider/runtime separately from ONNX Runtime.

This contract packet does not change model or backend behavior. Current scope gaps remain open.
