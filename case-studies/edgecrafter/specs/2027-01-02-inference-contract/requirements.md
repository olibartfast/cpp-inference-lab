# EdgeCrafter dense-prediction inference contract

Date: 2027-01-02

## Scope and provenance

This case study wraps released EdgeCrafter ONNX exports for COCO object detection, instance
segmentation, and human pose estimation. The upstream project is
[Intellindust-AI-Lab/EdgeCrafter](https://github.com/Intellindust-AI-Lab/EdgeCrafter). Export scripts
select named released checkpoints and configs, but neither an immutable upstream source revision
nor checkpoint hash is pinned in this checkout. `models/` files are generated/user assets and are
not part of the tracked source contract.

## Contract

| Stage | Contract |
| --- | --- |
| Source image | OpenCV BGR image with original width and height; preprocessing rejects an empty image |
| `images` input | float32 NCHW `[1,3,640,640]` by default. Direct linear resize to square 640×640 (no aspect preservation), BGR→RGB, scale to `[0,1]`, then ImageNet normalization with means `[0.485,0.456,0.406]` and standard deviations `[0.229,0.224,0.225]` |
| `orig_target_sizes` input | int64 `[1,2]`, ordered `[original_width, original_height]`; graph uses it for target-space output sizing/scaling |
| Detection outputs | `labels` int64 `[1,N]`, `scores` float32 `[1,N]`, and optional `boxes` float32 `[1,N,4]` |
| Segmentation outputs | Detection tensors plus float32 `masks` rank 4 `[1,N,Hm,Wm]`; C++ linearly resizes each mask to original image dimensions and applies a strict `> mask_threshold` binarization (default threshold 0) |
| Pose outputs | `labels`, `scores`, and float32 `keypoints` `[1,N,17,2]` or `[1,N,17,3]`. For the 2-coordinate form confidence defaults to 1. C++ sets pose label offset to -1. If `boxes` is absent, it derives a rectangle from points above the keypoint threshold (default 0.3) |
| Selection and drawing | ONNX export performs top-k selection and box scaling. C++ drops results with score `<= 0.5` by default, maps IDs through `data/coco.names`, and renders boxes, labels, masks, or keypoints |
| ONNX Runtime | Default compiled backend; CMake pins/downloads ONNX Runtime 1.21.0. Exported graph is loaded as provided |
| TensorRT | Optional mutually exclusive backend loading an already-built engine. The README documents TensorRT named-tensor APIs and a fixed 1×3×640×640 image/1×2 sizes profile. Exact supported TensorRT/CUDA versions and engine precision are not pinned here |

The upstream checkpoint family and export commit, ONNX opset and hashes, output-coordinate
conventions for every model variant, exact TensorRT version, and end-to-end accuracy criteria remain
unknown or unpinned. The listed tensor shape variants reflect the local README and runtime shape
checks, not a claim that every model-zoo variant was tested.

Contract details are drawn from the [project README](../../README.md), [public inference config](../../src/edgecrafter_inference.hpp), [input/output handling](../../src/edgecrafter_inference.cpp), and [preprocessing helpers](../../src/processing_utils.cpp).

## Requirements and acceptance checks

| ID | Requirement | Acceptance check |
| --- | --- | --- |
| R1 | Pin the upstream source/config/checkpoint that defines each supported export | Record immutable revision and checkpoint hash for one detection, segmentation, and pose model before parity claims |
| R2 | Validate input schema and preprocessing | With model-free fixtures, verify `[1,3,640,640]`, RGB order, `[0,1]` scaling, ImageNet normalization, and `[width,height]` size tensor |
| R3 | Validate each output decoder independently | For a pinned export, check names, dtypes, ranks, `N`, box coordinates, and mask/keypoint shapes against ONNX metadata and upstream output |
| R4 | Preserve result filtering and task-specific rules | Test exact score-threshold boundary, mask thresholding/resizing, pose label offset, and boxes derived only from keypoints above threshold |
| R5 | Establish numerical/task correctness separately | Compare C++ outputs with the upstream PyTorch/export path on pinned images before stating correctness or dataset accuracy |
| R6 | Keep backend and performance claims scoped | State ORT provider or TensorRT version, GPU, precision, input shape, warm-up/repeats, and statistic for any runtime claim |

## Out of scope

This packet does not change model behavior, freeze an export, or claim ONNX/PyTorch parity, dataset
accuracy, TensorRT correctness, or performance.
