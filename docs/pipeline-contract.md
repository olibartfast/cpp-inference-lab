# Pipeline and Model Contract

Status: **Frozen upstream behavior + pending Wave 0 runtime decision.**

Upstream source is `nvidia-isaac/FoundationFlow` pinned at commit
`62f8dfbddf5872aba05513385640edcb49d37aca` (`foundationflow_v1.pth`, config
`foundationflow/configs/foundationflow.yaml`). References below point to upstream files at that
commit. The C++ API names are local; numeric behavior follows upstream.

## 1. Public inputs

| Input | C++ representation | Convention |
|---|---|---|
| Frame 1, frame 2 | `cv::Mat`, `CV_8UC3` | OpenCV **BGR** uint8; same non-empty size |
| Depth 1, depth 2 | `cv::Mat`, `CV_32FC1` or `CV_64FC1` | metres; zero/negative/non-finite values are missing |
| Intrinsics | `foundationflow::Intrinsics{fx, fy, cx, cy}` | shared by both frames |
| `depth_scale` | `float`, default `2.0` | model depth units per metre (`~0.19` for driving) |
| `camera_motion_fusion` | `std::optional<bool>`, default `std::nullopt` | explicit `true`/`false` overrides; `std::nullopt` follows the checkpoint config (enabled in v1) |

Preprocessing is implemented in `include/foundationflow/preprocessing.hpp` and pinned by unit
tests. It matches upstream `foundationflow/api.py::_as_image_batch` and
`foundationflow/utils/image_ops.py::prepare_images_and_depths`:

1. Pad bottom/right to a multiple of `coarsest_scale = 16` with replicate padding
   (`pad_h = (-H) % 16`, `pad_w = (-W) % 16`).
2. Convert BGR uint8 to RGB, divide by `255.0`, then apply ImageNet mean
   `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
3. Produce NCHW float32 images `(1, 3, padded_h, padded_w)`.
4. Multiply depth in metres by `depth_scale` into model units; missing values are not
   repaired or masked at this stage.
5. Depth tensors are `(1, 1, padded_h, padded_w)` float32.

Any mismatch in padding, channel order, normalization order, or depth scaling changes outputs
silently. The C++ API rejects non-finite or zero-focal intrinsics and inputs whose padded
height or width is below `4 * coarsest_scale` (64 pixels) before inference, avoiding NaNs from
empty pyramid levels.

The LibTorch engine consumes the offline `FFW1` v2 weight container written by
`deploy/convert_checkpoint.py`. Version 2 embeds the model config (dimensions, iterations,
feature layers, correlation/rigid-prior settings, fusion enable/iterations); the loader also
accepts legacy v1 defaults, validates config values, tensor dimensions/byte extents/offsets,
64-byte alignment, non-overlap, duplicate names, and the exact required 466-tensor key set, and
rejects missing or unexpected tensors instead of silently ignoring them. GPU weight loading
copies tensors and releases the host staging buffer; the CPU backend retains it for zero-copy
tensor views. Fusion samples use a local cloned PyTorch generator seeded from the config seed
instead of reseeding the global RNG.

## 2. Public outputs

`foundationflow::SceneFlowResult` (declared in `include/foundationflow/types.hpp`):

| Field | Shape / layout | Units | Upstream definition (`api.py`) |
|---|---|---|---|
| `flow2d` | `H*W*2` `(du, dv)` | pixels | cropped projective flow channels 0–1 |
| `inverse_depth_change` | `H*W` | 1/metre | cropped `d(1/Z)` × `depth_scale` |
| `flow3d` | `H*W*3` | metres, frame-1 camera frame | backprojected flow3d ÷ `depth_scale` |
| `depth2` | `H*W` | metres | `(1 / inverse_depth2) ÷ depth_scale` |

Postprocessing is implemented in `include/foundationflow/postprocessing.hpp` and matches
upstream `foundationflow/api.py::backproject_projective_flow` and `FoundationFlow.predict`:

1. Crop padded projective flow and padded frame-1 depth back to `(H, W)` **before**
   backprojection.
2. `inv_depth1 = 1 / depth1_model`; `inv_depth2 = inv_depth1 + d(1/Z)`;
   clamp `inv_depth2 >= inv_depth1 / 10` (`MAX_DEPTH_RATIO = 10.0`); `depth2_model = 1 / inv_depth2`.
3. `xyz0 = depth1 * ((x - cx)/fx, (y - cy)/fy, 1)`;
   `xyz1 = depth2_model * ((x + du - cx)/fx, (y + dv - cy)/fy, 1)`;
   backprojected 3D flow `= xyz1 - xyz0`.
4. Apply public scaling with `depth_scale` as listed in the table.

Missing/invalid depth is not handled specially by upstream backprojection; it remains caller
responsibility to supply valid depth where metric 3D output is required. Do not silently clamp
or repair it in C++ before parity is established.

## 3. Upstream network and stage map

| Stage | Upstream module | Notes |
|---|---|---|
| Frozen backbone | `DinoVisionTransformer` ViT-L/16 (24 blocks, 1024 dim, 16 heads, patch 16, 5 prefix tokens = cls + 4 storage) | returns layers 4, 11, 17, 23 with final LayerNorm; key bias mask and axial RoPE |
| Context pyramid | `DINOv3ContextEncoder` on frame-1 layers 23/17/11/4 | strides 16/8/4/2, output 1024 channels split into `net=256`, `inp=768`; `tanh(net)`, `relu(inp)` per scale |
| Matching pyramid | `FoundationFlowMatchingEncoder` (image CNN + DINOv3 layers 17/11) | strides 16/8/4/2, channels `[160, 128, 96, 64]` |
| Recurrent decoder | `FoundationFlowMotionHead` | scales 16/8/4/2, iterations `[4, 5, 5, 6]` |
| Per-iteration inputs | `CorrBlock` (2 levels, radius 4 → 162 channels), depth-consistency residual, robust rigid fit (4 Gauss–Newton steps, warm-started across iterations/scales), rigid-prior 9-channel evidence, ConvGRU update block | rigid fit is input evidence only, not an output transform |
| Convex upsample | `cvx_upsample` with mask head at end of each scale | mask head runs once per scale, not every iteration; scale factor 2 on `(du, dv)` only |
| Camera-motion fusion | `camera_motion_fusion_postprocess` (`direct_head.py`, `camera_motion_fusion.py`) | default enabled, 25 iterations, 1024 hypotheses, 20,000 samples, threshold 2.0, seed 0; float64 medians/Kabsch/Gauss–Newton; modifies only `d(1/Z)` |

Important numeric conventions from upstream `direct_head.py`, `rigid_prior.py`, and
`camera_motion_fusion.py`:

- Flow state is `(du, dv, d(1/Z))` in current-scale pixels / model inverse-depth units.
- Depth subsampling picks point samples at offset `(stride - 1) // 2`, not averages.
- Frame-2 inverse depth is sampled bilinearly at current flow endpoints; invalid samples fall
  back to predicted inverse depth.
- Correlation lookup uses bilinearly sampled frame-2 features dotted with frame-1 features,
  scaled by `1/sqrt(C)`; taps ordered `(dx + r) * (2r + 1) + (dy + r)`; PyTorch fallback must
  match CUDA kernel within `1e-4` relative max error (upstream `tests/test_correlation.py`).
- Rigid fit is Geman–McClure weighted with `robust_scale = 1.5`, `inverse_depth_weight = 0.1`
  in the decoder prior and `1e-4` in camera-motion fusion, leakage damping `1e-4`.
- Camera-motion fusion samples hypotheses with a local seeded PyTorch generator (`seed=0` by
  default) on the prediction device, matching upstream without touching the global RNG; median
  and rigid-fit reductions run in float64.

## 4. Precision tiers

- **FP32:** reference tier. Compare against the FP32 upstream reference.
- **BF16:** upstream default network precision; DINOv3, encoders, and update block run in BF16,
  while correlation, rigid fit, and camera-motion fusion stay FP32. BF16 C++ outputs must be
  compared against a BF16 PyTorch reference with separate tolerances; never against FP32 pixels.

Upstream reported RTX 6000 Ada latency (excluding depth estimation and compilation) for context
only: KITTI 1242×375 `0.489 s` FP32 / `0.271 s` BF16 / `0.175 s` BF16+compile; Spring 1920×1080
`3.225 s` FP32 / `1.220 s` BF16 / `0.903 s` BF16+compile. Do not treat these as C++ results;
record C++ timings separately on the target GPU.

## 5. Runtime and graph boundary — **pending Wave 0 decision**

Upstream is a closed recurrent loop with custom correlation lookup, geometric rigid-fit
solvers, and seeded float64 fusion. Exporting the whole model as one ONNX/TensorRT graph is not
assumed. Two candidates are being evaluated on the same demo-pair golden output:

1. **LibTorch C++ baseline.** Fastest route to full parity; keeps PyTorch C++ libraries.
2. **ONNX Runtime/TensorRT hybrid.** Export neural subgraphs (for example DINOv3 + pyramids and
   the update block) and keep decoder orchestration, correlation, rigid fit, and camera-motion
   fusion in C++/CUDA.

Frozen decisions do not yet include the graph partition, backend default, or exported tensor
I/O names. Those are recorded here and in `specs/tech-stack.md` after the spike gate. Until
then, Wave 1 parallel writers must not begin.

## 6. Out of scope for this contract

- Depth estimation or stereo (the C++ API consumes RGB-D input).
- Training, dataset generation, and benchmark dataset reconstruction.
- Benchmark-suite accuracy claims across KITTI/Spring/ADT-Flow/Dynamic Replica/Panoptic/DROID
  (would trigger the EDD revisit in `docs/methodology.md`).
