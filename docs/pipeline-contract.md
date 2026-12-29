# Pipeline and Model Contract

Status: **Frozen upstream behavior + runtime boundary decision (LibTorch C++ baseline,
2026-12-29).**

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
5. Depth buffers hold `padded_h * padded_w` float32 values; the engine reshapes them to
   `(1, padded_h, padded_w)` model tensors.

Any mismatch in padding, channel order, normalization order, or depth scaling changes outputs
silently. The C++ API rejects non-finite or zero-focal intrinsics and inputs whose padded
height or width is below `4 * coarsest_scale` (64 pixels) before inference, avoiding NaNs from
empty pyramid levels.

The LibTorch engine consumes the offline `.ffweights` weight container (internal format
name `FFW1`, version 2) written by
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

### Optional runtime depth frontend

The FoundationFlow core contract above still consumes two RGB-D frames and is unchanged. For
end-to-end RGB input, `DepthFrontend` (`include/foundationflow/depth_frontend.hpp`) optionally
derives the two metric depth maps before `FoundationFlow::predict`. Selection is at runtime via
`--depth-backend precomputed|da2|da3|foundationstereo` (default `precomputed`, which preserves
the original depth-file path). Runtime backends use ONNX Runtime when built with
`-DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON`; they are an optional input pre-stage, not part of the
pinned upstream parity contract. Model contracts, scaling rules, and stereo-only constraints
for FoundationStereo are documented in `docs/depth-frontends.md`.

## 3. Upstream network and stage map

### End-to-end inference data flow

```mermaid
flowchart TD
    subgraph FRONT["Optional runtime depth frontend — before the unchanged RGB-D core"]
        F1["frame 1, frame 2<br/>BGR CV_8UC3, same H×W + K"]
        SEL{"--depth-backend"}
        FILES["precomputed (default)<br/>load depth1, depth2 .npy / 16-bit PNG<br/>metres"]
        DA2["da2 — Depth Anything V2 Metric ONNX<br/>pixel_values → predicted_depth<br/>direct resize + ImageNet norm, cubic resize back"]
        DA3["da3 — DA3Metric-Large ONNX<br/>image → raw depth<br/>metric = raw × focal_model / 300, linear resize back"]
        FS["foundationstereo — FoundationStereo ONNX<br/>rectified left, right → disp px<br/>depth = fx_model × baseline / disp<br/>stereo-only, requires baseline"]
        DPAIR["depth1, depth2<br/>CV_32FC1 metres"]

        F1 --> SEL
        SEL -->|"precomputed"| FILES --> DPAIR
        SEL -->|"da2"| DA2 --> DPAIR
        SEL -->|"da3"| DA3 --> DPAIR
        SEL -->|"foundationstereo"| FS --> DPAIR
        F1 -.->|"RGB pair + K"| DA2
        F1 -.->|"RGB pair + K"| DA3
        F1 -.->|"left/right pair + baseline"| FS
    end

    subgraph CORE["FoundationFlow::predict — pinned upstream core, LibTorch FP32"]
        K["Intrinsics K<br/>fx, fy, cx, cy"]

        subgraph PREP["Preprocessing — preprocessing.cpp"]
            PAD["Replicate-pad bottom/right to multiple of 16<br/>H×W → Hp×Wp"]
            IMG["BGR→RGB, ÷255, ImageNet mean/std<br/>image1, image2 (1,3,Hp,Wp) float32"]
            DM["depth × depth_scale (default 2.0)<br/>depth1, depth2 (1,Hp,Wp) float32<br/>missing values preserved"]
            PAD --> IMG
            PAD --> DM
        end

        subgraph BB["Backbone and pyramids — dinov3.cpp / pyramids.cpp"]
            DINO["DINOv3 ViT-L/16 shared backbone<br/>stacked pair (2,3,Hp,Wp)<br/>returns layers 4, 11, 17, 23"]
            CTX["Context encoder on frame 1<br/>4 scales, strides 16/8/4/2<br/>split into net 256 tanh + inp 768 relu"]
            MATCH["Matching pyramids for frames 1 and 2<br/>4 scales, strides 16/8/4/2<br/>channels 160/128/96/64"]
            DINO --> CTX
            DINO --> MATCH
        end

        subgraph DEC["Recurrent decoder — FoundationFlowMotionHead"]
            INIT["flow = 0, shape (1,Hp/16,Wp/16,3)<br/>state is du, dv, d(1/Z) in model units"]
            SCALE["Scale loop i = 0..3, stride 16 >> i<br/>iterations [4, 5, 5, 6]"]
            CORR["CorrBlock — 2 levels, radius 4<br/>bilinear lookup at coords0 + flow<br/>162 correlation channels"]
            DSTEP["Depth consistency residual<br/>sample frame-2 inverse depth at flow endpoints<br/>invalid samples fall back to inv_depth1 + Δinv_depth"]
            RIGID["Robust rigid fit — 4 Gauss–Newton steps<br/>warm-started across iterations and scales<br/>rigid_flow + inlier evidence → 9 channels"]
            GRU["Update block — ConvGRU<br/>correlation + flow + depth residual + rigid prior<br/>predicts delta du, dv, d(1/Z)"]
            MASK["Mask head at end of each scale<br/>convex upsample cvx_upsample<br/>du, dv ×2, d(1/Z) unchanged"]

            INIT --> SCALE
            SCALE --> CORR
            SCALE --> DSTEP
            SCALE --> RIGID
            CORR --> GRU
            DSTEP --> GRU
            RIGID --> GRU
            GRU -->|"flow += delta, loop iterations"| SCALE
            GRU -->|"scale complete"| MASK
            MASK -->|"next scale (coarse→fine)"| SCALE
        end

        FUSION["Camera-motion fusion — default enabled<br/>25 iterations, 1024 hypotheses, 20,000 samples<br/>threshold 2.0, seed 0, float64 reductions<br/>modifies d(1/Z) only"]
        CROP["Crop padded flow and depth1 back to H×W<br/>before backprojection"]
        BP["Projective backprojection<br/>inv_depth2 = inv_depth1 + d(1/Z)<br/>clamp inv_depth2 ≥ inv_depth1 / 10<br/>xyz0, xyz1 from K → 3D flow"]
        OUT["SceneFlowResult<br/>flow2d (H,W,2) px<br/>inverse_depth_change (H,W) 1/m<br/>flow3d (H,W,3) m, frame-1 camera<br/>depth2 (H,W) m"]

        IMG --> DINO
        DM --> DSTEP
        DM --> RIGID
        DM --> FUSION
        DM --> BP
        K -.-> RIGID
        K -.-> FUSION
        K -.-> BP
        CTX -->|"net init, inp per scale"| SCALE
        MATCH -->|"fmap1, fmap2 per scale"| CORR
        MASK -->|"after finest scale: flow (1,Hp,Wp,3)"| FUSION
        MASK -.->|"fusion disabled"| CROP
        FUSION --> CROP --> BP --> OUT
    end

    F1 -->|"BGR pair"| PAD
    DPAIR -->|"depth1, depth2 in metres"| PAD
```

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

## 5. Runtime and graph boundary — **LibTorch C++ baseline selected (2026-12-29)**

**Selected core runtime: LibTorch C++ baseline.** The C++ engine in `src/models/**` executes the
pinned upstream graph with LibTorch/ATen on CPU or CUDA (`FoundationFlow::from_pretrained(path,
"cpu"|"cuda")`, `ff_demo --device`), consumes the offline FFW1 v2 weights, and requires no
Python at inference time. The optional runtime depth pre-stage (`DepthFrontend`, ONNX Runtime)
is separate from this core and leaves the RGB-D contract unchanged.

**ONNX Runtime/TensorRT hybrid comparison and decision.** Full-model ONNX export is blocked by
`aten::linalg_solve_ex` in the rigid-prior Gauss-Newton solver (unsupported in tested opsets
17/20; `evidence/wave0/onnx_export_feasibility.log`), so the hybrid candidate exports neural
subgraphs and keeps the decoder loops/solvers in C++/CUDA. A bounded prototype of that split
(`scripts/export_hybrid_onnx.py`, `apps/ff_hybrid_demo.cpp`) was compared with the LibTorch
C++ baseline on the same 640×352 demo-pair golden output on an ephemeral RTX A6000:

| Engine (CUDA FP32) | Median latency, 3 runs | Host max RSS | Peak GPU memory | `flow2d` MAE vs CPU golden |
|---|---:|---:|---:|---:|
| LibTorch C++ baseline | **927 ms** | **1720 MiB** | **4194 MiB** | 1.73e-4 px |
| ONNX Runtime hybrid (exported encoder/update/mask subgraphs + C++/CUDA loops) | 3829 ms | 3019 MiB | 6842 MiB | 2.27e-4 px |

Both engines produce finite outputs matching the golden fixture (baseline-vs-hybrid `flow2d`
MAE 1.91e-4 px). The ONNX Runtime hybrid is 4.13× slower and heavier (the prototype also
round-trips ORT inputs/outputs through host memory); the LibTorch C++ baseline remains the
selected production runtime. TensorRT provider libraries were not installed in the
comparison, so TensorRT optimization remains deferred. No ONNX graph partition or exported
tensor I/O names are frozen as a production contract; the C++ stage/tensor boundaries above
and FFW1 v2 container are the internal contracts. Evidence:
`evidence/wave0/hybrid_comparison/` (runbook, parity JSON, logs, memory samples, manifest).

**Runtime comparison evidence (selected runtime vs pinned upstream reference):**
- CPU FP32 demo pair (`tests/fixtures/demo_640_fp32`, 640×352): C++ `flow2d` MAE `1.97e-6 px`
  against the pinned upstream reference (`evidence/showcase/parity_report.txt`).
- Ephemeral A6000 CUDA FP32, six domain pairs (same inputs and intrinsics): C++ vs upstream
  PyTorch parity `passed=True` with `flow2d` MAE mean `1.71e-4 px`
  (`evidence/sequence_showcase/parity_long_sequences.json`); warmed latency C++ 720–979 ms vs
  PyTorch FP32 849–1143 ms (geometric-mean **1.17×** speedup), C++ host RSS 1716–1718 MiB,
  PyTorch peak allocation 1955–2555 MiB (`docs/benchmarks.md`,
  `evidence/sequence_showcase/bench_*.json`).
- Precision policy: FP32 is the reference tier. BF16 and TensorRT optimization are deferred
  until separately referenced and measured.

## 6. Out of scope for this contract

- Depth-model accuracy, benchmarking, and training. The optional runtime depth frontend supplies
  RGB-derived depth to the unchanged RGB-D core contract; it is not evaluated for accuracy here.
- Training, dataset generation, and benchmark dataset reconstruction.
- Benchmark-suite accuracy claims across KITTI/Spring/ADT-Flow/Dynamic Replica/Panoptic/DROID
  (would trigger the EDD revisit in `docs/methodology.md`).
