# Requirements — CoWTracker2 case-study scoping

Date: 2026-12-31
Model and upstream revision: `facebookresearch/cowtracker2@92daf71bb53d19567094cc565835834e59cce238`, `facebook/cowtracker2@ba58b873b63bee1ef8193b691232389fb743c4ba` (`cowtracker2.safetensors`, LFS SHA-256 `207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587`)
Question this change answers: What is pinned about CoWTracker2's upstream inference contract and license boundary, and what must be proven before choosing a C++ implementation slice?

## Scope

**In scope:** open and register the case study; pin upstream repository, model card, checkpoint metadata and license; record the observable input/output surface, upstream limits and unknowns; identify the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** downloading checkpoints, implementing C++ code, porting preprocessing/tokenization/support-point logic, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime, running parity/accuracy/performance tests, downstream 3D lifting or camera bundle adjustment, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

- **Inputs:** RGB video `[T, H, W, 3]` uint8 resized bilinearly to 384×640, model input `[T, 3, 384, 640]` float in `[0, 1]`, query points as `(t, x, y)` or grid points in model pixels, optional object mask for foreground/background grids, optional support lattice for sparse points. Coordinates use pixel centres; queries at frame `t` are tracked forward and backward. Videos longer than 125 frames use windows with query/memory frames.
- **Outputs:** `tracks` `[T, N, 2]` sub-pixel pixels in input frames, `vis` / `conf` / `motion` `[T, N]` probabilities, derived `visible` (`vis >= 0.6`) and `moving` (`motion >= 0.5`) booleans, plus query metadata and optional `is_foreground`. Untracked frames are NaN for tracks and zero for probabilities in `track_queries`.
- **Runtime and precision:** no C++ runtime or precision selected. Upstream uses Python 3.10+, PyTorch 2.3+ with CUDA, timm, safetensors, OpenCV and NumPy; model weights are float32 and inference autocasts to bf16. The README reports ~20 GB GPU memory for a 100-frame video; the smoke test requires CUDA.
- **Architecture:** 24-layer VGGT-Omega aggregator (patch 16, embed 1024, taps 4/11/17/23), DPT + ResNet18Deconv H/2 features, six-iteration point-time transformer refiner and shared position/visibility/confidence/motion heads. Constants: 384×640 input and `POINT_FRAMES = 48 * 3840`.
- **Checkpoint and license:** ~3.9 GB single safetensors file; not downloaded or locally hashed. Code and weights use the FAIR Noncommercial Research License, limiting use and outputs to noncommercial research and requiring license propagation/acknowledgment. No commercial/product use is assumed.
- **Unknowns or exclusions:** no graph/export boundary, first slice, reference fixture, numerical tolerances, task-quality metric, latency/memory budget or integration contract. Long-video windowing, masked grids, downstream 3D tracking/camera pose and quantization are deferred unless a later packet selects them.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `cowtracker2` under `case-studies/cowtracker2`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Upstream repository, model card, checkpoint metadata and license are pinned with 2026-12-31 access date; license restrictions are explicit. | [sources](sources.md), case-study `README.md` |
| R3 | Contract snapshot records observable inputs, outputs, runtime limits and unknowns without claiming local validation. | This packet, case-study `README.md` |
| R4 | License boundary is accepted for the intended use, and one short-clip sparse-tracking slice with predeclared scope, reference fixture and tolerances is selected. | Pending; requires a new dated packet |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence. | Pending; requires Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, GPU-memory and any task-quality measurements are recorded separately, with hardware, clip length, point count, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ unit-correctness, upstream numerical parity, dataset accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
