# CoWTracker2 C++ Inference

**Tracking status (2026-12-31): scoped only.** This case study is open and tracked, but no C++ inference implementation, runtime selection, correctness result or performance measurement exists yet.

CoWTracker2 is Meta FAIR's motion-aware sparse point tracker for video. It tracks arbitrary query points forward and backward from any query frame at sub-pixel positions, and predicts per-point visibility, confidence and a 3D motion-state flag. It builds on CoWTracker by applying dense warping to sparse points with support points and a point-time transformer.

From the lab root, enter this project before running its commands with `cd case-studies/cowtracker2`.

## Pinned upstream sources

Pinned on 2026-12-31. These are reference revisions for this case study, not locally validated artifacts.

| Source | Revision | Role |
| --- | --- | --- |
| [facebookresearch/cowtracker2](https://github.com/facebookresearch/cowtracker2) | [`92daf71bb53d19567094cc565835834e59cce238`](https://github.com/facebookresearch/cowtracker2/tree/92daf71bb53d19567094cc565835834e59cce238) (2026-12-23) | Native PyTorch model, predictor, support-point/windowing logic, scripts and license. |
| [facebook/cowtracker2](https://huggingface.co/facebook/cowtracker2) | [`ba58b873b63bee1ef8193b691232389fb743c4ba`](https://huggingface.co/facebook/cowtracker2/tree/ba58b873b63bee1ef8193b691232389fb743c4ba) (2026-12-23) | Model card and `cowtracker2.safetensors` weights. |

**License constraint:** both the code and weights use the [FAIR Noncommercial Research License](https://github.com/facebookresearch/cowtracker2/blob/92daf71bb53d19567094cc565835834e59cce238/LICENSE), not a permissive open-source license. It restricts use of the materials and their outputs/results to noncommercial research uses, requires redistribution under the same terms with a copy of the license, and requires acknowledgment in publications. Any Neuriplo integration candidate must first resolve this license boundary; no commercial or product use is assumed here.

## Contract snapshot

These facts come from the pinned repository, model card and checkpoint metadata. They have not been verified by a local checkpoint run or C++ implementation.

- **Weights:** one `cowtracker2.safetensors` file, 3,883,348,916 bytes (~3.9 GB), float32, Hub LFS SHA-256 `207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587` at the pinned revision. Not downloaded into this lab.
- **Architecture:** a 24-layer VGGT-Omega aggregator backbone (patch 16, embed dim 1024, taps at layers 4/11/17/23) feeds a sparse warping `TrackHead`: a DPT feature head plus a `ResNet18Deconv` raw-image side network produce H/2 feature maps; a `PointRefiner` (ViT-S blocks with spatial point attention and temporal attention every two blocks) performs six refinement iterations; shared heads predict position updates, visibility, confidence and motion state. The spatial-resolution constants are 384×640 model input and `POINT_FRAMES = 48 * 3840`.
- **Inputs:** an RGB video `[T, H, W, 3]` uint8 (resized bilinearly to 384×640; frames converted to `[T, 3, 384, 640]` float in `[0, 1]`, model weights float32 with bf16 autocast), query points as `(t, x, y)` in input-frame pixels or grid points in model pixels, optional object mask for foreground/background grids, and optional support points. Coordinates use the pixel-centre convention `(0, 0)` = centre of top-left pixel. A query at frame `t` is tracked forward on `t..T-1` and backward on `t..0`; sparse point queries default to support-lattice nodes within 28 px at 4.5 px spacing. Clips longer than 125 frames are run in windows with query/memory frames.
- **Outputs:** `tracks` `[T, N, 2]` sub-pixel `(x, y)` in pixels of the input frames; `vis`, `conf`, `motion` `[T, N]` probabilities; derived booleans `visible` (`vis >= 0.6`) and `moving` (`motion >= 0.5`, defined upstream as probability of >0.01 scene-unit motion since the query frame). `queries` / `queries_xy` and optional `is_foreground` are returned by the Python API. Frames not tracked for a query are NaN in `track_queries` and zero for the three probabilities. Grid queries use no support points; masked grids track object points in groups with background context.
- **Upstream runtime path:** Python 3.10+, PyTorch 2.3+ with a CUDA GPU (README tested PyTorch 2.15 and timm 1.0.31), OpenCV for video I/O and NumPy/Safetensors/timm dependencies. The README reports about 20 GB GPU memory for tracking a 100-frame video. The smoke test requires CUDA. 3D point tracking and camera-pose estimation are downstream applications that require an external depth/reconstruction model and bundle adjustment; they are not outputs of the core checkpoint.

## Unknowns and exclusions

- No exported ONNX/TensorRT/LibTorch graph boundary exists. The VGGT-Omega aggregator, DPT/ResNet feature heads, dynamic point/frame dimensions, bilinear `grid_sample` warps and point-time transformer attention all need an explicit export/runtime feasibility spike.
- No first slice has been selected. A short-clip sparse point track with fixed input size is a candidate for evaluation, but video windowing, arbitrary-length clips, masked grids and downstream 3D/camera-pose applications are not yet in scope.
- No local reference fixture, decoded-frame hash, model-input tensor hash, track/visibility/motion output or tolerance exists.
- Target hardware, runtime, precision, memory/latency budget and checkpoint hash verification are undecided. Upstream benchmark and 20 GB GPU-memory figures are upstream context, not lab measurements.
- No task-quality protocol is defined for tracking accuracy (TAP-Vid metrics) or motion-state evaluation. No accuracy claim is possible from this tracking entry.
- The FAIR Noncommercial Research License blocks assuming a commercial product path; any integration proposal requires license review before work starts.
- `CMakeLists.txt` is an empty configuration scaffold only. There are no C++ targets, tests, export scripts or runtime assets yet.

The next gate is to verify the license boundary, select one bounded short-clip sparse-tracking slice, freeze a reproducible upstream reference fixture, and prove an export/runtime path before implementation. See the [roadmap](specs/roadmap.md) and the [scoping packet](specs/2026-12-31-scoping/requirements.md).

## Upstream references

- [CoWTracker2 repository](https://github.com/facebookresearch/cowtracker2) and [README](https://github.com/facebookresearch/cowtracker2/blob/92daf71bb53d19567094cc565835834e59cce238/README.md)
- [CoWTracker2 Hugging Face model card](https://huggingface.co/facebook/cowtracker2/blob/ba58b873b63bee1ef8193b691232389fb743c4ba/README.md)
- [License](https://github.com/facebookresearch/cowtracker2/blob/92daf71bb53d19567094cc565835834e59cce238/LICENSE)
- [Pin and source log](specs/2026-12-31-scoping/sources.md)
