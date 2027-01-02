# AGENTS.md — BEVFusion C++ Inference

## Current phase

Tracking and contract scoping only (opened 2027-01-02). No task family (detection or segmentation), variant (camera/LiDAR/fusion), runtime, export format, checkpoint download, dataset fixture, first inference slice, precision or hardware target has been selected. Do not present BEVFusion as implemented or validated.

## Read first

1. Root `AGENTS.md` and `README.md`.
2. This project's `README.md`.
3. `specs/roadmap.md` and the active dated packet under `specs/`.

## Working rules

- **Asset terms first:** upstream code is Apache-2.0 (Open-MMLab copyright header), but checkpoint weights come from Dropbox links without separate terms in the repository, and nuScenes data plus the map extension have their own terms. Do not download or redistribute checkpoints or data without confirming intended use.
- Pin repository, checkpoint, dependency and configuration revisions when adding facts. Keep observed source facts separate from unknowns and unrun checks. The upstream repository is archived read-only; do not assume it receives fixes.
- Record upstream claims as upstream context only. Do not imply a local parity, accuracy, latency or memory result without a command and recorded environment. Upstream README metrics and NVIDIA CUDA-BEVFusion deployment claims lack lab hardware/batch/precision details.
- Keep model checkpoints, nuScenes data/maps, exported graphs, generated engines and experiment outputs out of Git.
- Keep model-specific runtime and export choices local. Do not assume a common backend, graph split, task/variant order or C++ architecture across case studies.
- Respect the known upstream constraints: vendored spconv, custom CUDA voxelization/BEV pooling/iou/roiaware ops, GPU-only test harness, torchpack hierarchical configs, an incomplete `tools/export.py` (no `forward_test`, repeated camera image, undeclared `onnxsim`), an apparent `DepthLSSTransform` depth-channel mismatch, and the separate NVIDIA CUDA-BEVFusion deployment repository. Do not copy these paths blindly into a C++ contract.
- Before implementation, write or update a dated requirements/plan/validation packet that selects one task, variant and bounded inference slice, reference fixture, tolerances, commands and target environment.
- `CMakeLists.txt` is currently only a configure scaffold. Update it with real targets, tests and build documentation when implementation starts.

## Current checks

From the lab root after changing the tracking entry or evidence links:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

The model-local CI workflow only configures the empty CMake scaffold today.
