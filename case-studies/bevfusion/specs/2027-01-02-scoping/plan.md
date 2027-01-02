# Plan — BEVFusion case-study scoping

1. Create the self-contained tracking entry under `case-studies/bevfusion/` with README, AGENTS guidance, empty CMake scaffold, roadmap and dated packet. (Phase 0, done)
2. Pin the archived upstream repository commit, paper, Dropbox checkpoint links and external NVIDIA CUDA-BEVFusion reference; inspect the detection/segmentation configs, nuScenes/map pipelines, model/head/view-transform code, custom extensions, Docker environment, license, export and benchmark scripts; separate recorded source facts from unknowns. (Phase 0, done)
3. Register the case study in `registry.yaml`, the root catalog and the evidence roadmap, and add a path-filtered model CI workflow for the scaffold. (Phase 0, done)
4. Run the documentation, registry and scaffold checks below and record only what executed. (Phase 0)
5. Stop before checkpoint/data downloads, implementation, runtime/task/variant selection or export attempts. Start Phase 1 with a new dated packet that resolves checkpoint and nuScenes/map terms, names one task, variant and bounded slice, an independent upstream fixture (including generated LiDAR depth maps and map masks when applicable), tolerances and the target GPU/runtime environment.

## Future gates (not authorized by this packet)

- **Phase 1:** asset/terms decision + selected task/variant and bounded nuScenes slice + frozen reference fixture and hashes + reproducible environment plan + resolution of the `DepthLSSTransform` channel mismatch by an upstream run.
- **Phase 2:** upstream PyTorch/CUDA reference run and export/runtime boundary spike covering vendored spconv, voxelization, BEV pooling, multi-view geometry, depth projection, ConvFuser and heads, plus evaluation of the external NVIDIA CUDA-BEVFusion route; recorded success or blocking failure.
- **Phase 3:** model-free C++ preprocessing/projection/voxelization/decoder tests and upstream parity within predeclared tolerances.
- **Phase 4:** separate runtime/memory/quality measurements on stated hardware and precision.
- **Phase 5:** integration candidate review with asset/terms clearance; product code stays in `neuriplo-tasks`.

## Checks

Run from the repository root:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

Run the scaffold configure/build from the model directory (out-of-tree build path under `/tmp` locally; CI uses `build/`):

```bash
cd case-studies/bevfusion
cmake -S . -B /tmp/bevfusion-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/bevfusion-scaffold
```

No checkpoint, dataset, export, parity, accuracy or benchmark command exists in this phase.
