# Plan — SceneAnything case-study scoping

1. Create the self-contained tracking entry under `case-studies/scene-anything/` with README, AGENTS guidance, empty CMake scaffold, roadmap and dated packet. (Phase 0, done)
2. Pin the paper, NVIDIA project page, official project-page repository, supplementary material and representative available `.blend` asset metadata; separate observed source facts from unknowns. (Phase 0, done)
3. Register the case study in `registry.yaml`, the root catalog and the evidence roadmap, and add a path-filtered model CI workflow for the scaffold. (Phase 0, done)
4. Run the documentation, registry and scaffold checks below and record only what executed. (Phase 0)
5. Stop before scene/video/checkpoint downloads, component or system-slice selection, implementation or runtime selection. Start Phase 1 when the official release/license boundary is available or a maintainer authorizes a bounded component packet.

## Future gates (not authorized by this packet)

- **Phase 1:** official harness/code revision + license decisions for code, agent instructions, libraries, scenes and selected component(s) + bounded slice + frozen reference artifact + tolerance/asset plan.
- **Phase 2:** export/runtime boundary spike with recorded success or blocking failure.
- **Phase 3:** model-free C++ tests and upstream parity or deterministic artifact checks within predeclared tolerances.
- **Phase 4:** separate runtime/memory/quality measurements on stated hardware, input and precision.
- **Phase 5:** integration candidate review with license clearance; product code stays in `neuriplo-tasks`.

## Checks

Run from the repository root:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

Run the scaffold configure/build from the model directory (out-of-tree build path under `/tmp` locally; CI uses `build/`):

```bash
cd case-studies/scene-anything
cmake -S . -B /tmp/scene-anything-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/scene-anything-scaffold
```

No model, agent, Blender, scene-parsing, export, parity, accuracy or benchmark command exists in this phase.
