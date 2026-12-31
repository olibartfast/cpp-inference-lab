# Plan — CoWTracker2 case-study scoping

1. Create the self-contained tracking entry under `case-studies/cowtracker2/` with README, AGENTS guidance, empty CMake scaffold, roadmap and dated packet. (Phase 0, done)
2. Pin the upstream repository, Hugging Face model card, checkpoint metadata and FAIR Noncommercial Research License; separate recorded source facts from unknowns. (Phase 0, done)
3. Register the case study in `registry.yaml`, the root catalog and the evidence roadmap, and add a path-filtered model CI workflow for the scaffold. (Phase 0, done)
4. Run the documentation, registry and scaffold checks below and record only what executed. (Phase 0)
5. Stop before model downloads, implementation or runtime selection. Start Phase 1 with a new dated packet that resolves the license boundary, names one bounded short-clip tracking slice, an independent upstream fixture, tolerances and the target GPU/runtime environment.

## Future gates (not authorized by this packet)

- **Phase 1:** license decision + selected short-clip slice + frozen reference fixture + asset plan.
- **Phase 2:** export/runtime boundary spike with recorded success or blocking failure.
- **Phase 3:** model-free C++ tests and upstream parity within predeclared tolerances.
- **Phase 4:** separate runtime/memory/quality measurements on stated hardware.
- **Phase 5:** integration candidate review with license clearance; product code stays in `neuriplo-tasks`.

## Checks

Run from the repository root:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

Run the scaffold configure from the model directory (out-of-tree build path under `/tmp` locally; CI uses `build/`):

```bash
cd case-studies/cowtracker2
cmake -S . -B /tmp/cowtracker2-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cowtracker2-scaffold
```

No checkpoint, dataset, export, parity, accuracy or benchmark command exists in this phase.
