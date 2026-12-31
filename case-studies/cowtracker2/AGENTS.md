# AGENTS.md — CoWTracker2 C++ Inference

## Current phase

Tracking and contract scoping only (opened 2026-12-31). No runtime, export format, checkpoint download, first inference slice, precision or hardware target has been selected. Do not present CoWTracker2 as implemented or validated.

## Read first

1. Root `AGENTS.md` and `README.md`.
2. This project's `README.md`.
3. `specs/roadmap.md` and the active dated packet under `specs/`.

## Working rules

- **License first:** upstream code and weights use the FAIR Noncommercial Research License. Do not assume commercial/product use, redistribute weights or derived artifacts, or propose product integration without explicit license review.
- Pin upstream repository, model, checkpoint and processor revisions when adding facts. Keep observed source facts separate from unknowns and unrun checks.
- Record upstream claims as upstream context only. Do not imply a local parity, accuracy, latency or memory result without a command and recorded environment.
- Keep model checkpoints, datasets, exported graphs, generated engines and experiment outputs out of Git.
- Keep model-specific runtime and export choices local. Do not assume a common backend, graph split or C++ architecture across case studies.
- Before implementation, write or update a dated requirements/plan/validation packet that selects one bounded inference slice, reference fixture, tolerances, commands and target environment.
- `CMakeLists.txt` is currently only a configure scaffold. Update it with real targets, tests and build documentation when implementation starts.

## Current checks

From the lab root after changing the tracking entry or evidence links:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

The model-local CI workflow only configures the empty CMake scaffold today.
