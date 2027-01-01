# AGENTS.md — Perception Models C++ Inference

## Current phase

Tracking and contract scoping only (opened 2026-12-31). The umbrella repository covers distinct PE and PLM subfamilies; no subfamily, checkpoint, runtime, export format, first inference slice, precision or hardware target has been selected. Do not present any subfamily as implemented or validated.

## Read first

1. Root `AGENTS.md` and `README.md`.
2. This project's `README.md`.
3. `specs/roadmap.md` and the active dated packet under `specs/`.

## Working rules

- **Select a subfamily before implementation:** PE core, PE lang, PE spatial, PE audio-visual/A-Frame and PLM have different contracts. Record the choice and scope in a dated packet.
- **License first:** PE code/checkpoints and PLM code/checkpoints have different license statements; `LICENSE.PLM` is the FAIR Noncommercial Research License while `LICENSE.PE` is Apache-2.0 and repository metadata/`setup.py` disagree. Verify the selected subfamily's code and checkpoint terms before redistribution or product integration.
- Pin upstream repository, model, checkpoint and tokenizer/processor revisions when adding facts. Keep observed source facts separate from unknowns and unrun checks.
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
