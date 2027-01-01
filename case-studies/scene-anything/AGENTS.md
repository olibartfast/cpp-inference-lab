# AGENTS.md — SceneAnything C++ Inference

## Current phase

Tracking and contract scoping only (opened 2026-12-31). SceneAnything is an agentic Blender reconstruction pipeline built on multiple pretrained vision models, geometry tools and language/vision-language agents, not a single exportable neural network. The upstream harness, agent instructions, reusable libraries and evaluation records are promised but not released; the official GitHub repository is only a project-page redirect. No component, checkpoint, runtime, export format, first inference slice, precision or hardware target has been selected. Do not present the system or any component as implemented or validated.

## Read first

1. Root `AGENTS.md` and `README.md`.
2. This project's `README.md`.
3. `specs/roadmap.md` and the active dated packet under `specs/`.

## Working rules

- **Do not treat unofficial implementations as upstream:** third-party repositories that describe themselves as unofficial SceneAnything implementations are not pinned, inspected as reference code or evaluated here. Pin the official NVIDIA project page, paper and any future official code release.
- **Select one bounded slice before implementation:** decide and record whether this case study tracks system-level contracts only or one specific learned component (for example the Lyra 2 camera/depth prior, segmentation/mask models or a fitting tool). The whole multi-agent pipeline is not automatically a C++ inference target.
- **License first:** the paper's arXiv license does not grant software reuse. The released harness/agent instructions/libraries/scenes have no explicit license terms observed yet, and pretrained components, Blender/Cycles and scene assets have separate terms. Verify the selected slice and asset licenses before redistribution or product integration.
- Pin upstream paper, project-page, repository and asset revisions or HTTP metadata when adding facts. Keep observed source facts separate from unknowns and unrun checks.
- Record upstream claims as upstream context only. Do not imply a local parity, accuracy, latency, memory or quality result without a command and recorded environment.
- Keep scene `.blend` files, videos, checkpoints, exported graphs, generated engines and experiment outputs out of Git.
- Keep model-specific runtime and export choices local. Do not assume a common backend, graph split or C++ architecture across case studies.
- Before implementation, write or update a dated requirements/plan/validation packet that selects one bounded slice, an independent reference artifact, tolerances, commands and a target environment.
- `CMakeLists.txt` is currently only a configure scaffold. Update it with real targets, tests and build documentation when implementation starts.

## Current checks

From the lab root after changing the tracking entry or evidence links:

```bash
python3 scripts/check_registry.py
python3 -m unittest discover -s tests -v
```

The model-local CI workflow only configures the empty CMake scaffold today.
