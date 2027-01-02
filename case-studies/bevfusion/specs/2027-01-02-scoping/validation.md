# Validation — BEVFusion case-study scoping

Date and commit: 2027-01-02, working tree based on lab commit `cb14687`; this packet is the change under review.
Hardware, OS, compiler and runtime: local Linux workspace; upstream facts came from a read-only checkout of the pinned GitHub revision, source/license inspection, Dropbox HTTP HEAD metadata and a read-only remote HEAD lookup for the external NVIDIA repository. No model runtime, checkpoint or dataset was used.
Model/export/checkpoint revision and input hashes: [pinned source revisions](sources.md) including Dropbox checkpoint byte sizes and the external NVIDIA HEAD; no local checkpoint, input or tensor hashes exist because no checkpoint or dataset was downloaded and no inference fixture was created.

| Requirement | Command | Result and measured values | Evidence or limitation |
| --- | --- | --- | --- |
| R1 | `python3 scripts/check_registry.py`; `python3 -m unittest discover -s tests -v` | PASS — registry resolves 11 models (including the DepthFusion and BEVFusion tracking entries) and all local specs/evidence links; 14 registry unit tests pass. | Recorded on 2027-01-02 after the tracking entries were added; see root checks. |
| R2 | Read-only GitHub source inspection, Dropbox HTTP HEAD and `git ls-remote`, pinned URLs in [sources](sources.md) | PASS (documentation only) — archived upstream commit `326653dc`, paper, Dropbox checkpoint links/sizes, external CUDA-BEVFusion reference and Apache-2.0 code/asset terms gap recorded with access date. | No checkpoint or data downloaded; terms must be reviewed for intended use. |
| R3 | Manual contract review against pinned README, composed configs, pipeline/model/head/view-transform/extension source and Dockerfile; scaffold configure `cmake -S . -B /tmp/bevfusion-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release` and `cmake --build /tmp/bevfusion-scaffold` | PASS (documentation only) — tasks/variants, nuScenes detection and map-segmentation inputs/preprocessing, outputs, custom CUDA/spconv/export boundary and unknowns documented; GNU 15.2.0 configured and empty CMake scaffold built (`ninja: no work to do`). | No C++ targets or runtime checks exist; no numerical or task claims. |
| R4 | New Phase 1 packet required | PENDING — checkpoint/nuScenes/map terms, task/variant and bounded slice not selected; environment/migration plan not recorded. | Blocked on maintainer scope/terms decision and authorized fixture run. |
| R5 | Phase 2 export/runtime spike | PENDING — no graph boundary or runtime selected; `tools/export.py` is unproven/incomplete. | Not run. |
| R6 | C++ parity checks | PENDING — no implementation exists. | Not run; no correctness claim. |
| R7 | Runtime/memory/quality measurements | PENDING — no runtime exists. | Not run; no performance or accuracy claim. |

## Skipped or blocked checks

All checkpoint/data/map downloads, checkpoint hash verification, nuScenes preparation, upstream Python/CUDA runs, preprocessing/geometry/depth-map parity, map-mask parity, graph export, C++ build/test, nuScenes mAP/NDS/mIoU evaluation, latency and GPU-memory checks were skipped. This packet is tracking-only and must not be cited as model correctness, parity, accuracy, performance or integration evidence.
