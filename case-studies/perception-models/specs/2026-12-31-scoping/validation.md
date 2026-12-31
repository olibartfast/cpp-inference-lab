# Validation — Perception Models case-study scoping

Date and commit: 2026-12-31, working tree based on lab commit `315e601`; this packet is the change under review.
Hardware, OS, compiler and runtime: local Linux workspace; upstream facts came from read-only source, license and API inspection. No model runtime, checkpoint or dataset was used.
Model/export/checkpoint revision and input hashes: [pinned source revisions](sources.md) including representative checkpoint LFS metadata; no local input/tensor hashes exist because no checkpoint was downloaded and no inference fixture was created.

| Requirement | Command | Result and measured values | Evidence or limitation |
| --- | --- | --- | --- |
| R1 | `python3 scripts/check_registry.py`; `python3 -m unittest discover -s tests -v` | PASS — registry resolves 8 models and all local evidence links; 8 registry unit tests pass. | Recorded after the tracking entry was added; see root checks. |
| R2 | Read-only GitHub/Hugging Face source and license inspection, pinned URLs in [sources](sources.md) | PASS (documentation only) — repository commit, representative checkpoint revisions/files/licenses and the PE/PLM license boundary recorded. | No weights downloaded; license inconsistency between metadata/`setup.py`/`LICENSE.PE`/`LICENSE.PLM` is explicitly flagged for Phase 1. |
| R3 | Manual contract review against pinned READMEs, `core/vision_encoder/{config,pe,transforms}.py` and checkpoint metadata; scaffold configure `cmake -S . -B /tmp/perception-models-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release` | PASS (documentation only) — subfamily differences, representative PE contract and unknowns documented; empty CMake scaffold configures. | No C++ targets or runtime checks exist; no numerical or task claims. |
| R4 | New Phase 1 packet required | PENDING — subfamily, license decision, checkpoint and bounded slice not selected. | Blocked on maintainer scope/license decision and authorized fixture run. |
| R5 | Phase 2 export/runtime spike | PENDING — no graph boundary or runtime selected. | Not run. |
| R6 | C++ parity checks | PENDING — no implementation exists. | Not run; no correctness claim. |
| R7 | Runtime/memory/quality measurements | PENDING — no runtime exists. | Not run; no performance or accuracy claim. |

## Skipped or blocked checks

All model download, preprocessing/tokenizer parity, checkpoint inference, video/audio processing, graph export, C++ build/test, benchmark-quality measurement, latency and memory checks were skipped. This packet is tracking-only and must not be cited as model correctness, parity, accuracy, performance or integration evidence.
