# Validation — SAM 3D case-study scoping

Date and commit: 2027-01-02, working tree based on lab commit `5376509`; this packet is the change under review.
Hardware, OS, compiler and runtime: local Linux workspace; upstream facts came from read-only source, license and API inspection. No model runtime, checkpoint or dataset was used.
Model/export/checkpoint revision and input hashes: [pinned source revisions](sources.md) including gated Hub metadata; no local checkpoint, input or tensor hashes exist because no checkpoint was downloaded and no inference fixture was created.

| Requirement | Command | Result and measured values | Evidence or limitation |
| --- | --- | --- | --- |
| R1 | `python3 scripts/check_registry.py`; `python3 -m unittest discover -s tests -v` | PASS — registry resolves 10 models and all local specs/evidence links; 14 registry unit tests pass. | Recorded after the tracking entry was added; see root checks. |
| R2 | Read-only GitHub/Hugging Face API and source inspection, pinned URLs in [sources](sources.md) | PASS (documentation only) — both code repositories, three gated model repositories, MHR dependency and SAM License/access restrictions recorded. | No weights downloaded; license text and gated access are external and must be reviewed for intended use. |
| R3 | Manual contract review against pinned README, setup/install docs, pipeline/estimator source and Hub metadata; scaffold configure `cmake -S . -B /tmp/sam3d-scaffold -G Ninja -DCMAKE_BUILD_TYPE=Release` and `cmake --build /tmp/sam3d-scaffold` | PASS (documentation only) — inputs, outputs, runtime prerequisites and unknowns documented for both subfamilies; empty CMake scaffold configures/builds. | No C++ targets or runtime checks exist; no numerical or task claims. |
| R4 | New Phase 1 packet required | PENDING — license/access decision, checkpoint access, subfamily and bounded slice not selected. | Blocked on maintainer scope/license decision and authorized fixture run. |
| R5 | Phase 2 export/runtime spike | PENDING — no graph boundary or runtime selected. | Not run. |
| R6 | C++ parity checks | PENDING — no implementation exists. | Not run; no correctness claim. |
| R7 | Runtime/memory/quality measurements | PENDING — no runtime exists. | Not run; no performance or accuracy claim. |

## Skipped or blocked checks

All checkpoint access requests, model downloads, checkpoint hash verification, preprocessing/geometry parity, checkpoint inference, graph export, C++ build/test, object/human reconstruction-quality measurement, latency and GPU-memory checks were skipped. Gated YAML/config contents and LFS hashes were not accessible without accepted access. This packet is tracking-only and must not be cited as model correctness, parity, accuracy, performance or integration evidence.
