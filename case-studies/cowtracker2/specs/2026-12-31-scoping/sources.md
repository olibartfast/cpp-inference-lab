# Sources — CoWTracker2 case-study scoping

Accessed 2026-12-31. These pinned sources establish the tracking snapshot only. Upstream code, model card and license are external references, not local validation results.

| Topic | Pinned source | What was used |
| --- | --- | --- |
| CoWTracker2 overview, API, outputs and runtime notes | [facebookresearch/cowtracker2 README @92daf71b](https://github.com/facebookresearch/cowtracker2/blob/92daf71bb53d19567094cc565835834e59cce238/README.md) | Sparse tracking/motion-state scope, video/query conventions, 384×640 input, ~20 GB GPU memory for 100 frames, PyTorch/CUDA requirements, outputs and thresholds, benchmark context, license notice. |
| CoWTracker2 source pin | [facebookresearch/cowtracker2 tree @92daf71b](https://github.com/facebookresearch/cowtracker2/tree/92daf71bb53d19567094cc565835834e59cce238) | Pinned `cowtracker2/model.py`, `predictor.py`, `support.py`, `heads/*`, `scripts/smoke_test.py`, `pyproject.toml` and `LICENSE`. |
| License | [LICENSE @92daf71b](https://github.com/facebookresearch/cowtracker2/blob/92daf71bb53d19567094cc565835834e59cce238/LICENSE) | FAIR Noncommercial Research License v1: noncommercial research use restriction, redistribution terms, acknowledgment and acceptable-use obligations. |
| Model card and checkpoint metadata | [facebook/cowtracker2 @ba58b873](https://huggingface.co/facebook/cowtracker2/tree/ba58b873b63bee1ef8193b691232389fb743c4ba) | Model card license/usage summary and `cowtracker2.safetensors` metadata: 3,883,348,916 bytes, LFS SHA-256 `207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587`. |

## Limits

- Source inspection was performed with read-only API calls; no upstream repository or checkpoint was vendored or downloaded into the lab.
- The ~3.9 GB weight size and ~20 GB GPU-memory statement are upstream metadata/claims, not measured local artifacts.
- Paper benchmarks (TAP-Vid, TAPVid-3D, camera pose) are external context and are not treated as lab accuracy or performance evidence.
