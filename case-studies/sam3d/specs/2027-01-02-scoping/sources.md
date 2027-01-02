# Sources — SAM 3D case-study scoping

Accessed 2027-01-02. These pinned sources establish the tracking snapshot only. Upstream code, model metadata, license and papers are external references, not local validation results.

| Topic | Pinned source | What was used |
| --- | --- | --- |
| SAM 3D Objects overview, setup, preprocessing, pipeline and license | [facebookresearch/sam-3d-objects @f91db41b](https://github.com/facebookresearch/sam-3d-objects/tree/f91db411c50efee93d8db7aeb323885650f6f722) | README, `doc/setup.md`, `demo.py`, `pyproject.toml`, `requirements*.txt`, `environments/default.yml`, `notebook/inference.py`, `sam3d_objects/pipeline/*`, dataset/preprocessor modules, `LICENSE`. Used for object model scope, 32 GB GPU prerequisite, Python 3.11/CUDA 12.1 stack, default 518×518 preprocessing, stage/pipeline settings, output fields and gated-access instructions. |
| SAM 3D Objects checkpoint metadata | [facebook/sam-3d-objects @2e735550](https://huggingface.co/facebook/sam-3d-objects/tree/2e73555018d2741ccd486e56c24fac41155a1dc6) | Read-only Hub API/tree metadata: manual gating, revision SHA, file list and sizes (nine non-empty weight files totaling 13,105,834,810 bytes, YAML configs, zero-byte `ss_encoder.safetensors` placeholder), SAM License metadata. Gated YAML and weight contents were not read. |
| SAM 3D Body overview, installation, estimator and license | [facebookresearch/sam-3d-body @b5c765a0](https://github.com/facebookresearch/sam-3d-body/tree/b5c765a0d89d789985e186d396315e7590887b94) | README, `INSTALL.md`, `demo.py`, `notebook/utils.py`, `sam_3d_body/sam_3d_body_estimator.py`, `sam_3d_body/models/*`, `sam_3d_body/build_models.py`, metadata/build tools, `LICENSE`. Used for checkpoint table, dependency setup, input/prompt paths, helper models, output dictionary keys, MHR70/face topology constants and demo defaults. |
| SAM 3D Body checkpoint metadata | [facebook/sam-3d-body-dinov3 @11aaa346](https://huggingface.co/facebook/sam-3d-body-dinov3/tree/11aaa346c7204874a1cbafe3d39a979080b2c55a) and [facebook/sam-3d-body-vith @f7f4ba4f](https://huggingface.co/facebook/sam-3d-body-vith/tree/f7f4ba4f67739e297f291639afb7c59041745367) | Read-only Hub API/tree metadata: manual gating, revision SHAs, `model.ckpt` sizes, `assets/mhr_model.pt` size, `model_config.yaml` size and SAM License metadata. Gated configs and weights were not read. |
| Momentum Human Rig dependency | [facebookresearch/MHR @f03a9bf6](https://github.com/facebookresearch/MHR/tree/f03a9bf60d630801093edf096de03d92eeea46cd) | Repository metadata and Apache-2.0 license; MHR is the parametric human rig referenced by SAM 3D Body. The body model repositories bundle their own `assets/mhr_model.pt` under the gated repository. |
| SAM 3D overview, papers and benchmark context | [Meta SAM 3D blog](https://ai.meta.com/blog/sam-3d/), [SAM 3D Objects paper](https://arxiv.org/abs/2511.16624), [SAM 3D Body paper](https://arxiv.org/abs/2602.15989) | External context for the dual-model release (November 2025) and task framing only; benchmark and preference numbers were not used as lab evidence. |

## Limits

- Source inspection used read-only GitHub and Hugging Face API calls plus pinned raw source files; no upstream repository, checkpoint or asset was vendored or downloaded into the lab.
- Gated checkpoint LFS object hashes are masked without accepted access; recorded file sizes and revisions come from Hub metadata and are not local artifacts.
- The 32 GB VRAM prerequisite, dependency stack and model-card benchmark numbers are upstream claims, not measured local results.
