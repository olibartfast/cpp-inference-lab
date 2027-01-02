# Requirements — SAM 3D case-study scoping

Date: 2027-01-02
Model and upstream revision: `facebookresearch/sam-3d-objects@f91db411c50efee93d8db7aeb323885650f6f722`, `facebook/sam-3d-objects@2e73555018d2741ccd486e56c24fac41155a1dc6`, `facebookresearch/sam-3d-body@b5c765a0d89d789985e186d396315e7590887b94`, `facebook/sam-3d-body-dinov3@11aaa346c7204874a1cbafe3d39a979080b2c55a`, `facebook/sam-3d-body-vith@f7f4ba4f67739e297f291639afb7c59041745367`, related `facebookresearch/MHR@f03a9bf60d630801093edf096de03d92eeea46cd`
Question this change answers: What is pinned about SAM 3D's upstream inference contract, dual-model scope and license/access boundary, and what must be proven before choosing a C++ implementation slice?

## Scope

**In scope:** open and register the `sam3d` case study covering the SAM 3D Objects and SAM 3D Body model pair; pin upstream repositories, gated Hugging Face model metadata, related MHR dependency and license; record the observable input/output surface, runtime prerequisites and unknowns; identify the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** requesting or downloading gated checkpoints, implementing C++ code, porting preprocessing/postprocessing/MHR logic, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime or subfamily, running parity/accuracy/performance tests, multi-object scene alignment, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

### Shared license and access

- Code repositories and all three model repositories carry the identical SAM License (Last Updated November 19, 2025; 8,204-byte text). It is a custom limited license granting royalty-free use/reproduction/distribution/modification subject to same-terms redistribution with a copy, publication acknowledgment, trade-control and acceptable-use compliance, no reverse engineering, and unilateral meta modification. Commercial use and redistribution are not assumed and require review.
- All three Hugging Face checkpoint repositories are manually gated (`gated: manual`), requiring an access request and authentication. Upstream setup says requests from comprehensively sanctioned jurisdictions are rejected. No weights were downloaded and LFS hashes are masked without accepted access.

### SAM 3D Objects

- **Inputs:** RGB/RGBA uint8 image plus optional binary mask; mask is merged into the alpha channel and must match the image dimensions. Public call: `Inference.__call__(image, mask, seed=None, pointmap=None)`. Source default preprocessing: crop around the mask (`box_size_factor=1.0`, `padding_factor=0.1`), remove background, pad to centered square, bicubic RGB resize to 518×518, nearest mask resize to 518×518, scale to `[0, 1]`. A pointmap is computed with the pinned MoGe depth model unless supplied. Gated `checkpoints/pipeline.yaml` may override defaults.
- **Outputs:** dictionary with `rotation`, `translation`, `scale`, active sparse `coords`, decoded `mesh`/`gaussian` outputs, optional `glb`, `gs`/`gs_4` Gaussian splats, and (pointmap pipeline) `pointmap`/`pointmap_colors` in HWC. The demo saves `gs.save_ply`; notebooks also export meshes/GLB. Public `Inference.__call__` disables mesh postprocessing, texture baking and layout post-optimization and uses vertex color. Multi-object composition is a separate notebook path.
- **Architecture and runtime:** multi-stage generative pipeline (MoGe pointmap, sparse-structure flow-matching/shortcut generator and decoder, pose decoder, SLAT generator, mesh and Gaussian decoders, DINO-based condition embedding, sparse modules, PyTorch3D/Kaolin/gsplat helpers). Upstream prerequisites: Linux 64-bit, NVIDIA GPU with at least 32 GB VRAM, mamba/conda Python 3.11, CUDA 12.1 stack, pinned PyTorch 2.5.1+cu121 and custom dependencies (PyTorch3D, MoGe, Kaolin, flash-attn, gsplat, spconv, xformers, bpy). Source defaults: bfloat16, 25 sparse-structure steps and 25 SLAT steps; gated YAML may differ.
- **Checkpoint metadata:** nine non-empty weight files totaling 13,105,834,810 bytes (~13.1 GB), plus YAML configs, `pipeline.yaml` and a zero-byte `ss_encoder.safetensors` placeholder at the pinned Hub tree. No local hashes exist.

### SAM 3D Body

- **Inputs:** single RGB/BGR image; optional `xyxy` person boxes, masks, 3×3 camera intrinsics, and `inference_type` (`full`, `body`, `hand`). Demo defaults to ViTDet detector (Detectron2 commit `a1ce2f9`), SAM2 segmentor and MoGe2 FOV estimator (`Ruicheng/moge-2-vitl-normal`); SAM3 and manual boxes are supported alternatives. Without boxes/detector the full image is one box. Without intrinsics, default `fx=fy=sqrt(H²+W²)` with image-center principal point. Top-down affine crop size and normalization are in gated `model_config.yaml`.
- **Outputs:** per-person dictionary with `bbox`, `focal_length`, MHR70 `pred_keypoints_3d`/`pred_keypoints_2d`, `pred_vertices`, `pred_cam_t`, pose/global rotation, body/hand/scale/shape/expression parameters, `pred_joint_coords`, `pred_global_rots`, `mhr_model_params`, optional mask, and left/right hand boxes for `full` inference. Source defines 70 MHR keypoints and a 36,874-triangle face topology; exact coordinate-frame/unit conventions still need verification.
- **Architecture and runtime:** encoder-decoder with DINOv3-H+ (840M) or ViT-H (631M) backbone, separate body and hand decoders, camera/perspective projection head, MHR parametric outputs, and optional keypoint/mask prompting. Python 3.11, PyTorch, PyTorch Lightning/OpenCV/timm/Hydra stack, Detectron2, optional MoGe/SAM2/SAM3. Demo selects CUDA when available; estimator moves batches to CUDA.
- **Checkpoint metadata:** DINOv3-H+ `model.ckpt` 2,109,129,346 bytes; ViT-H `model.ckpt` 1,691,205,237 bytes; both repositories include `assets/mhr_model.pt` 696,110,248 bytes and a ~1.5 KB `model_config.yaml` (contents gated). No local hashes exist.

### Unknowns and exclusions

- No graph/export boundary exists for either subfamily; multi-stage generative/sparse 3D ops, mesh/Gaussian decoding, backbone/decoder/MHR skinning and helper models all need a runtime feasibility spike.
- No first subfamily or bounded slice is selected; no local reference fixture, input/output tensor hash, tolerance, target hardware, runtime, precision, memory or latency budget exists.
- Gated `pipeline.yaml`/`model_config.yaml` contents, exact checkpoint LFS hashes and per-variant model settings were not readable without access.
- No task-quality protocol is defined; upstream 32 GB VRAM prerequisite and benchmark tables are upstream context, not lab measurements. Long workflows, multi-object alignment, texture baking, layout optimization, prompt/hand loops, quantization and product integration are deferred.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `sam3d` under `case-studies/sam3d`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Both code repositories, all three gated checkpoint repositories, the MHR dependency and the SAM License/access boundary are pinned with 2027-01-02 access date; restrictions and gating are explicit. | [sources](sources.md), case-study `README.md` |
| R3 | Contract snapshot records observable inputs, outputs, runtime prerequisites and unknowns for both subfamilies without claiming local validation. | This packet, case-study `README.md` |
| R4 | License/access boundary is accepted for intended use, and one subfamily plus one bounded slice with predeclared scope, reference fixture and tolerances is selected. | Pending; requires a new dated packet |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence. | Pending; requires Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, GPU-memory and any task-quality measurements are recorded separately, with hardware, input, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ unit-correctness, upstream numerical parity, dataset accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
