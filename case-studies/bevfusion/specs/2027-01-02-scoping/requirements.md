# Requirements — BEVFusion case-study scoping

Date: 2027-01-02
Model and upstream revision: `mit-han-lab/bevfusion@326653dc06e0938edf1aae7d01efcd158ba83de5` (2024-07-30; repository archived 2025-01-12), paper `arXiv:2205.13542` (ICRA 2023), Dropbox checkpoint links from the upstream README/`tools/download_pretrained.sh`, and external NVIDIA `Lidar_AI_Solution@7c1623f234d5a9794fd862c9456f68f87ae7b900` CUDA-BEVFusion reference.
Question this change answers: What is pinned about BEVFusion's upstream inference contract across its detection and BEV segmentation variants, and what must be proven before choosing a C++ implementation slice?

## Scope

**In scope:** open and register the `bevfusion` case study covering nuScenes 3D detection and BEV map segmentation (camera-only, LiDAR-only and fusion variants, plus the existence of camera+radar configs); pin the archived upstream repository commit, paper, Dropbox checkpoint links and external NVIDIA deployment reference; record the observable input/output surface, preprocessing, runtime prerequisites, export boundary and unknowns; identify the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** downloading checkpoints or nuScenes data/maps, implementing C++ code, porting preprocessing/postprocessing/depth-map/voxelization/BEV-pooling/attention logic, correcting upstream export scripts, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime/task/variant, running parity/accuracy/performance tests, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

### Tasks, configs and upstream claims

- **Config system:** hierarchical torchpack YAML loaded recursively from directory-parent defaults (`configs.load(path, recursive=True)`), not MMDetection3D `_base_` inheritance. Leaf files like `convfuser.yaml` contain overrides only.
- **nuScenes detection:** fusion config `configs/nuscenes/det/transfusion/secfpn/camera+lidar/swint_v0p075/convfuser.yaml` (README claim: mAP 68.52, NDS 71.38; `bevfusion-det.pth`), camera-only config `configs/nuscenes/det/centerhead/lssfpn/camera/256x704/swint/default.yaml` (35.56/41.21; `camera-only-det.pth`), LiDAR-only config `configs/nuscenes/det/transfusion/secfpn/lidar/voxelnet_0p075.yaml` (64.68/69.28; `lidar-only-det.pth`). Ten nuScenes object classes.
- **nuScenes BEV map segmentation:** fusion config `configs/nuscenes/seg/fusion-bev256d2-lss.yaml` (README claim: mIoU 62.95; `bevfusion-seg.pth`), camera-only config `configs/nuscenes/seg/camera-bev256d2.yaml` (57.09; `camera-only-seg.pth`), LiDAR-only config `configs/nuscenes/seg/lidar-centerpoint-bev128.yaml` (48.56; `lidar-only-seg.pth`). Six map classes (`drivable_area`, `ped_crossing`, `walkway`, `stop_line`, `carpark_area`, `divider`) and the nuScenes map extension are required.
- README also reports nuScenes test detection metrics (BEVFusion 70.23/72.88, BEVFusion-e 74.99/76.09, BEVFusion-base* 71.72/73.83) and Waymo test metrics (82.72/81.35/77.65/76.33). These and the NVIDIA CUDA-BEVFusion "25 FPS on Jetson Orin" claim are upstream context with unstated lab hardware/batch/precision/timing.

### Inputs and preprocessing

- **LiDAR points:** 5 dimensions (`load_dim=5`, `use_dim=5`), 32-beam reduction (`reduce_beams=32`), keyframe plus up to 9 sweeps (`sweeps_num=9`, `pad_empty_sweeps=true`, `remove_close=true`); sweeps transformed by `sensor2lidar_rotation/translation`, dimension 4 overwritten with timestamp delta (0 keyframe); test `GlobalRotScaleTrans` is identity (`lidar_aug_matrix` identity) and points are range-filtered.
  - Detection fusion: `point_cloud_range = [-54,-54,-5,54,54,3]`, `voxel_size = [0.075,0.075,0.2]`, `max_num_points=10`, `max_voxels=[120000,160000]`, sparse shape and grid `[1440,1440,41]`.
  - Segmentation fusion: `point_cloud_range = [-51.2,-51.2,-5,51.2,51.2,3]`, `voxel_size = [0.1,0.1,0.2]`, `max_num_points=10`, `max_voxels=[90000,120000]`, sparse shape `[1024,1024,41]`.
- **Cameras:** six nuScenes ring images loaded as PIL RGB by `LoadMultiViewImageFromFiles`. Test `ImageAug3D`: `final_dim=[256,704]`, `resize = mean(augment2d.resize[1]) = 0.48`, `resize_dims=(int(W*0.48), int(H*0.48))`, bottom crop `newH - final_height`, horizontally centered crop, no flip/rotation, PIL resize/crop; `img_aug_matrix` records the 4×4 post affine. `ImageNormalize` applies torchvision `ToTensor()` + `Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` to RGB `[0,1]`.
- **Calibration metadata:** `camera_intrinsics` 4×4 (3×3 embedded), `camera2ego` 4×4, `camera2lidar` 4×4, `lidar2ego` 4×4, `lidar2camera` 4×4, `lidar2image` 4×4, `img_aug_matrix` 4×4 and `lidar_aug_matrix` 4×4 (identity at test).
- **LiDAR depth maps (`depths`):** test pipeline `GTDepth(keyframe_only=true)` projects keyframe LiDAR points through `lidar2image` and `img_aug_matrix`, clamps z to ≥ `1e-5`, and writes camera depth into a zero-initialized `[N,H,W]` tensor at rounded pixel coordinates (last write in point order; no explicit nearest-depth reduction in this pipeline). Fusion detection uses `DepthLSSTransform` with this guidance; camera-only/segmentation use `LSSTransform` without it.
- **BEV view transform:** detection fusion `DepthLSSTransform`: `in_channels=256`, `out_channels=80`, `feature_size=(32,88)`, x/y `[-54,54,0.3]` (360×360 before downsample 2 → 180×180), z `[-10,10,20]`, depth `[1.0,60.0,0.5]` (118 bins). Segmentation fusion `LSSTransform`: `in_channels=256`, `out_channels=80`, x/y `[-51.2,51.2,0.4]` (256×256 → 128×128 after downsample 2), z `[-10,10,20]`, depth `[1.0,60.0,0.5]`. Both lift multi-view features with custom BEV pooling and collapse Z.
- **Source inconsistency:** `DepthLSSTransform` inherits `BaseDepthTransform` defaults `height_expand=True`, `depth_input='scalar'`, `add_depth_features=True`, yielding a 6-channel depth tensor before `dtransform`'s first conv expects 1 channel; no config override was found in the inspected chain. This must be confirmed by a pinned upstream run.

### Model and outputs

- **Camera encoder:** Swin-Tiny (`embed_dims=96`, `depths=[2,2,6,2]`, `out_indices=[1,2,3]`, Swin ImageNet init URL) + `GeneralizedLSSFPN` (256 channels) + `LSSTransform`/`DepthLSSTransform` (80-channel BEV).
- **LiDAR encoder:** custom `Voxelization`/`DynamicScatter` extension + `SparseEncoder` with vendored spconv fork (`SubMConv3d`/`SparseConv3d`, `SparseBasicBlock`) + dense conversion.
- **Fuser/decoder:** `ConvFuser` (`in_channels=[80,256]`, `out_channels=256`, 3×3 conv + BN + ReLU) concatenates camera and LiDAR BEV features; `SECOND` + `SECONDFPN` decoder produces 512-channel BEV for fusion detection/segmentation. Camera-only detection uses `GeneralizedResNet` + `LSSFPN` to 256 channels; camera-only segmentation uses a similar decoder.
- **Detection output:** `TransFusionHead` with `num_proposals=200`, `hidden_channel=128`, 10 classes, 1 decoder layer, 8 heads, `nms_kernel_size=3`, `TransFusionBBoxCoder`, `post_center_range=[-61.2,-61.2,-10,61.2,61.2,10]`, `score_threshold=0.0`. `get_bboxes` yields LiDAR-coordinate boxes `[x,y,z,dx,dy,dz,yaw,vx,vy]`, scores, labels; fusion detection config has `nms_type=null` so no NMS runs in the head.
- **Segmentation output:** `BEVSegmentationHead` input 512 channels for fusion (256 camera-only), `BEVGridTransform` samples input scope `[-51.2,51.2,0.8]` (128×128) to output scope `[-50,50,0.5]` (200×200), two 3×3 conv blocks + 1×1 conv to 6 classes, eval returns sigmoid probabilities. `BEVFusion.forward` returns per-sample `boxes_3d/scores_3d/labels_3d` and/or `masks_bev` (plus `gt_masks_bev`). `NuScenesDataset.format_results` writes `results_nusc.json`; `evaluate` supports nuScenes detection maps/NDS and BEV map IoU over thresholds `[0.35..0.65]`.

### Runtime and export boundary

- **Environment:** Docker `nvidia/cuda:11.3.1-devel-ubuntu20.04`, Python 3.8, PyTorch 1.10.1/torchvision 0.11.2/CUDA 11.3, Pillow 8.4.0, torchpack, mmcv 1.4.0/mmcv-full 1.4.0/mmdet 2.20.0, nuscenes-devkit, mpi4py 3.0.3, numba 0.48.0, OpenMPI packages; README lists OpenMPI 4.0.4 and `python setup.py develop`.
- **Native extensions:** `setup.py` compiles `bev_pool_ext` (CPU+CUDA), vendored `sparse_conv_ext`, `voxel_layer`, `iou3d_cuda`, `roiaware_pool3d_ext`, `ball_query_ext`, `knn_ext`, `assign_score_withk_ext`, `group_points_ext`, `interpolate_ext`, `furthest_point_sample_ext`, `gather_points_ext`; CUDA arches sm_70/75/80/86 and ROCm/HIP support in the last commit. `tools/test.py` initializes distributed CUDA processes and moves the model to GPU; no CPU inference path documented.
- **Export status:** `tools/export.py` is incomplete/unproven: it monkey-patches `model.forward = partial(model.forward_test, ...)` but no `forward_test` exists on `BEVFusion`/`Base3DFusionModel`; it repeats the first camera image six times; it imports `onnxsim` (not in environment files); custom CUDA BEV pooling/spconv/voxelization have no demonstrated ONNX/TensorRT lowering. The README's TensorRT deployment is the separate NVIDIA CUDA-BEVFusion project (`Lidar_AI_Solution@7c1623f2`), not this repository's export path.
- **Tests/hygiene:** no automated `tests/` suite or upstream CI; only `mmdet3d/ops/spconv/test_utils.py` helper. Repository archived read-only; old dependency pins; no binaries/checkpoints tracked.

### Unknowns and exclusions

- No checkpoint, nuScenes data/map extension, upstream run, fixture, tensor hash, output comparison, tolerance, target hardware, precision, memory or latency budget exists.
- No task family, variant or bounded slice is selected. Checkpoint terms are not separately stated; nuScenes/map terms and inherited third-party notices are not reviewed.
- No graph/export boundary exists for vendored spconv, custom CUDA voxelization/BEV pooling/iou/roiaware ops, multi-view geometry, LiDAR depth maps, ConvFuser or heads; `tools/export.py` is broken/incomplete. Whether external NVIDIA CUDA-BEVFusion is useful as an implementation reference is unassessed.
- Upstream README metrics, NVIDIA 25 FPS claim, checkpoint byte sizes from HTTP metadata and paper claims are external context, not lab measurements; no task-quality protocol is defined.
- `CMakeLists.txt` is an empty configuration scaffold only.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `bevfusion` under `case-studies/bevfusion`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Archived upstream commit, paper, Dropbox checkpoint links/sizes, external NVIDIA CUDA-BEVFusion reference and Apache-2.0 code/asset terms gap are pinned with 2027-01-02 access date. | [sources](sources.md), case-study `README.md` |
| R3 | Contract snapshot records task/config variants, nuScenes detection and map-segmentation inputs/preprocessing, model architecture/outputs, custom CUDA/spconv/export boundary and unknowns without claiming local validation. | This packet, case-study `README.md` |
| R4 | Asset terms are accepted for intended use and one task/variant plus one bounded nuScenes slice with a frozen reference fixture (images, points, calibration, depth maps, map masks if applicable, raw outputs, hashes) and tolerances is selected; pinned environment or migration plan is recorded. | Pending; requires a new dated packet |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence, including custom CUDA/spconv/BEV pooling work and any graph split or external deployment reference decision. | Pending; requires a Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, memory and any nuScenes detection/segmentation quality measurements are recorded separately, with hardware, input, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ unit-correctness, upstream numerical parity, dataset accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
