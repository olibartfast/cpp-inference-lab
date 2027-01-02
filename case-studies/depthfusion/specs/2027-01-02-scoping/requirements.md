# Requirements — DepthFusion case-study scoping

Date: 2027-01-02
Model and upstream revision: `Mingqj/DepthFusion@07ecbd638c2e533e20da26a3cefff2615d4e7488` (2025-05-13), paper `arXiv:2505.07398`, checkpoint links from the upstream README (`DepthFusion-Light`, `DepthFusion-Base`, `DepthFusion-Large` Google Drive files).
Question this change answers: What is pinned about DepthFusion's upstream inference contract, variants, nuScenes LiDAR-camera inputs and depth-map preprocessing, and what must be proven before choosing a C++ implementation slice?

## Scope

**In scope:** open and register the `depthfusion` case study covering the Light, Base and Large nuScenes 3D detection configs; pin the upstream repository commit, paper and Google Drive checkpoint links; record the observable input/output surface, runtime prerequisites, export boundary and unknowns; identify the next gates; add a model-local CI workflow for the empty scaffold.

**Out of scope:** downloading checkpoints or nuScenes data, implementing C++ code, porting preprocessing/postprocessing/LiDAR-depth projection/voxelization/attention logic, exporting ONNX/TensorRT/LibTorch graphs, selecting a runtime or variant, running parity/accuracy/performance tests, and proposing a product integration candidate. Those require later dated packets.

## Contract snapshot

### Variants and upstream claims

- **DepthFusion-Light:** `configs/depthfusion/depthfusion-light.py`, ResNet18 backbone, `CustomFPN`, input 256×704, `DepthFusionTinyHead`, `num_proposals=200`, `num_proposals_test=300`. Upstream README claims mAP 69.8, NDS 73.3, latency 72.4 ms, 13.8 FPS.
- **DepthFusion-Base:** `configs/depthfusion/depthfusion-base.py`, ResNet50 backbone, `CustomFPN`, input 320×800, `DepthFusionTinyHead`, `num_proposals=200`, `num_proposals_test=300`. Upstream README claims mAP 71.2, NDS 74.0, latency 114.9 ms, 8.7 FPS.
- **DepthFusion-Large:** `configs/depthfusion/depthfusion-large.py`, mmdet SwinTransformer Tiny, `GeneralizedLSSFPN`, input 384×1056, `DepthFusionLargeHead`, `num_proposals=200`, `num_proposals_test=400`. Upstream README claims mAP 72.3, NDS 74.4, latency 175.4 ms, 5.7 FPS.
- The upstream README table links a missing `depthfusion-tiny.py` for Light and its commands use misspelled `depthfuison-*` paths with a leading slash. The README numbers do not state hardware, batch size, precision or timing method and are upstream context only. `tools/test.py` applies `num_proposals_test` only when `cfg.model.type == 'DAL'`, not for `DepthFusion`.

### Inputs and preprocessing

- **Dataset:** nuScenes `v1.0-trainval`, 10 classes (`car`, `truck`, `construction_vehicle`, `bus`, `trailer`, `barrier`, `motorcycle`, `bicycle`, `pedestrian`, `traffic_cone`). `tools/create_data_bevdet.py` creates `bevdetv3-nuscenes` infos, augmenting nuScenes annotations (`ann_infos`), and a ground-truth database; it and `tools/analysis_tools/vis.py`, the data configs, data loaders and `NuScenesDataset._evaluate_single` contain hard-coded absolute `/opt/data/...` paths. `vis.py` expects a different `full-bevdetv3-nuscenes_infos_*.pkl` filename than the generator writes.
- **LiDAR points:** nuScenes keyframe plus up to 10 sweeps (`sweeps_num=10`), 5 dimensions (`load_dim=5`, `use_dim=[0,1,2,3,4]`), `pad_empty_sweeps=True`, `remove_close=True` (removes points with `|x|<1` and `|y|<1`). Sweeps are transformed by `sensor2lidar_rotation/translation`; dimension 4 is overwritten with sweep timestamp delta (0 for the keyframe); `ToEgo` transforms points to the `CAM_FRONT` ego frame; test `BEVAug` is identity.
- **LiDAR depth map:** `PointToMultiViewDepthFusion` projects augmented points into each camera with `cam_intrinsic`, `sensor2ego`, `ego2global`, `post_rot` and `post_trans`, rounds to pixels at full image resolution (`downsample=1`), filters in-bounds pixels with camera depth in `[1.0, 60.0)`, and keeps the nearest point per pixel (sorted by pixel rank plus `depth / 100`). The test pipeline includes `gt_depth` in `Collect3D`; `DepthFusion.simple_test` passes `gt_depth[0]` to `img_view_transformer(depth_from_lidar=...)`, which asserts it is present.
- **Cameras and calibration:** `data_config['cams']` lists six nuScenes ring cameras and `Ncams=5`. `PrepareImageInputs.choose_cams()` samples five only in training; the test path returns all six listed cameras. `img_inputs` is a 7-tuple `(imgs, sensor2ego 4×4, ego2global 4×4, cam_intrinsic 3×3, post_rot 3×3, post_trans 3, bda 4×4)`.
- **Image preprocessing:** test `PrepareImageInputs(is_train=False, opencv_pp=True)` uses `resize = input_width / source_width + resize_test` (`resize_test=0.04`), `resize_dims = (int(source_width*resize), int(source_height*resize))`, centered horizontal crop and `newH - input_height` vertical crop, then `cv2.warpAffine(..., INTER_LINEAR)` with the composed affine. Images are opened with PIL and passed to `mmlabNormalize` with mean `[123.675, 116.28, 103.53]`, std `[58.395, 57.12, 57.375]`, `to_rgb=True` on `[0,255]` data. The exact channel order of this PIL→OpenCV→`imnormalize` sequence remains to be verified.
- **Voxelization and BEV geometry:** `point_cloud_range = [-54,-54,-3,54,54,5]`, `voxel_size = [0.075,0.075,0.2]`, `max_num_points = 10`, `max_voxels = (120000,160000)` (SPConv voxelizer selects the eval entry in eval mode), sparse shape `[41,1440,1440]`. `grid_config` x/y `[-54,54]` step `0.6`, z `[-3,5]` step `8`, depth `[1.0,60.0]` step `0.5` give a 180×180 BEV grid and 118 depth bins with image downsample 8.

### Model and outputs

- **Image branch:** ResNet18/ResNet50 + `CustomFPN` (Light/Base) or Swin-Tiny + `GeneralizedLSSFPN` (Large) produce 128-channel 1/8 image features. `LSSViewTransformer(with_depth_from_lidar=True)` encodes the 1-channel depth map with `lidar_input_net`, concatenates it with image features, predicts 118-bin softmax depth and 32-channel transform features, and lifts/splats using the custom CUDA `bev_pool_v2` extension to a 32-channel 180×180 BEV image feature.
- **LiDAR branch:** `HardSimpleVFE` (5 features) → spconv `SparseEncoder` → `SECOND` → `SECONDFPN` → 512-channel dense BEV feature.
- **Fusion head:** `DepthFusionTinyHead` for Light/Base and `DepthFusionLargeHead` for Large, both extending `TransFusionHead`; dense heatmap-driven stage with `DeformableAttention2D`, then sparse proposal/refinement with `DeformableAttention1D`, distance-matrix priors, class embeddings and bilinear image-feature sampling from 3D points. Both use `num_proposals=200`, 10 classes, `nms_kernel_size=3`; Large removes `down_lc1`/`heatmap_attention_head` and changes the distance threshold factor from 0.9 to 0.2. The head contains hard-coded `.cuda()` calls and 180×180 reshapes.
- **Outputs:** raw prediction dicts contain `center/height/dim/rot/vel/heatmap` plus `query_heatmap_score`, `dense_heatmap`, `dense_heatmap_sparse` and first-stage `*0` counterparts. `TransFusionBBoxCoder.decode` yields LiDAR-coordinate boxes with 9 values `[x,y,z,dx,dy,dz,yaw,vx,vy]` (subtracting `dz/2` to convert gravity-center height to bottom-center height), scores and labels; `get_bboxes` filters by `post_center_range = [-61.2,-61.2,-10,61.2,61.2,10]`. Config `score_threshold=0.0`, `nms_type=None`, `max_num=500` and `nms_thr=0.1` are not applied as NMS in the head path. `NuScenesDataset.format_results` emits `results_nusc.json` submissions; evaluation uses nuScenes mAP/NDS.

### Runtime and export boundary

- **Upstream environment:** Docker `nvcr.io/nvidia/tensorrt:22.07-py3`, CUDA 11.3, Python 3.8, PyTorch 1.10.0, torchvision 0.11.0 in Docker (README says 0.10.0+rocm4.1), mmcv-full 1.5.3, mmdet 2.25.1, mmsegmentation 0.25.0, local mmdet3d 1.0.0rc4, onnxruntime-gpu 1.8.1, ppl.cv 0.7.0, an unpinned `HuangJunJie2017/mmdeploy` fork, `spconv`, `pycuda` and `nuscenes-devkit`. `pip install -e .` compiles custom CUDA extension `bev_pool_v2_ext`.
- **GPU and export blockers:** voxelizer defaults to CUDA, head calls `.cuda()`, and CPU inference is warned as unsupported. `tools/convert_bevdet_to_TRT.py` is a legacy BEVDet script that appends `TRT` to create the missing `DepthFusionTRT`, asserts 128×128×1 BEV grid while DepthFusion uses 180×180×1, follows a `BEVDetTRT` path without the LiDAR depth input and DepthFusion head specifics, and requires the fork's `bev_pool_v2` TensorRT plugin. `tools/analysis_tools/benchmark_trt.py` assumes BEVDet task-head outputs. No working DepthFusion export is demonstrated.
- **Tests and repository hygiene:** no `tests/` suite or upstream CI; only inline CUDA-only `test_bev_pool_v2()` exists. Tracked `__pycache__/*.pyc` files and a prebuilt cp38 BEV pool `.so` exist in the upstream tree.

### Unknowns and exclusions

- No checkpoint or nuScenes data was downloaded, hashed or run; no local fixture, tensor hash, output comparison, tolerance, target hardware, precision, memory or latency budget exists.
- No variant or first slice is selected. Checkpoint terms are not separately stated in the repository; nuScenes terms and inherited third-party code notices are not reviewed.
- No graph/export boundary exists for the custom CUDA BEV pool, spconv sparse ops, multi-view geometry, LiDAR-depth projection, deformable attention and hard-coded CUDA/180×180 head blocks. CPU portability and the `num_proposals_test` intent remain open.
- Upstream README mAP/NDS/latency/FPS figures are unqualified upstream claims, not lab measurements; no task-quality protocol is defined.
- `CMakeLists.txt` is an empty configuration scaffold only.

## Acceptance checks

| ID | Check and passing condition | Reference/input |
| --- | --- | --- |
| R1 | Case study is registered as `depthfusion` under `case-studies/depthfusion`, with root catalog and roadmap entries and resolving evidence links. | `registry.yaml`, root `README.md`, root `specs/roadmap.md` |
| R2 | Upstream repository commit, paper and three Google Drive checkpoint links are pinned with 2027-01-02 access date; Apache-2.0 code license, checkpoint/data terms gap and hard-coded path issues are explicit. | [sources](sources.md), case-study `README.md` |
| R3 | Contract snapshot records variants/configs, nuScenes LiDAR-camera/depth-map/preprocessing inputs, model architecture/outputs, CUDA/spconv/TensorRT boundary and unknowns without claiming local validation. | This packet, case-study `README.md` |
| R4 | Asset terms are accepted for intended use and one variant plus one bounded nuScenes slice with a frozen reference fixture (images, points, calibration, depth maps, raw outputs, hashes) and tolerances is selected. | Pending; requires a new dated packet |
| R5 | Export and runtime boundary are demonstrated as feasible or explicitly blocked/deferred with recorded evidence, identifying custom CUDA/spconv/head work and any graph split. | Pending; requires a Phase 2 packet |
| R6 | C++ implementation and stage-wise upstream parity are recorded if R4–R5 pass. | Pending; not started |
| R7 | Runtime, memory and any nuScenes quality measurements are recorded separately, with hardware, input, precision and method. | Pending; not started |

## Limits

This packet claims only documentation, source pinning and tracking registration. It makes no C++ unit-correctness, upstream numerical parity, dataset accuracy, performance or integration-candidate claim. Passing R1–R3 is not admission to implementation or promotion.
