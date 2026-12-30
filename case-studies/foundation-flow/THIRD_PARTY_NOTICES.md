# Third-Party Notices

The original C++20 port, applications, scripts, tests, and documentation in this repository are
licensed under the MIT License in [`LICENSE`](LICENSE) (Copyright (c) 2026 Francesco Oliva).

This project is an independent C++ inference port of
[FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow) (upstream commit
`62f8dfbddf5872aba05513385640edcb49d37aca`). FoundationFlow itself, its model checkpoint, and
materials derived from them remain governed by NVIDIA's license, reproduced in
[`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`](LICENSES/FoundationFlow-NVIDIA-LICENSE.txt);
that upstream license does not apply to this repository's original C++ code. Other third-party
code, model weights, and data remain under their own licenses, as listed below.

## Upstream references and third-party components

| Upstream project and revision | License and copyright | Use in this repository |
|---|---|---|
| [FoundationFlow](https://github.com/nvidia-isaac/FoundationFlow) @ `62f8dfbddf5872aba05513385640edcb49d37aca` | NVIDIA License, full text in `LICENSES/FoundationFlow-NVIDIA-LICENSE.txt` (applies to upstream FoundationFlow, not to this port's original MIT-licensed C++ code). Copyright (c) 2026-Present, NVIDIA Corporation & affiliates | Model architecture, config/tensor contracts, and behavior implemented by the C++ port (`src/models/**`, `src/core/**`, `include/foundationflow/**`, `apps/**`); reference oracle (`reference/generate_reference.py`) imports upstream Python code; offline converter (`deploy/convert_checkpoint.py`); benchmark/evaluation protocols described in `docs/` |
| [DINOv3](https://github.com/facebookresearch/dinov3) @ `6876159a11b4df116f30f667f8c9888617df0751` | DINOv3 License (full text in `LICENSES/DINOv3-LICENSE.md`). Copyright (c) Meta Platforms, Inc. and affiliates | Inference-only ViT/axial-RoPE implementation in `src/models/dinov3.cpp`; the FoundationFlow checkpoint embeds Meta's DINOv3 ViT-L/16 LVD-1689M weights unmodified under `backbone.dinov3.vit.*` |
| [RAFT-3D](https://github.com/princeton-vl/RAFT-3D) @ `877eb806cd0261ec828c684b41ecdb2490dccbb3`, as modified in [MS-RAFT-3D](https://github.com/cv-stuttgart/MS-RAFT-3D) @ `418af6b342135231fc9bc1c42ea911998f100bbe` | BSD 3-Clause. Copyright (c) 2020, Princeton Vision & Learning Lab; Copyright (c) 2025 Jakob Schmid | Correlation sampling, convex upsampling and ConvGRU update-block algorithms ported to `src/models/decoder.cpp` |
| [flow_library](https://github.com/cv-stuttgart/flow_library) @ `8454aed75172b230304ea9942b95626b99106534` | MIT. Copyright (c) 2022 Lukas Mehl | Flow/disparity I/O conventions referenced by the offline reference and benchmark tooling |
| [spring_utils](https://github.com/cv-stuttgart/spring_utils) @ `9e9ff9198d8f756a30fa9a81246d461f6c171d0e` | MIT. Copyright (c) 2023 Computer Vision Group | Spring dataset layout/intrinsics conventions referenced by offline tooling |

## Model weights and checkpoints

The upstream `foundationflow_v1.pth` checkpoint and the converted
`foundationflow_v1.safetensors` file are **not bundled** in this repository; they are downloaded
and converted locally. The checkpoint is distributed by NVIDIA under the NVIDIA License
(`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`) and includes Meta's DINOv3 ViT-L/16 weights
under the DINOv3 License (full text in `LICENSES/DINOv3-LICENSE.md`). Review both licenses
before use or redistribution.

## Data and media included in this repository

| Files | Source and license |
|---|---|
| `tests/fixtures/demo_640_fp32/` | Reference tensors generated from the upstream FoundationFlow PyTorch oracle and the DROID demo pair (DROID data CC BY 4.0; see below). Reference tensors are derivative outputs of upstream NVIDIA code/weights, under the upstream NVIDIA License (`LICENSES/FoundationFlow-NVIDIA-LICENSE.txt`); not for commercial use. |
| `evidence/showcase/` (showcase manifest, logs, parity reports; generated video/panels/raw outputs kept outside Git) | Generated from representative samples of KITTI 2015 (cvlibs.net), Spring (DaRUS doi:10.18419/darus-3376), ADT-Flow / Project Aria ADT (Project Aria terms), Dynamic Replica (CC BY-NC 4.0), Panoptic Studio / TAPVid-3D (Panoptic Studio terms; TAPVid-3D), and DROID-Flow (DROID CC BY 4.0). Rendered panels/video embed frames from those sources; raw `.npy` outputs are derivative model outputs. Showcase artifacts are for non-commercial research demonstration only and remain subject to each source dataset's license. |
| `evidence/sequence_showcase/` (30 s real-sequence manifest, logs, parity and benchmark reports; generated video/panels/raw outputs kept outside Git) | Real consecutive sequences from KITTI raw `2011_09_26_drive_0014` (cvlibs.net), Spring train scenes `0012`/`0015`/`0032`/`0039`/`0017` (DaRUS doi:10.18419/darus-3376), Project Aria MPS public `sample.vrs` camera-rgb stream (Project Aria terms), Dynamic Replica valid left-camera sequences `06dcf6-3_obj_source_left`/`0cde48-3_obj_source_left`/`151c87-3_obj_source_left` (CC BY-NC 4.0), Panoptic Studio activities `basketball`/`boxes`/`football`/`juggle`/`softball`/`tennis` from the Dynamic 3D Gaussians release (Panoptic Studio/TAPVid terms), and DROID raw 1.0.1 left-eye stereo episodes `IRIS+85a5958f+2023-07-05-14h-49m-05s`, `AUTOLab+84bd5053+2023-10-07-19h-19m-26s`, and `ILIAD+7ae1bcff+2023-06-04-19h-27m-24s` (DROID CC BY 4.0). Offline demo depth inputs use Depth Anything V2 Metric Small (`depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf`, Apache-2.0; weights not bundled). Rendered panels/video embed frames from those sources; raw model outputs are derivative works and remain subject to the source and upstream NVIDIA terms. Showcase artifacts are for non-commercial research demonstration only; source datasets are not redistributed beyond rendered/derived evidence. |
| `scripts/showcase_depth.py`, depth maps in evidence outputs | Offline demo prep uses Depth Anything V2 Metric Small (`depth-anything/Depth-Anything-V2-Metric-{Indoor,Outdoor}-Small-hf`, Apache-2.0); model weights are not bundled. |

Generated showcase media (MP4, JPG panels/contact sheets) and large raw-output evidence
archives are not committed to Git and have been purged from Git history; they are not
distributed as GitHub release assets. The showcase video is hosted on
[YouTube](https://www.youtube.com/watch?v=bB128nS1a-U). The legacy archives
(`showcase_evidence_pack.tar.gz`, `sequence_evidence_pack_legacy_17pairs.tar.gz`) and the
compact archive `long_sequence_evidence_pack.tar.gz` remain subject to the same non-commercial
research demonstration and source-dataset terms described above.

The DROID demo pair (`assets/demo/` in upstream FoundationFlow; frames 158/159 of episode
`IRIS+7dfa2da3+2023-04-27-15h-52m-57s`, camera 29838012) is from the DROID dataset
(https://droid-dataset.github.io/), licensed under CC BY 4.0
(Khazatsky et al., "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset", RSS 2024).
FoundationStereo depth and benchmark construction details are from NVIDIA FoundationFlow.

## Dependencies and tools installed separately (not bundled)

| Package / tool | License | Used for |
|---|---|---|
| PyTorch / LibTorch, torchvision | BSD 3-Clause | C++ inference and upstream reference runs |
| OpenCV | Apache 2.0 | Image I/O, preprocessing, offline visualization |
| GoogleTest | BSD 3-Clause | C++ unit tests |
| [nlohmann/json](https://github.com/nlohmann/json) | MIT | Parsing the model config JSON in the C++ engine (and safetensors headers/indexes internally in safetensors-io) |
| [safetensors-io](https://github.com/olibartfast/safetensors-io) | MIT | C++ safetensors reader/writer and LibTorch adapter (`stio::core`, `stio::torch`) |
| CMake, Ninja | BSD 3-Clause / Apache 2.0 | Build system |
| NumPy | BSD 3-Clause | Offline scripts |
| Pillow | MIT-CMU | Offline sample decoding/rendering |
| Hugging Face `transformers`, `safetensors`, `huggingface_hub` | Apache 2.0 | Offline depth prep, checkpoint download and conversion |
| `projectaria_tools` | Apache 2.0 | Offline decoding of the Project Aria ADT test VRS |
| FFmpeg | LGPL/GPL (system build) | Showcase video encoding |
| Depth Anything V2 (Metric Small) | Apache 2.0 | Offline metric depth prep for showcase samples and optional runtime ONNX / native TensorRT 11 depth frontend |
| Depth Anything V3 (`DA3Metric-Large`) | Apache 2.0 | Optional runtime metric-depth ONNX / native TensorRT 11 frontend (external export/weights not bundled) |
| FoundationStereo (`23-51-11`) | NVIDIA License (non-commercial) | Optional runtime stereo-depth ONNX / native TensorRT 11 frontend for rectified stereo inputs (external export/weights not bundled) |
| ONNX Runtime | MIT | Optional C++ runtime inference for switchable depth backends |
| NVIDIA TensorRT | TensorRT Software License Agreement (NVIDIA; not bundled) | Optional native TensorRT 11 engine backends for the fetched depth libraries (`FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON` in external mode); pre-staged by the user |
| [olibartfast/depth-anything-v2-cpp-inference](https://github.com/olibartfast/cpp-inference-lab/tree/db01b58e06b05e9c30c937b0055331eed7eda5ee) @ `db01b58` | MIT | Optional FetchContent library for the DA V2 metric ONNX Runtime or native TensorRT 11 backend (`FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`, optionally `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`) |
| [olibartfast/depth-anything-3-cpp-inference](https://github.com/olibartfast/cpp-inference-lab/tree/d9f8b3fd4fd15372774f555d25fb86ce8bc257c3) @ `d9f8b3f` | MIT | Optional FetchContent library for the DA3 metric ONNX Runtime or native TensorRT 11 backend (`FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`, optionally `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`) |
| [olibartfast/foundation-stereo-cpp-inference](https://github.com/olibartfast/cpp-inference-lab/tree/fe39e25d34285d707126f4e6dc130d5b8a4eac06) @ `fe39e25` | MIT | Optional FetchContent library for the FoundationStereo ONNX Runtime or native TensorRT 11 backend (`FOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON`, optionally `FOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON`) |

The runtime depth frontend follows the documented model I/O contracts of
[Depth Anything 3 in cpp-inference-lab](https://github.com/olibartfast/cpp-inference-lab/tree/main/case-studies/depth-anything-3)
and [neuriplo/neuriplo-tasks](https://github.com/neuriplo/neuriplo-tasks/tree/main/include/neuriplo/tasks/depth_estimation)
without vendoring their code or weights. The opt-in external FetchContent mode fetches fixed
commits of the three MIT-licensed C++ wrapper projects above; their `LICENSE` files remain in
the corresponding project directories in the lab. Benchmark data sources and optional tools
(FoundationStereo, MegaSaM/TAPIP3D, SAM 2, MuJoCo, Open3D, trimesh, OmegaConf, Abseil) are
installed separately under their own licenses and are not bundled here. Dataset samples are
subject to the license of each source dataset.

## Third-party license texts

## RAFT-3D

```
BSD 3-Clause License

Copyright (c) 2020, Princeton Vision & Learning Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## MS-RAFT-3D

```
Copyright (c) 2025 Jakob Schmid. All Rights Reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

 1. Redistribution of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.

 2. Redistribution in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

 3. Neither the name of the copyright holder nor the names of its contributors
    may be used to endorse or promote products derived from this software without
    specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.

You acknowledge that this software is not designed, licensed or intended for use
in the design, construction, operation or maintenance of any military facility.
```

## flow_library

```
MIT License

Copyright (c) 2022 Lukas Mehl

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## spring_utils

```
MIT License

Copyright (c) 2023 Computer Vision Group

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
