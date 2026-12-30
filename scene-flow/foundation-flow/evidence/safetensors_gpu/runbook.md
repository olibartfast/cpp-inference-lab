# Safetensors end-to-end CUDA validation (2026-12-29)

Objective: verify the safetensors weight conversion and C++ LibTorch CUDA inference pipeline
end-to-end on a temporary NVIDIA RTX A6000, using the access-restricted `foundationflow_v1.pth`
checkpoint and the 640×352 demo pair. Both `ff_demo` and `ff_batch` were run.

## Environment

- Temporary cloud instance type `A6000`: NVIDIA RTX A6000 48 GB,
  driver 595.91.07, CUDA 12.8, 12 vCPU, 62 GiB host RAM.
- C++ build: Release, `-Werror`, LibTorch/PyTorch `2.8.0+cu128`, CMake 3.22.1, g++ 11.4.0;
  `nlohmann_json` 3.10.5 found as a system package (`nlohmann-json3-dev`).
- Offline conversion: Python 3.10.12, `torch 2.8.0+cu128`, `safetensors 0.8.0`.
- Checkpoint: `foundationflow_v1.pth`, SHA-256
  `6e07176e01a659e5598d3b6a465dab65d247c2810aee8187c4d238a3d73f6389`.
- Converted file: `foundationflow_v1.safetensors` (1209.8 MiB, 466 tensors), SHA-256 on the
  temporary cloud host `c1ecd8561fdefa756bd9637c96970f591e10eed9dbc60ab58d5a9e89e6e31f99`.
- Inputs: 640×352 demo pair (`image1.png`, `image2.png`, `depth1.npy`, `depth2.npy`,
  `intrinsics.txt`, depth scale 2.0); reference arrays from the CPU FP32 fixture
  (`tests/fixtures/demo_640_fp32/{flow2d,inverse_depth_change,flow3d,depth2}.npy`).

## Commands

`$WORK` denotes the temporary cloud host work directory; raw logs use the same placeholder.
Temporary host identifiers are redacted as `<temporary-host>`.

```bash
# Build with Torch CUDA and system nlohmann_json
cmake -S $WORK/ff -B $WORK/ff/build-engine -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOUNDATIONFLOW_WITH_TORCH=ON -DFOUNDATIONFLOW_BUILD_TESTS=ON -DFOUNDATIONFLOW_WERROR=ON ...
cmake --build $WORK/ff/build-engine -j4
ctest --test-dir $WORK/ff/build-engine --output-on-failure

# Convert the access-restricted checkpoint to safetensors
$WORK/ffenv/bin/python $WORK/ff/deploy/convert_checkpoint.py \
  --checkpoint $WORK/checkpoints/foundationflow/foundationflow_v1.pth \
  --out $WORK/checkpoints/foundationflow/foundationflow_v1.safetensors --overwrite

# Single-pair demo: one internal warmup + 3 timed CUDA runs
/usr/bin/time -v $WORK/ff/build-engine/ff_demo \
  --weights $WORK/checkpoints/foundationflow/foundationflow_v1.safetensors \
  --image1 $WORK/assets/inputs/image1.png --image2 $WORK/assets/inputs/image2.png \
  --depth1 $WORK/assets/inputs/depth1.npy --depth2 $WORK/assets/inputs/depth2.npy \
  --intrinsics $WORK/assets/inputs/intrinsics.txt --depth-scale 2.0 --device cuda \
  --repeats 3 --out-dir $WORK/out/demo_out

# Batch CLI on the same pair
/usr/bin/time -v $WORK/ff/build-engine/ff_batch \
  --weights $WORK/checkpoints/foundationflow/foundationflow_v1.safetensors \
  --jobs $WORK/out/jobs.tsv --out-root $WORK/out/batch_out --device cuda \
  --log $WORK/out/batch_job.log
```

GPU memory was sampled with `nvidia-smi --query-gpu=memory.used` during each process; host peak
RSS came from `/usr/bin/time -v`.

## Results

- Build and tests: `-Werror` build succeeded; `UnitTests` 1/1 passed (36 GoogleTest cases).
- Conversion: 466 tensors, 1209.8 MiB; `safetensors` file readable by the C++ loader.
- `ff_demo` CUDA with safetensors: runs **871 / 872 / 917 ms**, median **872 ms** (includes one
  internal warmup before the 3 timed runs); host max RSS **1719.1 MiB**; peak GPU memory
  **4194 MiB**; exit 0.
- Parity vs CPU reference fixture: `flow2d` MAE **1.7326e-4 px** (median 7.96e-5, max 0.1285),
  `inverse_depth_change` MAE 5.52e-6, `flow3d` MAE 5.13e-7, `depth2` MAE 7.00e-7; all finite.
  This matches the earlier LibTorch CUDA baseline (`evidence/runtime_comparison/hybrid_comparison/parity.json`),
  confirming tensor values are unchanged by the safetensors conversion.
- `ff_batch` CUDA with safetensors: one job (`demo_pair`) succeeded in 1822 ms, host max RSS
  **1708.8 MiB**, peak GPU memory **4158 MiB**; all four outputs are **bit-identical** to the
  `ff_demo` outputs (`batch_vs_demo` exact=true). `parity.json` has the full results.

## Teardown

All logs, metadata, and parity JSON were copied locally before deletion. The temporary cloud GPU
instance from this run was deleted immediately after copy-back on 2026-12-29 and confirmed gone
from the cloud instance list. No weights or model binaries are stored in Git.
