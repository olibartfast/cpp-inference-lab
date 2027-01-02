# Quick Start Checklist

Use this checklist to get started with the Optical Flow Benchmarking Framework.

## ✅ Prerequisites Check

- [ ] Docker installed (`docker --version`)
- [ ] Docker Compose installed (`docker-compose --version`)
- [ ] (Optional) NVIDIA Docker for GPU support (`nvidia-smi`)

**Run:** `./docker-test.sh` to automatically check all prerequisites

## ✅ Setup Steps

### 1. Build Docker Image

Choose one:

- [ ] **CPU-only (Recommended for testing)**
  ```bash
  ./docker-build.sh cpu
  ```
  - ⏱️ Time: 10-15 minutes
  - 💾 Size: ~2-3 GB
  - ✅ Best for: Testing, classical algorithms

- [ ] **GPU version (If you have NVIDIA GPU)**
  ```bash
  ./docker-build.sh gpu
  ```
  - ⏱️ Time: 30-60 minutes
  - 💾 Size: ~8-10 GB
  - ✅ Best for: Optical Flow, production use

- [ ] **Both versions**
  ```bash
  ./docker-build.sh both
  ```

### 2. Prepare Your Data

- [ ] Create directories (done automatically by `docker-test.sh`)
  ```bash
  mkdir -p input output models
  ```

- [ ] Copy test video/images
  ```bash
  cp /path/to/your/video.mp4 input/
  # OR
  cp /path/to/frame1.jpg input/
  cp /path/to/frame2.jpg input/
  ```

- [ ] (Optional) Copy Optical Flow model
  ```bash
  cp /path/to/optical_flow_model.pt models/
  ```

### 3. Run Container

Choose one:

- [ ] **Interactive shell (recommended for first use)**
  ```bash
  ./docker-run.sh cpu --shell
  ```

- [ ] **Docker Compose**
  ```bash
  docker-compose up -d optical-flow-cpu
  docker-compose exec optical-flow-cpu bash
  ```

## ✅ First Commands

Once inside the container:

### Step 1: Navigate to build directory
```bash
cd build
```

### Step 2: List available algorithms
```bash
./optical-flow-benchmark --list
```

Expected output:
```
Available Optical Flow Algorithms:
===================================
1. optical-flow
2. farneback
3. dis-ultrafast
4. dis-fast
5. dis-medium
6. lucas-kanade (lk)
```

### Step 3: Run a simple test

- [ ] **Process video with Farneback**
  ```bash
  ./optical-flow-benchmark -m video -a farneback \
      -v /workspace/input/video.mp4 \
      -o /workspace/output/test
  ```

- [ ] **Process image pair with Lucas-Kanade**
  ```bash
  ./optical-flow-benchmark -m image -a lucas-kanade \
      -1 /workspace/input/frame1.jpg \
      -2 /workspace/input/frame2.jpg \
      -o /workspace/output/test
  ```

### Step 4: Check output

Exit container:
```bash
exit
```

Check results on host:
```bash
ls -lh output/
```

You should see:
- `test_farneback.avi` (for video) or
- `test_lucas-kanade.jpg` (for images)

## ✅ Benchmarking

### Run Benchmark on Video

- [ ] **Compare multiple algorithms**
  ```bash
  # Inside container
  cd build
  ./optical-flow-benchmark -m benchmark \
      -a farneback \
      -a dis-fast \
      -a lucas-kanade \
      -v /workspace/input/video.mp4 \
      --csv /workspace/output/benchmark_results.csv
  ```

- [ ] **View results**
  ```bash
  # On host
  cat output/benchmark_results.csv
  ```

Expected output format:
```
============================================================
BENCHMARK COMPARISON
============================================================
Algorithm           Device    Avg Time(s) FPS       Std Dev(s)
------------------------------------------------------------
Lucas-Kanade        CPU       0.003421    292.33    0.000156
DIS-fast            CPU       0.008765    114.08    0.000423
Farneback           CPU       0.015234    65.64     0.000891
============================================================
```

## ✅ Common Tasks

### Task 1: Process Multiple Videos

```bash
# Place videos in input/
cp video1.mp4 video2.mp4 video3.mp4 input/

# Inside container, loop through videos
for video in /workspace/input/*.mp4; do
    ./optical-flow-benchmark -m video -a farneback -v "$video"
done
```

### Task 2: Compare All Classical Algorithms

```bash
./optical-flow-benchmark -m benchmark \
    -a farneback \
    -a dis-ultrafast \
    -a dis-fast \
    -a dis-medium \
    -a lucas-kanade \
    -v /workspace/input/video.mp4 \
    --csv /workspace/output/comparison.csv
```

### Task 3: Use Optical Flow (GPU required)

```bash
# Build GPU image first
./docker-build.sh gpu

# Run with GPU
./docker-run.sh gpu --shell

# Inside container
cd build
./optical-flow-benchmark -m video -a optical-flow \
    -p /workspace/models/optical_flow_model.pt \
    -v /workspace/input/video.mp4
```

### Task 4: Batch Processing with Script

```bash
# Inside container
cd build

# Create a simple script
cat << 'EOF' > batch_process.sh
#!/bin/bash
for algo in farneback dis-fast lucas-kanade; do
    echo "Processing with $algo..."
    ./optical-flow-benchmark -m video -a $algo \
        -v /workspace/input/video.mp4 \
        -o /workspace/output/result_$algo
done
EOF

chmod +x batch_process.sh
./batch_process.sh
```

## ✅ Troubleshooting

### Problem: Docker image build fails

- [ ] **Check disk space**
  ```bash
  df -h
  ```
  - Need at least 10GB free for GPU image
  - Need at least 5GB free for CPU image

- [ ] **Reduce parallel jobs**
  ```bash
  docker build --build-arg MAKEFLAGS="-j2" -f Dockerfile.cpu .
  ```

### Problem: Container exits immediately

- [ ] **Check logs**
  ```bash
  docker logs optical-flow-cpu
  ```

- [ ] **Run interactively**
  ```bash
  docker run -it optical-flow-estimation:cpu bash
  ```

### Problem: Permission denied for output files

- [ ] **Fix permissions**
  ```bash
  sudo chown -R $USER:$USER output/
  ```

### Problem: GPU not detected

- [ ] **Verify nvidia-smi works**
  ```bash
  nvidia-smi
  ```

- [ ] **Test nvidia-docker**
  ```bash
  docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
  ```

- [ ] **If fails, reinstall nvidia-docker**
  ```bash
  sudo apt-get install -y nvidia-docker2
  sudo systemctl restart docker
  ```

### Problem: Algorithm not found

- [ ] **List available algorithms**
  ```bash
  ./optical-flow-benchmark --list
  ```

- [ ] **Use correct algorithm name**
  - ✅ `lucas-kanade` or `lk`
  - ❌ `lucaskanade` or `LK`

## ✅ Cleanup

When done testing:

- [ ] **Stop containers**
  ```bash
  docker-compose down
  ```

- [ ] **Remove images (if no longer needed)**
  ```bash
  docker rmi optical-flow-estimation:cpu
  docker rmi optical-flow-estimation:gpu
  ```

- [ ] **Clean Docker cache (reclaim space)**
  ```bash
  docker system prune -a
  ```

## ✅ Next Steps

After completing basic testing:

### Learn More

- [ ] Read [DESIGN_PATTERNS_README.md](DESIGN_PATTERNS_README.md) - Framework architecture
- [ ] Read [DOCKER_GUIDE.md](DOCKER_GUIDE.md) - Advanced Docker usage
- [ ] Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) - Technical details
- [ ] Check [ARCHITECTURE_DIAGRAM.txt](ARCHITECTURE_DIAGRAM.txt) - Visual overview

### Customize

- [ ] Add your own algorithm (see DESIGN_PATTERNS_README.md)
- [ ] Modify Docker images for your needs
- [ ] Create custom benchmark scripts
- [ ] Integrate with your pipeline

### Share Results

- [ ] Export benchmark CSV files
- [ ] Compare algorithm performance
- [ ] Document your findings
- [ ] Contribute improvements

## 📋 Quick Reference

### Essential Commands

```bash
# Build
./docker-build.sh cpu

# Test setup
./docker-test.sh

# Run container
./docker-run.sh cpu --shell

# Inside container
cd build
./optical-flow-benchmark --list
./optical-flow-benchmark -m video -a farneback -v /workspace/input/video.mp4

# Stop
docker-compose down
```

### File Locations

| Location | Purpose |
|----------|---------|
| `./input/` | Your input videos/images |
| `./output/` | Generated results |
| `./models/` | Optical Flow and other models |
| `/workspace/optical-flow-estimation/build/` | Inside container: executable location |

### Algorithm Names

- `optical-flow` - Deep learning (requires model)
- `farneback` - Dense classical
- `dis-ultrafast` - Fast dense
- `dis-fast` - Balanced dense
- `dis-medium` - Quality dense
- `lucas-kanade` or `lk` - Sparse keypoints

## 🎉 Success Criteria

You've successfully set up the framework when you can:

✅ Build Docker image without errors
✅ Run container and access bash shell
✅ List available algorithms
✅ Process a test video or image pair
✅ See output files in `./output/` directory
✅ Run benchmark and get CSV results

## 📞 Getting Help

If stuck:

1. **Check troubleshooting section above**
2. **Review logs**: `docker logs optical-flow-cpu`
3. **Read documentation**: Start with DOCKER_GUIDE.md
4. **Verify setup**: Run `./docker-test.sh`

## 🎯 Recommended First Experience

For the smoothest first experience:

1. ✅ Use CPU image (faster build)
2. ✅ Use short test video (< 10 seconds)
3. ✅ Start with `farneback` (reliable, fast)
4. ✅ Use interactive shell mode
5. ✅ Check output immediately

**Example complete workflow:**
```bash
# 1. Build (one time)
./docker-build.sh cpu

# 2. Prepare data
cp short_test.mp4 input/

# 3. Run
./docker-run.sh cpu --shell

# 4. Inside container
cd build
./optical-flow-benchmark -m video -a farneback \
    -v /workspace/input/short_test.mp4

# 5. Exit and check
exit
ls -lh output/
```

That's it! You're ready to benchmark optical flow algorithms! 🚀
