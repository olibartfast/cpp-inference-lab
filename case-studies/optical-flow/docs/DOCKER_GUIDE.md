# Docker Guide for Optical Flow Estimation

This guide will help you run the optical flow project in Docker without installing PyTorch or OpenCV on your system.

## Quick Start

### 1. Build the Docker Image

**CPU Version (Recommended for testing):**
```bash
chmod +x docker-build.sh docker-run.sh
./docker-build.sh cpu
```

**GPU Version (If you have NVIDIA GPU):**
```bash
./docker-build.sh gpu
```

**Both Versions:**
```bash
./docker-build.sh both
```

### 2. Prepare Your Data

```bash
# Create directories
mkdir -p input output models

# Copy your test videos/images to input/
cp /path/to/your/video.mp4 input/
cp /path/to/your/optical_flow_model.pt models/
```

### 3. Run the Container

**Interactive Shell:**
```bash
./docker-run.sh cpu --shell
```

**Or using Docker Compose:**
```bash
docker-compose up -d optical-flow-cpu
docker-compose exec optical-flow-cpu bash
```

### 4. Inside the Container

```bash
# List available algorithms
cd build
./optical-flow-benchmark --list

# Run Farneback on a video
./optical-flow-benchmark -m video -a farneback -v /workspace/input/video.mp4 -o /workspace/output/result

# Benchmark multiple algorithms
./optical-flow-benchmark -m benchmark \
    -a farneback \
    -a dis-fast \
    -a lucas-kanade \
    -v /workspace/input/video.mp4 \
    --csv /workspace/output/benchmark.csv
```

## Docker Images

### CPU-Only Image (Dockerfile.cpu)
- **Size:** ~2-3 GB
- **Build time:** 10-15 minutes
- **Best for:** Testing, development, CPU-only systems
- **Includes:** OpenCV (system package), LibTorch CPU

### GPU Image (Dockerfile)
- **Size:** ~8-10 GB
- **Build time:** 30-60 minutes
- **Best for:** Production, GPU acceleration
- **Includes:** OpenCV with CUDA, LibTorch with CUDA, cuDNN

## Using Docker Compose

Docker Compose provides an easier way to manage containers:

### Start Container
```bash
# CPU version
docker-compose up -d optical-flow-cpu

# GPU version (requires nvidia-docker)
docker-compose up -d optical-flow-gpu

# Development version (with source code mounting)
docker-compose up -d optical-flow-dev
```

### Access Container
```bash
docker-compose exec optical-flow-cpu bash
```

### Stop Container
```bash
docker-compose down
```

### View Logs
```bash
docker-compose logs -f optical-flow-cpu
```

## Volume Mounts

The Docker setup automatically mounts these directories:

| Host Path | Container Path | Purpose |
|-----------|---------------|---------|
| `./input` | `/workspace/input` | Input videos/images |
| `./output` | `/workspace/output` | Output files |
| `./models` | `/workspace/models` | Optical Flow and other models |
| `./build` | `/workspace/optical-flow-estimation/build` | Build artifacts |

## Advanced Usage

### Custom Build Arguments

**Build with specific versions:**
```bash
docker build \
    --build-arg TORCH_VERSION=2.0.0 \
    --build-arg OPENCV_VERSION=4.7.0 \
    -f Dockerfile.cpu \
    -t optical-flow-estimation:custom \
    .
```

### Run with Custom Command

```bash
./docker-run.sh cpu --cmd "cd build && ./optical-flow-benchmark --list"
```

### Run Single Benchmark

```bash
docker run --rm \
    -v $(pwd)/input:/workspace/input \
    -v $(pwd)/output:/workspace/output \
    optical-flow-estimation:cpu \
    bash -c "cd build && ./optical-flow-benchmark -m video -a farneback -v /workspace/input/video.mp4"
```

## GPU Support

### Prerequisites

1. **NVIDIA Driver:** Version 450.80.02 or higher
2. **NVIDIA Docker Runtime:**
   ```bash
   # Install nvidia-docker
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
       sudo tee /etc/apt/sources.list.d/nvidia-docker.list

   sudo apt-get update
   sudo apt-get install -y nvidia-docker2
   sudo systemctl restart docker
   ```

### Test GPU Access

```bash
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

### Run GPU Container

```bash
./docker-run.sh gpu --shell

# Or with docker-compose
docker-compose up -d optical-flow-gpu
docker-compose exec optical-flow-gpu bash
```

## Development Workflow

### Option 1: Development Container (Live Code Editing)

```bash
# Start dev container with source code mounted
docker-compose up -d optical-flow-dev
docker-compose exec optical-flow-dev bash

# Inside container - rebuild after code changes
cd build
cmake --build . -j$(nproc)
./optical-flow-benchmark --list
```

### Option 2: Rebuild Container

```bash
# Make code changes on host
vim src/my_new_strategy.cpp

# Rebuild image
./docker-build.sh cpu

# Run updated container
./docker-run.sh cpu --shell
```

## Examples

### Example 1: Benchmark All Algorithms

```bash
# Prepare
mkdir -p input output
cp test_video.mp4 input/

# Run container and benchmark
docker-compose up -d optical-flow-cpu
docker-compose exec optical-flow-cpu bash -c "
cd build && \
./optical-flow-benchmark -m benchmark \
    -a farneback \
    -a dis-ultrafast \
    -a dis-fast \
    -a dis-medium \
    -a lucas-kanade \
    -v /workspace/input/test_video.mp4 \
    --csv /workspace/output/benchmark_results.csv
"

# Results in output/benchmark_results.csv
cat output/benchmark_results.csv
```

### Example 2: Process Image Pair

```bash
# Copy images
cp frame1.jpg frame2.jpg input/

# Run Farneback
docker run --rm \
    -v $(pwd)/input:/workspace/input \
    -v $(pwd)/output:/workspace/output \
    optical-flow-estimation:cpu \
    bash -c "cd build && ./optical-flow-benchmark -m image -a farneback \
        -1 /workspace/input/frame1.jpg \
        -2 /workspace/input/frame2.jpg \
        -o /workspace/output/flow"

# Output: output/flow_farneback.jpg
```

### Example 3: Compare CPU vs GPU Performance

```bash
# GPU run
docker-compose exec optical-flow-gpu bash -c "
cd build && \
./optical-flow-benchmark -m video -a optical-flow -p /workspace/models/optical_flow_model.pt \
    -v /workspace/input/video.mp4 -o /workspace/output/gpu_result
"

# CPU run
docker-compose exec optical-flow-cpu bash -c "
cd build && \
./optical-flow-benchmark -m video -a farneback \
    -v /workspace/input/video.mp4 -o /workspace/output/cpu_result
"
```

## Troubleshooting

### Build Issues

**Problem:** Out of memory during build
```bash
# Solution: Limit parallel jobs
docker build --build-arg MAKEFLAGS="-j2" -f Dockerfile.cpu .
```

**Problem:** Download timeouts
```bash
# Solution: Retry or use mirror
docker build --network=host -f Dockerfile.cpu .
```

### Runtime Issues

**Problem:** Permission denied for output files
```bash
# Solution: Fix permissions
sudo chown -R $USER:$USER output/
```

**Problem:** GPU not detected
```bash
# Check nvidia-docker installation
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# If fails, reinstall nvidia-docker2
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

### Container Issues

**Problem:** Container exits immediately
```bash
# Check logs
docker logs optical-flow-cpu

# Run with interactive shell
docker run -it optical-flow-estimation:cpu bash
```

## Cleaning Up

### Remove Containers
```bash
docker-compose down
```

### Remove Images
```bash
docker rmi optical-flow-estimation:cpu
docker rmi optical-flow-estimation:gpu
```

### Remove Build Cache
```bash
docker builder prune -a
```

### Clean Everything
```bash
docker system prune -a --volumes
```

## Performance Tips

1. **Use GPU image for Optical Flow** - Much faster than CPU
2. **Use CPU image for classical algorithms** - Sufficient performance
3. **Mount volumes for large datasets** - Don't copy into image
4. **Use docker-compose for frequent testing** - Easier management
5. **Build dev image for development** - Faster iteration

## Next Steps

- See [DESIGN_PATTERNS_README.md](DESIGN_PATTERNS_README.md) for usage examples
- Check [benchmark_examples.sh](benchmark_examples.sh) for benchmark scripts
- Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) for architecture details
