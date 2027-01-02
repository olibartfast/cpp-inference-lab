# Optical Flow Benchmarking Framework

A comprehensive C++ framework for benchmarking various optical flow algorithms using design patterns (Strategy + Factory).

## Architecture

This project implements two key design patterns:

### 1. **Strategy Pattern**
The Strategy pattern allows selecting optical flow algorithms at runtime without changing client code. All algorithms implement a common `OpticalFlowStrategy` interface:

```
OpticalFlowStrategy (Interface)
    ├── OpticalFlowModelStrategy (Deep Learning)
    ├── FarnebackStrategy (Dense, Classical)
    ├── DISStrategy (Dense, Classical)
    ├── LucasKanadeStrategy (Sparse, Keypoint-based)
    └── FarnebackCudaStrategy (Dense, GPU-accelerated)
```

### 2. **Factory Pattern**
The `OpticalFlowFactory` provides a centralized way to create algorithm instances:

```cpp
auto strategy = OpticalFlowFactory::createByName("farneback");
cv::Mat flow = strategy->compute(frame1, frame2);
```

## Supported Algorithms

### Deep Learning
- **Optical Flow** (Recurrent All-Pairs Field Transforms)
  - State-of-the-art accuracy
  - Requires TorchScript model
  - GPU/CPU support

### Dense Optical Flow
- **Farneback** - Polynomial expansion method
  - Fast and reliable
  - Good balance of speed/accuracy

- **DIS** (Dense Inverse Search)
  - Three presets: ultrafast, fast, medium
  - Excellent speed/quality trade-off

- **Farneback CUDA** (if available)
  - GPU-accelerated version
  - Much faster on CUDA-capable devices

### Sparse/Keypoint-based
- **Lucas-Kanade** - Pyramidal sparse optical flow
  - Very fast
  - Tracks feature points only
  - Lower memory footprint

## Building

### Prerequisites
- CMake 3.12+
- OpenCV 4.0+
- LibTorch (PyTorch C++)
- C++17 compiler

### Optional Dependencies
- OpenCV contrib modules (for DIS)
- OpenCV CUDA modules (for GPU acceleration)
- CUDA toolkit (for GPU support)

### Build Instructions

```bash
# Navigate to build directory
cd build

# Configure with CMake
cmake ..

# Build
cmake --build . -j$(nproc)

# This creates two executables:
# 1. optical-flow-benchmark (new design with benchmarking)
# 2. torchscript-optical-flow (legacy version)
```

## Usage

### List Available Algorithms

```bash
./optical-flow-benchmark --list
```

### Single Algorithm - Video Processing

```bash
# Farneback on video
./optical-flow-benchmark -m video -a farneback -v input.mp4

# Optical Flow on video (requires model)
./optical-flow-benchmark -m video -a optical-flow -p optical_flow_model.pt -v input.mp4

# Lucas-Kanade (sparse) on video
./optical-flow-benchmark -m video -a lucas-kanade -v input.mp4
```

### Single Algorithm - Image Processing

```bash
# Process two images with DIS
./optical-flow-benchmark -m image -a dis -1 frame1.jpg -2 frame2.jpg

# Process with Optical Flow
./optical-flow-benchmark -m image -a optical-flow -p optical_flow_model.pt -1 frame1.jpg -2 frame2.jpg
```

### Benchmark Mode - Compare Multiple Algorithms

```bash
# Compare classical algorithms on video
./optical-flow-benchmark -m benchmark \
    -a farneback \
    -a dis-fast \
    -a lucas-kanade \
    -v input.mp4 \
    --csv results.csv

# Compare all algorithms including Optical Flow
./optical-flow-benchmark -m benchmark \
    -a optical-flow -p optical_flow_model.pt \
    -a farneback \
    -a dis-medium \
    -a lk \
    -v input.mp4 \
    --csv benchmark_results.csv \
    --output comparison

# Benchmark on image pair
./optical-flow-benchmark -m benchmark \
    -a farneback \
    -a dis-ultrafast \
    -a dis-fast \
    -a dis-medium \
    -1 frame1.jpg -2 frame2.jpg \
    --csv image_benchmark.csv
```

### Additional Options

```bash
# Show visualization window while processing
./optical-flow-benchmark -m video -a farneback -v input.mp4 --show

# Custom output filename
./optical-flow-benchmark -m video -a dis -v input.mp4 -o my_output
```

## Command Line Options

| Option | Short | Description |
|--------|-------|-------------|
| `--mode` | `-m` | Processing mode: video, image, benchmark |
| `--algorithm` | `-a` | Algorithm to use (can specify multiple) |
| `--video` | `-v` | Input video file path |
| `--image1` | `-1` | First image path |
| `--image2` | `-2` | Second image path |
| `--model` | `-p` | Model path (for Optical Flow) |
| `--output` | `-o` | Output file prefix |
| `--show` | `-s` | Show visualization window |
| `--csv` | | Save benchmark results to CSV |
| `--list` | `-l` | List available algorithms |
| `--help` | `-h` | Show help message |

## Benchmark Output

The benchmark mode provides detailed statistics:

```
============================================================
BENCHMARK COMPARISON
============================================================
Algorithm           Device    Avg Time(s) FPS       Std Dev(s)
------------------------------------------------------------
Lucas-Kanade        CPU       0.003421    292.33    0.000156
DIS-ultrafast       CPU       0.008765    114.08    0.000423
Farneback           CPU       0.015234    65.64     0.000891
DIS-medium          CPU       0.021456    46.61     0.001234
Optical Flow                GPU       0.045678    21.89     0.002345
============================================================
Fastest: Lucas-Kanade (0.003421s per frame, 292.33 FPS)
============================================================
```

CSV output includes:
- Algorithm name
- Device (CPU/GPU)
- Frame count
- Total, average, min, max, median times
- Standard deviation
- FPS

## Code Structure

```
optical-flow-estimation/
├── include/
│   ├── optical_flow_strategy.hpp      # Base strategy interface
│   ├── optical_flow_model_strategy.hpp               # Optical Flow implementation
│   ├── dense_flow_strategy.hpp         # Dense flow algorithms
│   ├── sparse_flow_strategy.hpp        # Sparse flow algorithms
│   ├── optical_flow_factory.hpp        # Factory for creating strategies
│   └── benchmark.hpp                   # Benchmarking utilities
├── src/
│   ├── optical_flow_model_strategy.cpp
│   ├── dense_flow_strategy.cpp
│   └── sparse_flow_strategy.cpp
├── main_new.cpp                        # New main with benchmarking
├── main.cpp                            # Legacy Optical Flow-only version
└── CMakeLists.txt                      # Build configuration
```

## Design Pattern Benefits

### Strategy Pattern Benefits
✅ **Open/Closed Principle**: Easy to add new algorithms without modifying existing code
✅ **Runtime Selection**: Switch algorithms dynamically
✅ **Common Interface**: All algorithms use the same API
✅ **Testability**: Easy to mock and test individual strategies

### Factory Pattern Benefits
✅ **Centralized Creation**: Single point for object instantiation
✅ **Name-based Creation**: Create algorithms by string name
✅ **Error Handling**: Validation and initialization in one place
✅ **Extensibility**: Easy to add new algorithm types

## Adding New Algorithms

To add a new optical flow algorithm:

1. **Create Strategy Class**:
```cpp
class MyNewStrategy : public OpticalFlowStrategy {
public:
    bool initialize(const std::string& params) override;
    cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) override;
    cv::Mat visualize(const cv::Mat& flow) override;
    // ... other interface methods
};
```

2. **Add to Factory**:
```cpp
// In optical_flow_factory.hpp
enum class AlgorithmType {
    // ... existing types
    MY_NEW_ALGO,
};

// In create() method
case AlgorithmType::MY_NEW_ALGO:
    strategy = std::make_shared<MyNewStrategy>();
    break;
```

3. **Register Name**:
```cpp
// In createByName() name_map
{"my-new-algo", AlgorithmType::MY_NEW_ALGO},
```

## Performance Tips

- **Lucas-Kanade**: Fastest, but only tracks sparse points
- **DIS-ultrafast**: Good for real-time applications
- **Farneback**: Best CPU-based dense flow
- **Farneback-CUDA**: Use when GPU is available
- **Optical Flow**: Most accurate but slowest (needs GPU for reasonable speed)

## Examples

See `examples/` directory for:
- Basic usage examples
- Custom algorithm implementations
- Batch processing scripts
- Visualization examples

## License

See LICENSE file for details.

## Contributing

Contributions are welcome! Please:
1. Follow the existing design patterns
2. Add tests for new algorithms
3. Update documentation
4. Ensure backward compatibility

## References

- Optical Flow: [https://arxiv.org/abs/2003.12039](https://arxiv.org/abs/2003.12039)
- Farneback: "Two-Frame Motion Estimation Based on Polynomial Expansion"
- DIS: "Fast Optical Flow using Dense Inverse Search"
- Lucas-Kanade: "An Iterative Image Registration Technique"
