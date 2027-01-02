#!/bin/bash

# Example script for benchmarking optical flow algorithms

echo "========================================"
echo "Optical Flow Benchmarking Examples"
echo "========================================"
echo ""

# Check if executable exists
if [ ! -f "./optical-flow-benchmark" ]; then
    echo "Error: optical-flow-benchmark executable not found"
    echo "Please build the project first: cmake --build . -j\$(nproc)"
    exit 1
fi

# List available algorithms
echo "1. Listing available algorithms:"
echo "--------------------------------"
./optical-flow-benchmark --list
echo ""

# Check for video file
VIDEO_FILE="${1:-../test_video.mp4}"
if [ ! -f "$VIDEO_FILE" ]; then
    echo "No video file provided or found."
    echo "Usage: $0 [video_file]"
    echo ""
    echo "To run with images, uncomment the image examples below"
    exit 1
fi

echo "Using video file: $VIDEO_FILE"
echo ""

# Example 1: Single algorithm (Farneback)
echo "2. Running Farneback algorithm on video:"
echo "----------------------------------------"
./optical-flow-benchmark -m video -a farneback -v "$VIDEO_FILE" -o farneback_output
echo ""

# Example 2: Single algorithm (DIS Fast)
echo "3. Running DIS (Fast preset) on video:"
echo "--------------------------------------"
./optical-flow-benchmark -m video -a dis-fast -v "$VIDEO_FILE" -o dis_output
echo ""

# Example 3: Benchmark multiple classical algorithms
echo "4. Benchmarking multiple classical algorithms:"
echo "---------------------------------------------"
./optical-flow-benchmark -m benchmark \
    -a farneback \
    -a dis-ultrafast \
    -a dis-fast \
    -a dis-medium \
    -a lucas-kanade \
    -v "$VIDEO_FILE" \
    --csv classical_benchmark.csv \
    -o benchmark_classical
echo ""

# Example 4: Sparse vs Dense comparison
echo "5. Comparing sparse vs dense methods:"
echo "-------------------------------------"
./optical-flow-benchmark -m benchmark \
    -a lucas-kanade \
    -a farneback \
    -a dis-medium \
    -v "$VIDEO_FILE" \
    --csv sparse_vs_dense.csv
echo ""

# Example 5: With Optical Flow (if model is available)
OPTICAL_FLOW_MODEL="../optical_flow_model.pt"
if [ -f "$OPTICAL_FLOW_MODEL" ]; then
    echo "6. Comparing Optical Flow with classical methods:"
    echo "-----------------------------------------"
    ./optical-flow-benchmark -m benchmark \
        -a optical-flow -p "$OPTICAL_FLOW_MODEL" \
        -a farneback \
        -a dis-fast \
        -v "$VIDEO_FILE" \
        --csv optical_flow_comparison.csv
    echo ""
else
    echo "6. Optical Flow model not found at $OPTICAL_FLOW_MODEL - skipping Optical Flow benchmark"
    echo ""
fi

echo "========================================"
echo "Examples completed!"
echo "========================================"
echo ""
echo "Generated files:"
echo "  - *_output.avi : Video outputs with flow visualization"
echo "  - *.csv : Benchmark results in CSV format"
echo ""
echo "To view results:"
echo "  - Play videos with: vlc *_output.avi"
echo "  - View CSV: cat *.csv or open in spreadsheet software"
echo ""

# ============================================
# IMAGE EXAMPLES (uncomment to use)
# ============================================

# Example with two images
# IMAGE1="../frame1.jpg"
# IMAGE2="../frame2.jpg"
#
# if [ -f "$IMAGE1" ] && [ -f "$IMAGE2" ]; then
#     echo "7. Processing image pair:"
#     echo "------------------------"
#     ./optical-flow-benchmark -m image -a farneback -1 "$IMAGE1" -2 "$IMAGE2"
#
#     echo ""
#     echo "8. Benchmarking on image pair:"
#     echo "-----------------------------"
#     ./optical-flow-benchmark -m benchmark \
#         -a farneback \
#         -a dis-ultrafast \
#         -a dis-fast \
#         -a dis-medium \
#         -a lucas-kanade \
#         -1 "$IMAGE1" -2 "$IMAGE2" \
#         --csv image_benchmark.csv
# fi
