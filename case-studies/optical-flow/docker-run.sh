#!/bin/bash
# Run script for Docker containers

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_usage() {
    echo "Usage: $0 [cpu|gpu] [OPTIONS]"
    echo ""
    echo "Arguments:"
    echo "  cpu   - Run CPU-only version"
    echo "  gpu   - Run GPU version (requires NVIDIA Docker)"
    echo ""
    echo "Options:"
    echo "  -i, --input DIR      Input directory (default: ./input)"
    echo "  -o, --output DIR     Output directory (default: ./output)"
    echo "  -m, --models DIR     Models directory (default: ./models)"
    echo "  -c, --cmd COMMAND    Command to run in container"
    echo "  --shell              Start interactive shell (default)"
    echo ""
    echo "Examples:"
    echo "  $0 cpu --shell"
    echo "  $0 gpu --cmd 'cd build && ./optical-flow-benchmark --list'"
    echo "  $0 cpu -i ./my_videos -o ./results"
}

# Default values
VERSION="cpu"
INPUT_DIR="./input"
OUTPUT_DIR="./output"
MODELS_DIR="./models"
COMMAND="/bin/bash"
INTERACTIVE="-it"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        cpu|gpu)
            VERSION=$1
            shift
            ;;
        -i|--input)
            INPUT_DIR="$2"
            shift 2
            ;;
        -o|--output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -m|--models)
            MODELS_DIR="$2"
            shift 2
            ;;
        -c|--cmd)
            COMMAND="$2"
            INTERACTIVE=""
            shift 2
            ;;
        --shell)
            COMMAND="/bin/bash"
            INTERACTIVE="-it"
            shift
            ;;
        -h|--help|help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}Error: Unknown option $1${NC}"
            print_usage
            exit 1
            ;;
    esac
done

# Create directories if they don't exist
mkdir -p "$INPUT_DIR" "$OUTPUT_DIR" "$MODELS_DIR"

# Check if Docker image exists
if ! docker image inspect optical-flow-estimation:$VERSION &> /dev/null; then
    echo -e "${RED}Error: Docker image optical-flow-estimation:$VERSION not found${NC}"
    echo -e "${YELLOW}Please build the image first:${NC}"
    echo "  ./docker-build.sh $VERSION"
    exit 1
fi

echo -e "${GREEN}Starting optical-flow-estimation:$VERSION container...${NC}"
echo -e "${BLUE}Input:  $INPUT_DIR${NC}"
echo -e "${BLUE}Output: $OUTPUT_DIR${NC}"
echo -e "${BLUE}Models: $MODELS_DIR${NC}"
echo ""

# Additional Docker run options for GPU
GPU_OPTIONS=""
if [ "$VERSION" = "gpu" ]; then
    if ! command -v nvidia-smi &> /dev/null; then
        echo -e "${RED}Error: nvidia-smi not found. GPU support not available.${NC}"
        echo -e "${YELLOW}Falling back to CPU version...${NC}"
        VERSION="cpu"
    else
        GPU_OPTIONS="--gpus all"
        echo -e "${GREEN}GPU support enabled${NC}"
        echo ""
    fi
fi

# Run the container
docker run $INTERACTIVE --rm \
    $GPU_OPTIONS \
    -v "$(pwd)/$INPUT_DIR":/workspace/input \
    -v "$(pwd)/$OUTPUT_DIR":/workspace/output \
    -v "$(pwd)/$MODELS_DIR":/workspace/models \
    -w /workspace/optical-flow-estimation \
    optical-flow-estimation:$VERSION \
    bash -c "$COMMAND"
