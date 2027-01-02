#!/bin/bash
# Build script for Docker images

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_usage() {
    echo "Usage: $0 [cpu|gpu|both|dev]"
    echo ""
    echo "Options:"
    echo "  cpu   - Build CPU-only version (faster, smaller)"
    echo "  gpu   - Build GPU version with CUDA support"
    echo "  both  - Build both CPU and GPU versions"
    echo "  dev   - Build development version with source mounting"
    echo ""
    echo "Examples:"
    echo "  $0 cpu          # Build CPU version only"
    echo "  $0 gpu          # Build GPU version only"
    echo "  $0 both         # Build both versions"
}

build_cpu() {
    echo -e "${GREEN}Building CPU-only version...${NC}"
    docker build -f Dockerfile.cpu -t optical-flow-estimation:cpu .
    echo -e "${GREEN}CPU version built successfully!${NC}"
}

build_gpu() {
    echo -e "${GREEN}Building GPU version with CUDA support...${NC}"
    echo -e "${YELLOW}Warning: This will take longer and requires more disk space${NC}"
    docker build -f Dockerfile --target runtime -t optical-flow-estimation:gpu .
    echo -e "${GREEN}GPU version built successfully!${NC}"
}

build_dev() {
    echo -e "${GREEN}Building development version...${NC}"
    docker build -f Dockerfile.cpu -t optical-flow-estimation:dev .
    echo -e "${GREEN}Development version built successfully!${NC}"
}

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Error: Docker is not installed${NC}"
    exit 1
fi

# Parse arguments
case "${1:-}" in
    cpu)
        build_cpu
        ;;
    gpu)
        build_gpu
        ;;
    both)
        build_cpu
        build_gpu
        ;;
    dev)
        build_dev
        ;;
    -h|--help|help)
        print_usage
        exit 0
        ;;
    *)
        echo -e "${RED}Error: Invalid argument${NC}"
        echo ""
        print_usage
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}Build complete!${NC}"
echo ""
echo "To run the container:"
echo "  docker run -it --rm optical-flow-estimation:cpu"
echo ""
echo "Or use docker-compose:"
echo "  docker-compose up -d optical-flow-cpu"
echo "  docker-compose exec optical-flow-cpu bash"
