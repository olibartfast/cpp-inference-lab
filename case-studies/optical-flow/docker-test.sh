#!/bin/bash
# Quick test script to verify Docker setup

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}==================================${NC}"
echo -e "${GREEN}Docker Setup Test for Optical Flow${NC}"
echo -e "${GREEN}==================================${NC}"
echo ""

# Check Docker installation
echo -e "${YELLOW}Checking Docker installation...${NC}"
if command -v docker &> /dev/null; then
    echo -e "${GREEN}✓ Docker is installed${NC}"
    docker --version
else
    echo -e "${RED}✗ Docker is not installed${NC}"
    echo "Please install Docker: https://docs.docker.com/get-docker/"
    exit 1
fi
echo ""

# Check Docker Compose
echo -e "${YELLOW}Checking Docker Compose...${NC}"
if command -v docker-compose &> /dev/null || docker compose version &> /dev/null; then
    echo -e "${GREEN}✓ Docker Compose is available${NC}"
    docker-compose --version 2>/dev/null || docker compose version
else
    echo -e "${YELLOW}⚠ Docker Compose not found (optional)${NC}"
fi
echo ""

# Check for NVIDIA Docker (GPU support)
echo -e "${YELLOW}Checking NVIDIA Docker support...${NC}"
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}✓ NVIDIA driver detected${NC}"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1

    if docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi &> /dev/null 2>&1; then
        echo -e "${GREEN}✓ NVIDIA Docker runtime is working${NC}"
    else
        echo -e "${YELLOW}⚠ NVIDIA Docker runtime not configured${NC}"
        echo "  You can still use the CPU version"
    fi
else
    echo -e "${YELLOW}⚠ No NVIDIA GPU detected${NC}"
    echo "  CPU-only version will be used"
fi
echo ""

# Create required directories
echo -e "${YELLOW}Creating required directories...${NC}"
mkdir -p input output models
echo -e "${GREEN}✓ Created input/, output/, models/${NC}"
echo ""

# Display next steps
echo -e "${GREEN}==================================${NC}"
echo -e "${GREEN}Setup Check Complete!${NC}"
echo -e "${GREEN}==================================${NC}"
echo ""
echo "Next steps:"
echo ""
echo "1. Build the Docker image:"
echo -e "   ${YELLOW}./docker-build.sh cpu${NC}     # CPU-only (recommended for testing)"
echo -e "   ${YELLOW}./docker-build.sh gpu${NC}     # GPU version (if you have NVIDIA GPU)"
echo ""
echo "2. Place your test files:"
echo -e "   ${YELLOW}cp your_video.mp4 input/${NC}"
echo -e "   ${YELLOW}cp optical_flow_model.pt models/${NC}  # If using Optical Flow"
echo ""
echo "3. Run the container:"
echo -e "   ${YELLOW}./docker-run.sh cpu --shell${NC}"
echo ""
echo "4. Inside the container:"
echo -e "   ${YELLOW}cd build${NC}"
echo -e "   ${YELLOW}./optical-flow-benchmark --list${NC}"
echo -e "   ${YELLOW}./optical-flow-benchmark -m video -a farneback -v /workspace/input/your_video.mp4${NC}"
echo ""
echo "See DOCKER_GUIDE.md for detailed instructions."
