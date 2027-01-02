#!/bin/bash

# compilation
nvcc -o flow_trt_main \
  flow_trt_main.cpp \
  -I/usr/include/opencv4 \
  -L/usr/lib/x86_64-linux-gnu \
  -lopencv_core -lopencv_imgproc -lopencv_videoio -lopencv_imgcodecs -lopencv_highgui \
  -L$HOME/dependencies/TensorRT-10.13.3.9/lib \
  -I$HOME/dependencies/TensorRT-10.13.3.9/include \
  -lnvinfer -lcudart
#LD_LIBRARY_PATH=$HOME/dependencies/TensorRT-10.13.3.9/lib && ./flow_trt_main video flow_model.engine input.mp4
