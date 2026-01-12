# compilation
# nvcc -o flow_trt main.cpp \
#   -I/usr/include/opencv4 \
#   -L/usr/lib/x86_64-linux-gnu -lopencv_core -lopencv_imgproc -lopencv_videoio -lopencv_imgcodecs -lopencv_highgui \
#   -lnvinfer -lcudart

./<trt executable> video flow_model.engine input.mp4