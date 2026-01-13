#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <memory>
#include <vector>
#include <chrono>
#include <cmath>

// Uncomment to show live display windows
//#define SHOW_IMAGE

// TensorRT logger
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
} gLogger;

// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - " \
                      << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// Color wheel constants
const int RY = 15, YG = 6, GC = 4, CB = 11, BM = 13, MR = 6;

// Helper to create color wheel for flow visualization
cv::Mat makeColorwheel() {
    const int ncols = RY + YG + GC + CB + BM + MR;
    cv::Mat colorwheel(ncols, 1, CV_8UC3);

    int col = 0;
    for (int i = 0; i < RY; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255, 255 * i / RY, 0);
    for (int i = 0; i < YG; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255 - 255 * i / YG, 255, 0);
    for (int i = 0; i < GC; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(0, 255, 255 * i / GC);
    for (int i = 0; i < CB; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(0, 255 - 255 * i / CB, 255);
    for (int i = 0; i < BM; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255 * i / BM, 0, 255);
    for (int i = 0; i < MR; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255, 0, 255 - 255 * i / MR);
    
    return colorwheel;
}

// Visualize optical flow as color image
// Expected input: flow_data in CHW format [2, height, width]
cv::Mat visualizeFlow(const float* flow_data, int height, int width) {
    // flow_data is in CHW format: [2, H, W]
    // Channel 0: U (horizontal flow), Channel 1: V (vertical flow)
    
    cv::Mat u(height, width, CV_32F);
    cv::Mat v(height, width, CV_32F);
    
    int channel_size = height * width;
    std::memcpy(u.data, flow_data, channel_size * sizeof(float));
    std::memcpy(v.data, flow_data + channel_size, channel_size * sizeof(float));

    cv::Mat magnitude, angle;
    cv::cartToPolar(u, v, magnitude, angle);

    double mag_max;
    cv::minMaxLoc(magnitude, nullptr, &mag_max);
    
    std::cout << "Flow magnitude - max: " << mag_max << std::endl;
    
    if (mag_max > 0) {
        magnitude /= mag_max;
    }

    angle *= (1.0 / (2 * CV_PI));
    
    // Wrap angle to [0, 1]
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            float& a = angle.at<float>(i, j);
            while (a < 0) a += 1.0;
            while (a >= 1.0) a -= 1.0;
        }
    }

    cv::Mat colorwheel = makeColorwheel();
    const int ncols = colorwheel.rows;
    cv::Mat flow_color(height, width, CV_8UC3);

    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < width; ++j) {
            float mag = magnitude.at<float>(i, j);
            float ang = angle.at<float>(i, j);

            int k0 = static_cast<int>(ang * (ncols - 1));
            int k1 = (k0 + 1) % ncols;
            float f = (ang * (ncols - 1)) - k0;

            cv::Vec3b col0 = colorwheel.at<cv::Vec3b>(k0);
            cv::Vec3b col1 = colorwheel.at<cv::Vec3b>(k1);

            cv::Vec3b color;
            for (int ch = 0; ch < 3; ++ch) {
                float col = (1 - f) * col0[ch] + f * col1[ch];
                if (mag <= 1) {
                    col = 255 - mag * (255 - col);
                } else {
                    col *= 0.75;
                }
                color[ch] = static_cast<uchar>(col);
            }

            flow_color.at<cv::Vec3b>(i, j) = color;
        }
    }

    return flow_color;
}

// Preprocess image for model input (converts to CHW format)
void preprocessImage(const cv::Mat& image, float* buffer, int height, int width) {
    cv::Mat resized, float_img;
    cv::resize(image, resized, cv::Size(width, height));
    resized.convertTo(float_img, CV_32F, 1.0 / 255.0);
    
    // Normalize: (x - 0.5) / 0.5
    float_img = (float_img - 0.5) / 0.5;

    // Convert HWC to CHW format
    std::vector<cv::Mat> channels(3);
    cv::split(float_img, channels);
    
    int channel_size = height * width;
    for (int c = 0; c < 3; ++c) {
        std::memcpy(buffer + c * channel_size, channels[c].data, channel_size * sizeof(float));
    }
}

// Load TensorRT engine from file
std::unique_ptr<nvinfer1::ICudaEngine> loadEngine(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary);
    if (!file.good()) {
        std::cerr << "Error: Cannot open engine file: " << engine_path << std::endl;
        return nullptr;
    }

    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    std::unique_ptr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(gLogger)};
    if (!runtime) {
        std::cerr << "Error: Failed to create TensorRT runtime" << std::endl;
        return nullptr;
    }

    std::unique_ptr<nvinfer1::ICudaEngine> engine{
        runtime->deserializeCudaEngine(engine_data.data(), size)
    };
    
    if (!engine) {
        std::cerr << "Error: Failed to deserialize engine" << std::endl;
        return nullptr;
    }

    return engine;
}

// Print engine I/O information
void printEngineInfo(nvinfer1::ICudaEngine* engine) {
    std::cout << "\n=== TensorRT Engine Information ===" << std::endl;
    int32_t nbIOTensors = engine->getNbIOTensors();
    std::cout << "Total I/O tensors: " << nbIOTensors << std::endl;

    for (int32_t i = 0; i < nbIOTensors; i++) {
        const char* name = engine->getIOTensorName(i);
        nvinfer1::TensorIOMode mode = engine->getTensorIOMode(name);
        nvinfer1::Dims dims = engine->getTensorShape(name);
        
        std::cout << "\nTensor " << i << ":" << std::endl;
        std::cout << "  Name: " << name << std::endl;
        std::cout << "  Mode: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << std::endl;
        std::cout << "  Shape: [";
        for (int j = 0; j < dims.nbDims; j++) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }
    std::cout << "====================================\n" << std::endl;
}

// Process two images and generate optical flow
bool processImages(nvinfer1::ICudaEngine* engine, 
                   const cv::Mat& img1, 
                   const cv::Mat& img2,
                   cv::Mat& flow_output,
                   double& inference_time) {
    
    // Create execution context
    std::unique_ptr<nvinfer1::IExecutionContext> context{engine->createExecutionContext()};
    if (!context) {
        std::cerr << "Error: Failed to create execution context" << std::endl;
        return false;
    }

    // Get tensor names
    const char* input1_name = nullptr;
    const char* input2_name = nullptr;
    const char* output_name = nullptr;

    for (int32_t i = 0; i < engine->getNbIOTensors(); i++) {
        const char* name = engine->getIOTensorName(i);
        nvinfer1::TensorIOMode mode = engine->getTensorIOMode(name);
        
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            if (!input1_name) input1_name = name;
            else input2_name = name;
        } else {
            output_name = name;
        }
    }

    if (!input1_name || !input2_name || !output_name) {
        std::cerr << "Error: Could not find required tensor names" << std::endl;
        return false;
    }

    std::cout << "Using tensors: " << input1_name << ", " << input2_name << " -> " << output_name << std::endl;

    // Get dimensions
    nvinfer1::Dims input_dims = engine->getTensorShape(input1_name);
    nvinfer1::Dims output_dims = engine->getTensorShape(output_name);

    // Set input shapes if dynamic
    bool has_dynamic_shapes = false;
    for (int i = 0; i < input_dims.nbDims; i++) {
        if (input_dims.d[i] == -1) {
            has_dynamic_shapes = true;
            break;
        }
    }

    if (has_dynamic_shapes) {
        nvinfer1::Dims runtime_dims;
        runtime_dims.nbDims = 4;
        runtime_dims.d[0] = 1;      // batch
        runtime_dims.d[1] = 3;      // channels
        runtime_dims.d[2] = 520;    // height
        runtime_dims.d[3] = 960;    // width
        
        context->setInputShape(input1_name, runtime_dims);
        context->setInputShape(input2_name, runtime_dims);
        
        input_dims = runtime_dims;
        output_dims = context->getTensorShape(output_name);
    }

    // Verify all dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "Error: Not all input dimensions specified" << std::endl;
        return false;
    }

    // Parse input dimensions
    int batch = input_dims.d[0];
    int channels = input_dims.d[1];
    int height = input_dims.d[2];
    int width = input_dims.d[3];
    
    size_t input_size = batch * channels * height * width * sizeof(float);

    // Parse output dimensions - detect NCHW vs NHWC format
    std::cout << "\n=== Output Tensor Analysis ===" << std::endl;
    std::cout << "Raw output dims: [";
    for (int i = 0; i < output_dims.nbDims; i++) {
        std::cout << output_dims.d[i];
        if (i < output_dims.nbDims - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    int out_batch, out_height, out_width, out_channels;
    bool is_nchw = false;

    if (output_dims.nbDims == 4) {
        out_batch = output_dims.d[0];
        
        // Detect format: NCHW has channels=2 in position 1, NHWC has it in position 3
        if (output_dims.d[1] == 2 || output_dims.d[1] < 10) {
            // NCHW format: [batch, channels, height, width]
            is_nchw = true;
            out_channels = output_dims.d[1];
            out_height = output_dims.d[2];
            out_width = output_dims.d[3];
            std::cout << "Detected format: NCHW [batch, channels, height, width]" << std::endl;
        } else {
            // NHWC format: [batch, height, width, channels]
            is_nchw = false;
            out_height = output_dims.d[1];
            out_width = output_dims.d[2];
            out_channels = output_dims.d[3];
            std::cout << "Detected format: NHWC [batch, height, width, channels]" << std::endl;
        }
    } else {
        std::cerr << "Error: Unexpected output dimensions count: " << output_dims.nbDims << std::endl;
        return false;
    }

    size_t output_size = out_batch * out_channels * out_height * out_width * sizeof(float);

    std::cout << "Input shape: [" << batch << ", " << channels << ", " << height << ", " << width << "]" << std::endl;
    std::cout << "Output shape: [" << out_batch << ", " << out_channels << ", " << out_height << ", " << out_width << "]" << std::endl;
    std::cout << "Output size: " << output_size << " bytes" << std::endl;

    // Allocate device memory
    float *d_input1, *d_input2, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input1, input_size));
    CUDA_CHECK(cudaMalloc(&d_input2, input_size));
    CUDA_CHECK(cudaMalloc(&d_output, output_size));

    // Allocate and preprocess host memory
    std::vector<float> h_input1(channels * height * width);
    std::vector<float> h_input2(channels * height * width);
    
    cv::Mat img1_rgb, img2_rgb;
    cv::cvtColor(img1, img1_rgb, cv::COLOR_BGR2RGB);
    cv::cvtColor(img2, img2_rgb, cv::COLOR_BGR2RGB);
    
    preprocessImage(img1_rgb, h_input1.data(), height, width);
    preprocessImage(img2_rgb, h_input2.data(), height, width);

    // Copy to device
    CUDA_CHECK(cudaMemcpy(d_input1, h_input1.data(), input_size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input2, h_input2.data(), input_size, cudaMemcpyHostToDevice));

    // Set tensor addresses
    context->setTensorAddress(input1_name, d_input1);
    context->setTensorAddress(input2_name, d_input2);
    context->setTensorAddress(output_name, d_output);

    // Create CUDA stream
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Run inference
    auto start = std::chrono::high_resolution_clock::now();
    bool success = context->enqueueV3(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();
    
    inference_time = std::chrono::duration<double>(end - start).count();

    if (!success) {
        std::cerr << "Error: Inference failed" << std::endl;
        cudaFree(d_input1);
        cudaFree(d_input2);
        cudaFree(d_output);
        cudaStreamDestroy(stream);
        return false;
    }

    // Copy output back to host
    std::vector<float> h_output(out_channels * out_height * out_width);
    CUDA_CHECK(cudaMemcpy(h_output.data(), d_output, output_size, cudaMemcpyDeviceToHost));

    // Convert to CHW format if needed for visualization
    std::vector<float> flow_chw;
    
    if (is_nchw) {
        // Already in CHW format [2, H, W]
        std::cout << "Output already in CHW format, using directly" << std::endl;
        flow_chw = h_output;
    } else {
        // Convert from NHWC [H, W, 2] to CHW [2, H, W]
        std::cout << "Converting NHWC to CHW format..." << std::endl;
        flow_chw.resize(out_channels * out_height * out_width);
        
        for (int h = 0; h < out_height; h++) {
            for (int w = 0; w < out_width; w++) {
                for (int c = 0; c < out_channels; c++) {
                    // NHWC index: [h, w, c]
                    int nhwc_idx = (h * out_width + w) * out_channels + c;
                    // CHW index: [c, h, w]
                    int chw_idx = c * (out_height * out_width) + h * out_width + w;
                    
                    flow_chw[chw_idx] = h_output[nhwc_idx];
                }
            }
        }
    }

    // Debug: print some flow values
    std::cout << "Sample flow values (first 10 pixels):" << std::endl;
    for (int i = 0; i < std::min(10, out_height * out_width); i++) {
        float u = flow_chw[i];
        float v = flow_chw[out_height * out_width + i];
        std::cout << "  Pixel " << i << ": u=" << u << ", v=" << v << std::endl;
    }

    // Visualize flow (expects CHW format [2, H, W])
    flow_output = visualizeFlow(flow_chw.data(), out_height, out_width);

    // Cleanup
    cudaFree(d_input1);
    cudaFree(d_input2);
    cudaFree(d_output);
    cudaStreamDestroy(stream);

    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <mode> <engine_path> [video_path | image1_path image2_path]\n";
        std::cerr << "Modes:\n";
        std::cerr << "  video: Process a video file\n";
        std::cerr << "  image: Process two images\n";
        return -1;
    }

    std::string mode = argv[1];
    std::string engine_path = argv[2];

    // Load engine
    auto engine = loadEngine(engine_path);
    if (!engine) {
        return -1;
    }

    printEngineInfo(engine.get());

    auto total_start = std::chrono::high_resolution_clock::now();
    double total_inference_time = 0.0;
    int frame_count = 0;

    if (mode == "video") {
        if (argc != 4) {
            std::cerr << "Error: video mode requires <engine_path> <video_path>\n";
            return -1;
        }

        std::string video_path = argv[3];
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            std::cerr << "Error: Cannot open video: " << video_path << std::endl;
            return -1;
        }

        int frame_width = cap.get(cv::CAP_PROP_FRAME_WIDTH);
        int frame_height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        double fps = cap.get(cv::CAP_PROP_FPS);

        cv::VideoWriter video_out("output_flow_trt.avi",
                                 cv::VideoWriter::fourcc('M','J','P','G'),
                                 fps,
                                 cv::Size(frame_width * 2, frame_height));

        cv::Mat frame, prev_frame;
        
        while (cap.read(frame)) {
            if (prev_frame.empty()) {
                prev_frame = frame.clone();
                continue;
            }

            frame_count++;
            std::cout << "\n=== Processing frame " << frame_count << " ===" << std::endl;

            cv::Mat flow_output;
            double inference_time;
            
            if (!processImages(engine.get(), prev_frame, frame, flow_output, inference_time)) {
                std::cerr << "Error processing frame " << frame_count << std::endl;
                break;
            }

            total_inference_time += inference_time;
            std::cout << "Inference time: " << inference_time << "s" << std::endl;

            // Resize flow to match frame size
            cv::Mat flow_resized;
            cv::resize(flow_output, flow_resized, cv::Size(frame_width, frame_height));

            // Create side-by-side display
            cv::Mat display(frame_height, frame_width * 2, CV_8UC3);
            frame.copyTo(display(cv::Rect(0, 0, frame_width, frame_height)));
            flow_resized.copyTo(display(cv::Rect(frame_width, 0, frame_width, frame_height)));

#ifdef SHOW_IMAGE
            cv::imshow("Original vs Optical Flow", display);
            if (cv::waitKey(1) == 'q') break;
#endif

            video_out.write(display);
            prev_frame = frame.clone();
        }

        cap.release();
        video_out.release();
        std::cout << "\nSaved output_flow_trt.avi" << std::endl;

    } else if (mode == "image") {
        if (argc != 5) {
            std::cerr << "Error: image mode requires <engine_path> <image1_path> <image2_path>\n";
            return -1;
        }

        std::string image1_path = argv[3];
        std::string image2_path = argv[4];

        cv::Mat img1 = cv::imread(image1_path);
        cv::Mat img2 = cv::imread(image2_path);

        if (img1.empty() || img2.empty()) {
            std::cerr << "Error: Cannot load images" << std::endl;
            return -1;
        }

        frame_count = 1;
        cv::Mat flow_output;
        double inference_time;

        std::cout << "\n=== Processing image pair ===" << std::endl;

        if (!processImages(engine.get(), img1, img2, flow_output, inference_time)) {
            std::cerr << "Error processing images" << std::endl;
            return -1;
        }

        total_inference_time = inference_time;

        // Resize flow to match image size
        cv::Mat flow_resized;
        cv::resize(flow_output, flow_resized, cv::Size(img1.cols, img1.rows));

        // Create side-by-side display
        cv::Mat display(img1.rows, img1.cols * 2, CV_8UC3);
        img1.copyTo(display(cv::Rect(0, 0, img1.cols, img1.rows)));
        flow_resized.copyTo(display(cv::Rect(img1.cols, 0, img1.cols, img1.rows)));

#ifdef SHOW_IMAGE
        cv::imshow("Image1 vs Flow", display);
        cv::waitKey(0);
#endif

        cv::imwrite("output_flow_trt.jpg", display);
        std::cout << "\nSaved output_flow_trt.jpg" << std::endl;

    } else {
        std::cerr << "Error: Invalid mode. Choose 'video' or 'image'" << std::endl;
        return -1;
    }

    auto total_end = std::chrono::high_resolution_clock::now();
    double total_time = std::chrono::duration<double>(total_end - total_start).count();

    // Print summary
    std::cout << "\n=== Processing Summary ===" << std::endl;
    std::cout << "Total frames: " << frame_count << std::endl;
    std::cout << "Total time: " << total_time << "s" << std::endl;
    if (mode == "video" && frame_count > 0) {
        std::cout << "Average FPS: " << frame_count / total_time << std::endl;
    }
    std::cout << "Total inference time: " << total_inference_time << "s" << std::endl;
    std::cout << "Avg inference time: " << total_inference_time / frame_count << "s" << std::endl;

    cv::destroyAllWindows();
    return 0;
}