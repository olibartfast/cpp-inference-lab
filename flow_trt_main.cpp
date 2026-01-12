#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <fstream>
#include <memory>
#include <chrono>
#include <vector>
#include <numeric>

// #define SHOW_IMAGE

// --- Configuration ---
// YOU MUST CHECK YOUR ONNX MODEL FOR THESE NAMES
const char* INPUT_BLOB_NAME_1 = "input1"; 
const char* INPUT_BLOB_NAME_2 = "input2";
const char* OUTPUT_BLOB_NAME = "output";

// Constants for color wheel
const int RY = 15, YG = 6, GC = 4, CB = 11, BM = 13, MR = 6;

// --- CUDA Helper Macros ---
#define CHECK_CUDA(status) \
    do { \
        if (status != 0) { \
            std::cerr << "Cuda failure: " << status << " at line " << __LINE__ << std::endl; \
            abort(); \
        } \
    } while (0)

// --- TensorRT Logger ---
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

// --- Custom Deleter for TRT Objects ---
struct TRTDestroyer {
    template <typename T>
    void operator()(T* obj) const {
        if (obj) delete obj; // TRT 10.x uses C++ delete for runtime objects usually, or obj->destroy() depending on interface history.
                             // For 10.x specifically, IRuntime, IEngine, IContext are strictly distinct.
                             // Safest modern C++ wrapper for TRT often relies on unique_ptrs wrapping the raw interfaces.
                             // However, strictly speaking, TRT objects created by create* methods should be deleted.
        if (obj) delete obj;
    }
};

// --- Helper: Load Engine File ---
std::vector<char> loadEngineFile(const std::string& fileName) {
    std::ifstream file(fileName, std::ios::binary | std::ios::ate);
    if (!file.good()) throw std::runtime_error("Error reading engine file");
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    file.read(buffer.data(), size);
    return buffer;
}

// --- Preprocessing: OpenCV Mat -> Float Planar Vector (CHW) ---
// Performs Resize -> Normalize (0-1) -> Normalize (-1 to 1) -> HWC to CHW
void preprocessFrame(const cv::Mat& frame, int height, int width, std::vector<float>& host_buffer) {
    if (frame.empty()) throw std::runtime_error("Input frame is empty");

    cv::Mat processed_frame;
    cv::cvtColor(frame, processed_frame, cv::COLOR_BGR2RGB);

    cv::Mat resized;
    cv::resize(processed_frame, resized, cv::Size(width, height));

    // Convert to float and Normalize to 0-1
    cv::Mat float_img;
    resized.convertTo(float_img, CV_32F, 1.0 / 255.0);

    // Normalize to -1 to 1: (x - 0.5) / 0.5
    // HWC to CHW conversion loop
    int vol_ch = height * width;
    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                float val = float_img.at<cv::Vec3f>(h, w)[c];
                val = (val - 0.5f) / 0.5f;
                host_buffer[c * vol_ch + h * width + w] = val;
            }
        }
    }
}

// --- Color Wheel Helper ---
cv::Mat makeColorwheel() {
    const int ncols = RY + YG + GC + CB + BM + MR;
    cv::Mat colorwheel(ncols, 1, CV_8UC3);
    int col = 0;
    // RY
    for (int i = 0; i < RY; ++i, ++col) colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255, 255 * i / RY, 0);
    // YG
    for (int i = 0; i < YG; ++i, ++col) colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255 - 255 * i / YG, 255, 0);
    // GC
    for (int i = 0; i < GC; ++i, ++col) colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(0, 255, 255 * i / GC);
    // CB
    for (int i = 0; i < CB; ++i, ++col) colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(0, 255 - 255 * i / CB, 255);
    // BM
    for (int i = 0; i < BM; ++i, ++col) colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255 * i / BM, 0, 255);
    // MR
    for (int i = 0; i < MR; ++i, ++col) colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255, 0, 255 - 255 * i / MR);
    return colorwheel;
}

// --- Visualization: Raw Float Pointer (CHW) -> OpenCV Mat ---
cv::Mat visualizeFlow(const std::vector<float>& flow_data, int h, int w) {
    // flow_data is assumed to be 1x2xHxW (CHW) flattened
    cv::Mat flow_mat(h, w, CV_32FC2);
    
    int area = h * w;
    const float* u_ptr = flow_data.data();          // Channel 0
    const float* v_ptr = flow_data.data() + area;   // Channel 1

    // Convert CHW (Planar) to HWC (Interleaved) for OpenCV
    for(int i=0; i<h; ++i) {
        for(int j=0; j<w; ++j) {
            int idx = i*w + j;
            flow_mat.at<cv::Vec2f>(i, j) = cv::Vec2f(u_ptr[idx], v_ptr[idx]);
        }
    }

    cv::Mat flow_parts[2];
    cv::split(flow_mat, flow_parts);
    cv::Mat u = flow_parts[0], v = flow_parts[1];

    cv::Mat magnitude, angle;
    cv::cartToPolar(u, v, magnitude, angle);

    double mag_max;
    cv::minMaxLoc(magnitude, 0, &mag_max);
    if (mag_max > 0) magnitude /= mag_max;

    angle *= (1.0 / (2 * CV_PI));
    angle += 0.5;

    cv::Mat colorwheel = makeColorwheel();
    const int ncols = colorwheel.rows;
    cv::Mat flow_color(flow_mat.size(), CV_8UC3);

    for (int i = 0; i < flow_mat.rows; ++i) {
        for (int j = 0; j < flow_mat.cols; ++j) {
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
                if (mag <= 1) col = 255 - mag * (255 - col);
                else col *= 0.75;
                color[ch] = static_cast<uchar>(col);
            }
            flow_color.at<cv::Vec3b>(i, j) = color;
        }
    }
    return flow_color;
}

// --- Main ---
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <mode> <engine_path> [video_path | image1_path image2_path]\n";
        std::cerr << "Note: engine_path must be a TensorRT .engine/.plan file, NOT a .pt file.\n";
        return -1;
    }

    std::string mode = argv[1];
    std::string model_path = argv[2];
    std::string video_path, image1_path, image2_path;

    if (mode == "video") {
        if (argc != 4) return -1;
        video_path = argv[3];
    } else if (mode == "image") {
        if (argc != 5) return -1;
        image1_path = argv[3];
        image2_path = argv[4];
    }

    // 1. Init TensorRT
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(gLogger));
    if (!runtime) return -1;

    // 2. Load Engine
    auto engineData = loadEngineFile(model_path);
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(engineData.data(), engineData.size()));
    if (!engine) {
        std::cerr << "Failed to load engine. Ensure it is a valid TensorRT 10.x engine file." << std::endl;
        return -1;
    }

    // 3. Create Context
    std::unique_ptr<nvinfer1::IExecutionContext> context(engine->createExecutionContext());
    if (!context) return -1;

    // 4. Setup Buffers & Dimensions
    // Defined in original snippet
    const int h = 520; 
    const int w = 960;
    const int c = 3;
    const int input_size = c * h * w;
    // Flow output is usually 2 channels
    const int output_c = 2;
    const int output_size = output_c * h * w;

    // Host Buffers
    std::vector<float> h_input1(input_size);
    std::vector<float> h_input2(input_size);
    std::vector<float> h_output(output_size);

    // Device Buffers
    void *d_input1 = nullptr, *d_input2 = nullptr, *d_output = nullptr;
    CHECK_CUDA(cudaMalloc(&d_input1, input_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_input2, input_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_output, output_size * sizeof(float)));

    // Bind tensors to context (TensorRT 10 specific way using names)
    context->setInputTensorAddress(INPUT_BLOB_NAME_1, d_input1);
    context->setInputTensorAddress(INPUT_BLOB_NAME_2, d_input2);
    context->setTensorAddress(OUTPUT_BLOB_NAME, d_output); // 'setTensorAddress' works for output

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));

    auto total_start_time = std::chrono::high_resolution_clock::now();
    double total_inference_time = 0.0;
    int frame_count = 0;

    try {
        if (mode == "video") {
            cv::VideoCapture cap(video_path);
            if (!cap.isOpened()) throw std::runtime_error("Cannot open video");

            int f_w = cap.get(cv::CAP_PROP_FRAME_WIDTH);
            int f_h = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
            double fps = cap.get(cv::CAP_PROP_FPS);
            
            cv::VideoWriter video_out("output.avi", cv::VideoWriter::fourcc('M','J','P','G'), fps, cv::Size(f_w * 2, f_h));
            
            cv::Mat frame, prev_frame, output_frame, display_frame;

            while (cap.read(frame)) {
                frame_count++;
                // keep copy for display/process
                if (prev_frame.empty()) {
                    prev_frame = frame.clone();
                    continue;
                }

                // Preprocess (CPU HWC -> CHW Planar)
                preprocessFrame(prev_frame, h, w, h_input1);
                preprocessFrame(frame, h, w, h_input2);

                auto inf_start = std::chrono::high_resolution_clock::now();

                // H2D
                CHECK_CUDA(cudaMemcpyAsync(d_input1, h_input1.data(), input_size * sizeof(float), cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_input2, h_input2.data(), input_size * sizeof(float), cudaMemcpyHostToDevice, stream));

                // Inference (EnqueueV3 is TRT 10 standard)
                bool status = context->enqueueV3(stream);
                if (!status) std::cerr << "Inference failed" << std::endl;

                // D2H
                CHECK_CUDA(cudaMemcpyAsync(h_output.data(), d_output, output_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                cudaStreamSynchronize(stream);

                auto inf_end = std::chrono::high_resolution_clock::now();
                double inf_sec = std::chrono::duration<double>(inf_end - inf_start).count();
                total_inference_time += inf_sec;
                std::cout << "Frame " << frame_count << " inf: " << inf_sec << "s" << std::endl;

                // Visualization
                output_frame = visualizeFlow(h_output, h, w); // Uses model dimensions
                cv::resize(output_frame, output_frame, cv::Size(f_w, f_h)); // Back to video dim

                display_frame = cv::Mat(f_h, f_w * 2, CV_8UC3);
                frame.copyTo(display_frame(cv::Rect(0, 0, f_w, f_h)));
                output_frame.copyTo(display_frame(cv::Rect(f_w, 0, f_w, f_h)));

                #ifdef SHOW_IMAGE
                cv::imshow("Flow", display_frame);
                if(cv::waitKey(1) == 'q') break;
                #endif
                
                video_out.write(display_frame);
                prev_frame = frame.clone();
            }
        } else if (mode == "image") {
            cv::Mat img1 = cv::imread(image1_path);
            cv::Mat img2 = cv::imread(image2_path);
            if(img1.empty() || img2.empty()) throw std::runtime_error("Load img failed");
            
            frame_count = 1;
            int f_w = img1.cols;
            int f_h = img1.rows;

            preprocessFrame(img1, h, w, h_input1);
            preprocessFrame(img2, h, w, h_input2);

            auto inf_start = std::chrono::high_resolution_clock::now();

            CHECK_CUDA(cudaMemcpyAsync(d_input1, h_input1.data(), input_size * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_input2, h_input2.data(), input_size * sizeof(float), cudaMemcpyHostToDevice, stream));
            
            context->enqueueV3(stream);
            
            CHECK_CUDA(cudaMemcpyAsync(h_output.data(), d_output, output_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
            cudaStreamSynchronize(stream);

            auto inf_end = std::chrono::high_resolution_clock::now();
            total_inference_time += std::chrono::duration<double>(inf_end - inf_start).count();

            cv::Mat output_frame = visualizeFlow(h_output, h, w);
            cv::resize(output_frame, output_frame, cv::Size(f_w, f_h));
            
            cv::Mat display_frame(f_h, f_w * 2, CV_8UC3);
            img1.copyTo(display_frame(cv::Rect(0, 0, f_w, f_h)));
            output_frame.copyTo(display_frame(cv::Rect(f_w, 0, f_w, f_h)));

            cv::imwrite("output_flow_trt.jpg", display_frame);
            std::cout << "Saved output_flow_trt.jpg" << std::endl;
        }

    } catch (const std::exception& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
    }

    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(d_input1);
    cudaFree(d_input2);
    cudaFree(d_output);

    // TRT objects (engine, runtime, context) handled by unique_ptr
    // Note: In strict TRT C++, 'delete' works if the object was created via create* methods and 
    // the headers define the virtual destructor correctly, which 10.x does.

    auto total_end = std::chrono::high_resolution_clock::now();
    std::cout << "Total time: " << std::chrono::duration<double>(total_end - total_start_time).count() << "s" << std::endl;
    std::cout << "Avg Inference: " << (frame_count ? total_inference_time/frame_count : 0) << "s" << std::endl;

    return 0;
}