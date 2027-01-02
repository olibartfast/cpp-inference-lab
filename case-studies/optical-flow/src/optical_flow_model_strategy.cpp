#include "../include/optical_flow_model_strategy.hpp"
#include <cmath>
#include <stdexcept>

// Constants for color wheel
const int RY = 15, YG = 6, GC = 4, CB = 11, BM = 13, MR = 6;

OpticalFlowModelStrategy::OpticalFlowModelStrategy(int input_width, int input_height)
    : device_(torch::kCPU), has_cuda_(false),
      input_width_(input_width), input_height_(input_height) {
}

bool OpticalFlowModelStrategy::initialize(const std::string& model_path) {
    try {
        // Check for CUDA availability
#ifdef TORCH_CUDA_AVAILABLE
        if (torch::cuda::is_available()) {
            device_ = torch::Device(torch::kCUDA);
            has_cuda_ = true;
            std::cout << "[Optical Flow] Using CUDA GPU" << std::endl;
        } else {
            std::cout << "[Optical Flow] CUDA not available, using CPU" << std::endl;
        }
#else
        std::cout << "[Optical Flow] Built without CUDA support, using CPU" << std::endl;
#endif

        // Load the TorchScript model
        model_ = torch::jit::load(model_path);
        model_.to(device_);
        model_.eval();

        std::cout << "[Optical Flow] Model loaded successfully from: " << model_path << std::endl;
        return true;
    } catch (const c10::Error& e) {
        std::cerr << "[Optical Flow] Error loading model: " << e.what() << std::endl;
        return false;
    }
}

torch::Tensor OpticalFlowModelStrategy::preprocessFrame(const cv::Mat& frame) {
    if (frame.empty()) {
        throw std::runtime_error("Input frame is empty");
    }

    cv::Mat processed_frame;
    cv::cvtColor(frame, processed_frame, cv::COLOR_BGR2RGB);

    cv::Mat resized, float_img;
    cv::resize(processed_frame, resized, cv::Size(input_width_, input_height_));
    resized.convertTo(float_img, CV_32F, 1.0 / 255.0);
    float_img = (float_img - 0.5) / 0.5;

    torch::Tensor tensor = torch::from_blob(float_img.data,
                                          {1, input_height_, input_width_, 3},
                                          torch::kFloat)
                              .to(device_)
                              .permute({0, 3, 1, 2})
                              .clone();

    return tensor;
}

cv::Mat OpticalFlowModelStrategy::compute(const cv::Mat& frame1, const cv::Mat& frame2) {
    auto start = std::chrono::high_resolution_clock::now();

    try {
        auto input1 = preprocessFrame(frame1);
        auto input2 = preprocessFrame(frame2);

        torch::NoGradGuard no_grad;
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input1);
        inputs.push_back(input2);

        auto result = model_.forward(inputs);

#ifdef TORCH_CUDA_AVAILABLE
        if (has_cuda_) {
            torch::cuda::synchronize();
        }
#endif

        torch::Tensor output;
        if (result.isTensor()) {
            output = result.toTensor();
        } else if (result.isList()) {
            auto list = result.toListRef();
            output = list.back().toTensor();
        } else {
            throw std::runtime_error("Unsupported output type from model");
        }

#ifdef TORCH_CUDA_AVAILABLE
        if (has_cuda_) {
            output = output.cpu();
        }
#endif

        auto end = std::chrono::high_resolution_clock::now();
        last_compute_time_ = std::chrono::duration<double>(end - start).count();

        // Convert tensor to cv::Mat for return
        auto flow_cpu = output.squeeze().permute({1, 2, 0}).contiguous().detach();
        cv::Mat flow_mat(flow_cpu.size(0), flow_cpu.size(1), CV_32FC2);
        std::memcpy(flow_mat.data, flow_cpu.data_ptr<float>(),
                    flow_cpu.numel() * sizeof(float));

        last_flow_ = flow_mat.clone();
        return flow_mat;

    } catch (const std::exception& e) {
        std::cerr << "[Optical Flow] Computation error: " << e.what() << std::endl;
        return cv::Mat();
    }
}

cv::Mat OpticalFlowModelStrategy::makeColorwheel() {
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

cv::Mat OpticalFlowModelStrategy::visualize(const cv::Mat& flow) {
    if (flow.empty()) {
        return cv::Mat();
    }

    cv::Mat flow_parts[2];
    cv::split(flow, flow_parts);
    cv::Mat u = flow_parts[0], v = flow_parts[1];

    cv::Mat magnitude, angle;
    cv::cartToPolar(u, v, magnitude, angle);

    double mag_max;
    cv::minMaxLoc(magnitude, nullptr, &mag_max);
    if (mag_max > 0) {
        magnitude /= mag_max;
    }

    angle *= (1.0 / (2 * CV_PI));
    angle += 0.5;

    cv::Mat colorwheel = makeColorwheel();
    const int ncols = colorwheel.rows;
    cv::Mat flow_color(flow.size(), CV_8UC3);

    for (int i = 0; i < flow.rows; ++i) {
        for (int j = 0; j < flow.cols; ++j) {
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

double OpticalFlowModelStrategy::getLastComputeTime() const {
    return last_compute_time_;
}

std::string OpticalFlowModelStrategy::getName() const {
    return "Optical Flow";
}

std::string OpticalFlowModelStrategy::getInfo() const {
    std::stringstream ss;
    ss << "Deep Learning Optical Flow Model\n";
    ss << "Type: Deep Learning\n";
    ss << "Device: " << (has_cuda_ ? "GPU (CUDA)" : "CPU") << "\n";
    ss << "Input Size: " << input_width_ << "x" << input_height_;
    return ss.str();
}

bool OpticalFlowModelStrategy::usesGPU() const {
    return has_cuda_;
}
