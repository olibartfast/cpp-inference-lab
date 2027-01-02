#include "../include/dense_flow_strategy.hpp"
#include <cmath>

// Constants for color wheel
const int RY_DENSE = 15, YG_DENSE = 6, GC_DENSE = 4, CB_DENSE = 11, BM_DENSE = 13, MR_DENSE = 6;

cv::Mat DenseFlowStrategy::makeColorwheel() {
    const int ncols = RY_DENSE + YG_DENSE + GC_DENSE + CB_DENSE + BM_DENSE + MR_DENSE;
    cv::Mat colorwheel(ncols, 1, CV_8UC3);

    int col = 0;
    for (int i = 0; i < RY_DENSE; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255, 255 * i / RY_DENSE, 0);
    for (int i = 0; i < YG_DENSE; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255 - 255 * i / YG_DENSE, 255, 0);
    for (int i = 0; i < GC_DENSE; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(0, 255, 255 * i / GC_DENSE);
    for (int i = 0; i < CB_DENSE; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(0, 255 - 255 * i / CB_DENSE, 255);
    for (int i = 0; i < BM_DENSE; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255 * i / BM_DENSE, 0, 255);
    for (int i = 0; i < MR_DENSE; ++i, ++col)
        colorwheel.at<cv::Vec3b>(col) = cv::Vec3b(255, 0, 255 - 255 * i / MR_DENSE);

    return colorwheel;
}

cv::Mat DenseFlowStrategy::visualize(const cv::Mat& flow) {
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

double DenseFlowStrategy::getLastComputeTime() const {
    return last_compute_time_;
}

// ============= Farneback Implementation =============

FarnebackStrategy::FarnebackStrategy(double pyr_scale, int levels, int winsize,
                                   int iterations, int poly_n, double poly_sigma)
    : pyr_scale_(pyr_scale), levels_(levels), winsize_(winsize),
      iterations_(iterations), poly_n_(poly_n), poly_sigma_(poly_sigma) {
}

bool FarnebackStrategy::initialize(const std::string& params) {
    std::cout << "[Farneback] Initialized with parameters:" << std::endl;
    std::cout << "  Pyramid scale: " << pyr_scale_ << std::endl;
    std::cout << "  Levels: " << levels_ << std::endl;
    std::cout << "  Window size: " << winsize_ << std::endl;
    std::cout << "  Iterations: " << iterations_ << std::endl;
    std::cout << "  Poly N: " << poly_n_ << std::endl;
    std::cout << "  Poly sigma: " << poly_sigma_ << std::endl;
    return true;
}

cv::Mat FarnebackStrategy::compute(const cv::Mat& frame1, const cv::Mat& frame2) {
    auto start = std::chrono::high_resolution_clock::now();

    cv::Mat gray1, gray2, flow;
    cv::cvtColor(frame1, gray1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(frame2, gray2, cv::COLOR_BGR2GRAY);

    cv::calcOpticalFlowFarneback(gray1, gray2, flow, pyr_scale_, levels_, winsize_,
                                 iterations_, poly_n_, poly_sigma_, 0);

    auto end = std::chrono::high_resolution_clock::now();
    last_compute_time_ = std::chrono::duration<double>(end - start).count();

    return flow;
}

std::string FarnebackStrategy::getName() const {
    return "Farneback";
}

std::string FarnebackStrategy::getInfo() const {
    std::stringstream ss;
    ss << "Farneback Dense Optical Flow\n";
    ss << "Type: Classical (Polynomial Expansion)\n";
    ss << "Device: CPU\n";
    ss << "Pyramid Levels: " << levels_ << ", Window: " << winsize_;
    return ss.str();
}

// ============= DIS Implementation =============

DISStrategy::DISStrategy(Preset preset) : preset_(preset) {
}

bool DISStrategy::initialize(const std::string& params) {
    dis_ = cv::DISOpticalFlow::create(static_cast<int>(preset_));

    std::string preset_name;
    switch (preset_) {
        case ULTRAFAST: preset_name = "ULTRAFAST"; break;
        case FAST: preset_name = "FAST"; break;
        case MEDIUM: preset_name = "MEDIUM"; break;
    }

    std::cout << "[DIS] Initialized with preset: " << preset_name << std::endl;
    return true;
}

cv::Mat DISStrategy::compute(const cv::Mat& frame1, const cv::Mat& frame2) {
    auto start = std::chrono::high_resolution_clock::now();

    cv::Mat gray1, gray2, flow;
    cv::cvtColor(frame1, gray1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(frame2, gray2, cv::COLOR_BGR2GRAY);

    dis_->calc(gray1, gray2, flow);

    auto end = std::chrono::high_resolution_clock::now();
    last_compute_time_ = std::chrono::duration<double>(end - start).count();

    return flow;
}

std::string DISStrategy::getName() const {
    return "DIS";
}

std::string DISStrategy::getInfo() const {
    std::stringstream ss;
    ss << "DIS (Dense Inverse Search) Optical Flow\n";
    ss << "Type: Classical (Patch Matching)\n";
    ss << "Device: CPU\n";
    std::string preset_name;
    switch (preset_) {
        case ULTRAFAST: preset_name = "ULTRAFAST"; break;
        case FAST: preset_name = "FAST"; break;
        case MEDIUM: preset_name = "MEDIUM"; break;
    }
    ss << "Preset: " << preset_name;
    return ss.str();
}

// ============= Farneback CUDA Implementation =============

#ifdef HAVE_OPENCV_CUDAOPTFLOW
FarnebackCudaStrategy::FarnebackCudaStrategy(double pyr_scale, int levels, int winsize,
                                           int iterations, int poly_n, double poly_sigma)
    : pyr_scale_(pyr_scale), levels_(levels), winsize_(winsize),
      iterations_(iterations), poly_n_(poly_n), poly_sigma_(poly_sigma) {
}

bool FarnebackCudaStrategy::initialize(const std::string& params) {
    try {
        farneback_cuda_ = cv::cuda::FarnebackOpticalFlow::create(
            levels_, pyr_scale_, false, winsize_, iterations_, poly_n_, poly_sigma_, 0);

        std::cout << "[Farneback-CUDA] Initialized with GPU acceleration" << std::endl;
        return true;
    } catch (const cv::Exception& e) {
        std::cerr << "[Farneback-CUDA] Initialization failed: " << e.what() << std::endl;
        return false;
    }
}

cv::Mat FarnebackCudaStrategy::compute(const cv::Mat& frame1, const cv::Mat& frame2) {
    auto start = std::chrono::high_resolution_clock::now();

    cv::Mat gray1, gray2;
    cv::cvtColor(frame1, gray1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(frame2, gray2, cv::COLOR_BGR2GRAY);

    cv::cuda::GpuMat d_gray1, d_gray2, d_flow;
    d_gray1.upload(gray1);
    d_gray2.upload(gray2);

    farneback_cuda_->calc(d_gray1, d_gray2, d_flow);

    cv::Mat flow;
    d_flow.download(flow);

    auto end = std::chrono::high_resolution_clock::now();
    last_compute_time_ = std::chrono::duration<double>(end - start).count();

    return flow;
}

std::string FarnebackCudaStrategy::getName() const {
    return "Farneback-CUDA";
}

std::string FarnebackCudaStrategy::getInfo() const {
    std::stringstream ss;
    ss << "Farneback Dense Optical Flow (GPU Accelerated)\n";
    ss << "Type: Classical (Polynomial Expansion)\n";
    ss << "Device: GPU (CUDA)\n";
    ss << "Pyramid Levels: " << levels_ << ", Window: " << winsize_;
    return ss.str();
}
#endif
