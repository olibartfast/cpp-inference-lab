#ifndef DENSE_FLOW_STRATEGY_HPP
#define DENSE_FLOW_STRATEGY_HPP

#include "optical_flow_strategy.hpp"
#include <opencv2/optflow.hpp>
#include <opencv2/video/tracking.hpp>
#include <chrono>

/**
 * @brief Base class for dense optical flow strategies
 */
class DenseFlowStrategy : public OpticalFlowStrategy {
public:
    virtual ~DenseFlowStrategy() = default;

    cv::Mat visualize(const cv::Mat& flow) override;
    double getLastComputeTime() const override;
    bool usesGPU() const override { return false; }

protected:
    cv::Mat makeColorwheel();
};

/**
 * @brief Farneback dense optical flow algorithm
 *
 * Classical polynomial expansion-based method.
 * Fast but less accurate than deep learning methods.
 */
class FarnebackStrategy : public DenseFlowStrategy {
public:
    FarnebackStrategy(double pyr_scale = 0.5, int levels = 3, int winsize = 15,
                     int iterations = 3, int poly_n = 5, double poly_sigma = 1.2);

    bool initialize(const std::string& params = "") override;
    cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) override;
    std::string getName() const override;
    std::string getInfo() const override;

private:
    double pyr_scale_;
    int levels_;
    int winsize_;
    int iterations_;
    int poly_n_;
    double poly_sigma_;
};

/**
 * @brief DIS (Dense Inverse Search) optical flow algorithm
 *
 * Fast dense optical flow with good quality/speed trade-off.
 */
class DISStrategy : public DenseFlowStrategy {
public:
    enum Preset {
        ULTRAFAST = cv::DISOpticalFlow::PRESET_ULTRAFAST,
        FAST = cv::DISOpticalFlow::PRESET_FAST,
        MEDIUM = cv::DISOpticalFlow::PRESET_MEDIUM
    };

    DISStrategy(Preset preset = MEDIUM);

    bool initialize(const std::string& params = "") override;
    cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) override;
    std::string getName() const override;
    std::string getInfo() const override;

private:
    Preset preset_;
    cv::Ptr<cv::DISOpticalFlow> dis_;
};

#ifdef HAVE_OPENCV_CUDAOPTFLOW
/**
 * @brief GPU-accelerated Farneback optical flow (if CUDA is available)
 */
class FarnebackCudaStrategy : public DenseFlowStrategy {
public:
    FarnebackCudaStrategy(double pyr_scale = 0.5, int levels = 5, int winsize = 13,
                         int iterations = 10, int poly_n = 5, double poly_sigma = 1.1);

    bool initialize(const std::string& params = "") override;
    cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) override;
    std::string getName() const override;
    std::string getInfo() const override;
    bool usesGPU() const override { return true; }

private:
    cv::Ptr<cv::cuda::FarnebackOpticalFlow> farneback_cuda_;
    double pyr_scale_;
    int levels_;
    int winsize_;
    int iterations_;
    int poly_n_;
    double poly_sigma_;
};
#endif

#endif // DENSE_FLOW_STRATEGY_HPP
