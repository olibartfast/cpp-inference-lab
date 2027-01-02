#ifndef OPTICAL_FLOW_MODEL_STRATEGY_HPP
#define OPTICAL_FLOW_MODEL_STRATEGY_HPP

#include "optical_flow_strategy.hpp"
#include <torch/script.h>
#include <torch/torch.h>
#include <chrono>

/**
 * @brief Deep learning optical flow model strategy
 *
 * Deep learning-based optical flow using a TorchScript model.
 * Provides high accuracy but requires more computational resources.
 */
class OpticalFlowModelStrategy : public OpticalFlowStrategy {
public:
    OpticalFlowModelStrategy(int input_width = 960, int input_height = 520);
    ~OpticalFlowModelStrategy() override = default;

    bool initialize(const std::string& model_path) override;
    cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) override;
    cv::Mat visualize(const cv::Mat& flow) override;
    double getLastComputeTime() const override;
    std::string getName() const override;
    std::string getInfo() const override;
    bool usesGPU() const override;

private:
    torch::jit::script::Module model_;
    torch::Device device_;
    bool has_cuda_;
    int input_width_;
    int input_height_;
    cv::Mat last_flow_; // Store the last computed flow for visualization

    torch::Tensor preprocessFrame(const cv::Mat& frame);
    cv::Mat makeColorwheel();
    cv::Mat visualizeFlowInternal(const at::Tensor& flow_tensor);
};

#endif // OPTICAL_FLOW_MODEL_STRATEGY_HPP
