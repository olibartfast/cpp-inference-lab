#ifndef OPTICAL_FLOW_STRATEGY_HPP
#define OPTICAL_FLOW_STRATEGY_HPP

#include <opencv2/opencv.hpp>
#include <string>
#include <memory>

/**
 * @brief Abstract base class for optical flow estimation strategies
 *
 * This interface defines the contract for all optical flow algorithms.
 * Implementations can be deep learning-based (Optical Flow model), dense optical flow (Farneback),
 * or sparse/keypoint-based (Lucas-Kanade).
 */
class OpticalFlowStrategy {
public:
    virtual ~OpticalFlowStrategy() = default;

    /**
     * @brief Initialize the optical flow algorithm
     * @param params Algorithm-specific parameters (can be empty)
     * @return true if initialization successful, false otherwise
     */
    virtual bool initialize(const std::string& params = "") = 0;

    /**
     * @brief Compute optical flow between two frames
     * @param frame1 First frame (previous)
     * @param frame2 Second frame (current)
     * @return Optical flow as cv::Mat (2-channel float for dense, or visualization)
     */
    virtual cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) = 0;

    /**
     * @brief Get the last inference/computation time in seconds
     * @return Time in seconds
     */
    virtual double getLastComputeTime() const = 0;

    /**
     * @brief Visualize the optical flow as a color-coded image
     * @param flow The flow field to visualize
     * @return Color visualization of the flow
     */
    virtual cv::Mat visualize(const cv::Mat& flow) = 0;

    /**
     * @brief Get the name of the algorithm
     * @return Algorithm name
     */
    virtual std::string getName() const = 0;

    /**
     * @brief Get algorithm-specific information
     * @return Information string
     */
    virtual std::string getInfo() const = 0;

    /**
     * @brief Check if the algorithm uses GPU acceleration
     * @return true if GPU is used, false otherwise
     */
    virtual bool usesGPU() const = 0;

protected:
    double last_compute_time_ = 0.0;
};

using OpticalFlowStrategyPtr = std::shared_ptr<OpticalFlowStrategy>;

#endif // OPTICAL_FLOW_STRATEGY_HPP
