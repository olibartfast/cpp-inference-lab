#ifndef SPARSE_FLOW_STRATEGY_HPP
#define SPARSE_FLOW_STRATEGY_HPP

#include "optical_flow_strategy.hpp"
#include <opencv2/video/tracking.hpp>
#include <chrono>

/**
 * @brief Lucas-Kanade sparse optical flow strategy
 *
 * Tracks keypoints (features) between frames using the pyramidal Lucas-Kanade method.
 * Very fast but only computes flow for sparse keypoints, not dense flow.
 */
class LucasKanadeStrategy : public OpticalFlowStrategy {
public:
    LucasKanadeStrategy(int max_corners = 500, double quality_level = 0.01,
                       double min_distance = 10.0, int block_size = 3);

    bool initialize(const std::string& params = "") override;
    cv::Mat compute(const cv::Mat& frame1, const cv::Mat& frame2) override;
    cv::Mat visualize(const cv::Mat& flow) override;
    double getLastComputeTime() const override;
    std::string getName() const override;
    std::string getInfo() const override;
    bool usesGPU() const override { return false; }

private:
    int max_corners_;
    double quality_level_;
    double min_distance_;
    int block_size_;

    std::vector<cv::Point2f> prev_points_;
    std::vector<cv::Point2f> curr_points_;
    std::vector<uchar> status_;

    cv::Mat createDenseFlowVisualization(const cv::Mat& frame,
                                        const std::vector<cv::Point2f>& prev_pts,
                                        const std::vector<cv::Point2f>& curr_pts,
                                        const std::vector<uchar>& status);
};

#endif // SPARSE_FLOW_STRATEGY_HPP
