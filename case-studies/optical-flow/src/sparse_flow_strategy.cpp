#include "../include/sparse_flow_strategy.hpp"
#include <opencv2/imgproc.hpp>

LucasKanadeStrategy::LucasKanadeStrategy(int max_corners, double quality_level,
                                       double min_distance, int block_size)
    : max_corners_(max_corners), quality_level_(quality_level),
      min_distance_(min_distance), block_size_(block_size) {
}

bool LucasKanadeStrategy::initialize(const std::string& params) {
    std::cout << "[Lucas-Kanade] Initialized with parameters:" << std::endl;
    std::cout << "  Max corners: " << max_corners_ << std::endl;
    std::cout << "  Quality level: " << quality_level_ << std::endl;
    std::cout << "  Min distance: " << min_distance_ << std::endl;
    std::cout << "  Block size: " << block_size_ << std::endl;
    return true;
}

cv::Mat LucasKanadeStrategy::compute(const cv::Mat& frame1, const cv::Mat& frame2) {
    auto start = std::chrono::high_resolution_clock::now();

    cv::Mat gray1, gray2;
    cv::cvtColor(frame1, gray1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(frame2, gray2, cv::COLOR_BGR2GRAY);

    // Detect features in first frame
    prev_points_.clear();
    cv::goodFeaturesToTrack(gray1, prev_points_, max_corners_, quality_level_,
                           min_distance_, cv::Mat(), block_size_);

    if (prev_points_.empty()) {
        last_compute_time_ = 0.0;
        return cv::Mat();
    }

    // Calculate optical flow using Lucas-Kanade
    std::vector<float> err;
    cv::Size winSize(21, 21);
    cv::TermCriteria termcrit(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);

    cv::calcOpticalFlowPyrLK(gray1, gray2, prev_points_, curr_points_,
                            status_, err, winSize, 3, termcrit, 0, 0.001);

    auto end = std::chrono::high_resolution_clock::now();
    last_compute_time_ = std::chrono::duration<double>(end - start).count();

    // Create a sparse flow representation (for visualization purposes)
    // We'll return an image with the flow vectors drawn on it
    return createDenseFlowVisualization(frame2, prev_points_, curr_points_, status_);
}

cv::Mat LucasKanadeStrategy::createDenseFlowVisualization(
    const cv::Mat& frame,
    const std::vector<cv::Point2f>& prev_pts,
    const std::vector<cv::Point2f>& curr_pts,
    const std::vector<uchar>& status) {

    cv::Mat vis_frame = frame.clone();

    // Draw the tracks
    for (size_t i = 0; i < prev_pts.size(); i++) {
        if (status[i]) {
            // Draw line from previous to current position
            cv::line(vis_frame, prev_pts[i], curr_pts[i], cv::Scalar(0, 255, 0), 2);
            // Draw circle at current position
            cv::circle(vis_frame, curr_pts[i], 5, cv::Scalar(0, 255, 0), -1);
        }
    }

    return vis_frame;
}

cv::Mat LucasKanadeStrategy::visualize(const cv::Mat& flow) {
    // For sparse flow, the flow is already visualized in compute()
    // This method returns the flow as-is
    return flow;
}

double LucasKanadeStrategy::getLastComputeTime() const {
    return last_compute_time_;
}

std::string LucasKanadeStrategy::getName() const {
    return "Lucas-Kanade";
}

std::string LucasKanadeStrategy::getInfo() const {
    std::stringstream ss;
    ss << "Lucas-Kanade Sparse Optical Flow\n";
    ss << "Type: Classical (Keypoint-based)\n";
    ss << "Device: CPU\n";
    ss << "Max Features: " << max_corners_ << "\n";
    ss << "Tracked Points: " << prev_points_.size();
    return ss.str();
}
