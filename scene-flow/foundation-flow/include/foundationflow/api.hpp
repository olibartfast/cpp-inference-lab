#pragma once

#include <foundationflow/config.hpp>
#include <foundationflow/types.hpp>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>

namespace foundationflow {

/**
 * C++ FoundationFlow inference engine.
 *
 * Loads the converted safetensors weights once and runs FP32 inference with LibTorch on CPU or
 * CUDA ("cpu" or "cuda"). Inputs follow docs/pipeline-contract.md: OpenCV BGR uint8 images,
 * depth in metres, and shared pinhole intrinsics. The output is the public metric SceneFlowResult.
 */
class FoundationFlow {
  public:
    static std::unique_ptr<FoundationFlow> from_pretrained(const std::string &weights_path,
                                                           const std::string &device = "cpu");

    ~FoundationFlow();
    FoundationFlow(FoundationFlow &&) noexcept;
    FoundationFlow &operator=(FoundationFlow &&) noexcept;
    FoundationFlow(const FoundationFlow &) = delete;
    FoundationFlow &operator=(const FoundationFlow &) = delete;

    /**
     * Run dense scene flow from frame 1 to frame 2.
     *
     * @param bgr_image1, bgr_image2 CV_8UC3 BGR images of the same size.
     * @param depth1_meters, depth2_meters CV_32F/CV_64F depth in metres, same size as images.
     * @param intrinsics shared pinhole intrinsics (fx, fy, cx, cy).
     * @param depth_scale model depth units per metre (2.0 indoor default; ~0.19 driving).
     * @param camera_motion_fusion override the training-free inverse-depth fusion postprocess;
     *        std::nullopt follows the checkpoint config.
     */
    [[nodiscard]] SceneFlowResult predict(const cv::Mat &bgr_image1, const cv::Mat &bgr_image2,
                                          const cv::Mat &depth1_meters, const cv::Mat &depth2_meters,
                                          const Intrinsics &intrinsics, float depth_scale = kDefaultDepthScale,
                                          std::optional<bool> camera_motion_fusion = std::nullopt) const;

  private:
    struct Impl;
    explicit FoundationFlow(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace foundationflow
