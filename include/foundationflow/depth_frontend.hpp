#pragma once

#include <foundationflow/types.hpp>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <utility>
#include <vector>

namespace foundationflow {

/// Selects the depth source used before FoundationFlow scene-flow inference.
///
/// Precomputed keeps the original API/CLI behavior (depth1/depth2 files supplied by the
/// caller). The other backends estimate depth at runtime from RGB images using ONNX Runtime
/// (-DFOUNDATIONFLOW_WITH_ONNX_RUNTIME=ON) or, in external FetchContent mode, the fetched
/// libraries' native TensorRT 11 backends (-DFOUNDATIONFLOW_USE_EXTERNAL_DEPTH_REPOS=ON,
/// -DFOUNDATIONFLOW_DEPTH_USE_TENSORRT=ON).
enum class DepthBackend {
    Precomputed,
    DepthAnythingV2,
    DepthAnythingV3,
    FoundationStereo,
};

/// Stable backend names and aliases accepted by parse_depth_backend():
///   precomputed: precomputed, none, files, depth-files
///   DA V2:       da2, depth-anything-v2, depthanythingv2
///   DA V3:       da3, depth-anything-v3, depthanythingv3, da3-metric
///   FS:          foundationstereo, foundation-stereo, fs
DepthBackend parse_depth_backend(const std::string &name);
const char *depth_backend_name(DepthBackend backend) noexcept;
bool depth_backend_requires_stereo(DepthBackend backend) noexcept;
bool depth_backend_requires_model(DepthBackend backend) noexcept;

/// True when this binary was compiled with ONNX Runtime depth backend support. False in the
/// external native TensorRT depth build, even if ONNX Runtime is linked for other targets.
bool depth_frontend_compiled_with_onnx_runtime() noexcept;

/// Returns ONNX Runtime execution providers available in this build (empty if not compiled or
/// when the external native TensorRT depth backends are selected).
std::vector<std::string> depth_frontend_available_providers();

struct DepthFrontendConfig {
    DepthBackend backend{DepthBackend::Precomputed};
    /// Model path (`.onnx`, or `.engine`/`.trt`/`.plan` in the native TensorRT build). Required
    /// for DA V2, DA V3, and FoundationStereo.
    std::string model_path;
    /// ONNX Runtime provider: cpu, cuda, or tensorrt (also accepted: CPU/CUDA/TRT). In the
    /// external native TensorRT build it must be tensorrt (aliases trt/engine accepted).
    std::string device{"cpu"};
    /// Dynamic-input models: DA V2 defaults to 518 square, DA V3 uses 504 with patch-14
    /// alignment. Fixed-shape models use their exported input dimensions.
    int process_res{0};
    /// FoundationStereo only: rectified stereo baseline in metres (must be > 0).
    float baseline_m{0.0F};
    /// FoundationStereo only: disparities at or below this value become zero depth.
    float min_disparity{0.5F};
};

/// Helpers shared with unit tests and the CLI. They mirror the exported ONNX model contracts
/// from the referenced upstream/sibling implementations.
int depth_round_to_multiple(int value, int multiple) noexcept;
/// Resize geometry used by Depth Anything 3 dynamic exports: longest side process_res,
/// rounded to nearest patch_size multiple (default patch 14).
std::pair<int, int> compute_depth_anything3_input_size(int frame_height, int frame_width, int process_res,
                                                       int patch_size = 14) noexcept;
/// Metric scale for DA3Metric models: focal_px_at_model_input / 300.
/// focal_px_at_model_input is the mean of fx and fy after scaling intrinsics from the frame
/// geometry to the model input geometry.
float compute_depth_anything3_metric_scale(const Intrinsics &intrinsics, int frame_width, int frame_height,
                                           int input_width, int input_height);
/// Convert FoundationStereo disparity (pixels at model resolution) to metric depth in metres:
/// depth = focal * baseline / disparity, with non-finite / <= min_disparity pixels set to zero.
cv::Mat depth_from_stereo_disparity(const cv::Mat &disparity_px, float focal_px, float baseline_m,
                                    float min_disparity = 0.5F);

/// Runtime-switchable depth frontend.
///
/// Model contracts:
/// - DepthAnythingV2: DA-V2-Metric-*-Small ONNX exported with input `pixel_values`
///   [1,3,H,W], output `predicted_depth` [1,H,W] (depth already in metres). Preprocessing:
///   direct resize, BGR->RGB, [0,1] + ImageNet normalization; output resized with cubic.
/// - DepthAnythingV3: DA3Metric-Large ONNX exported by depth-anything-3-cpp-inference/neuriplo
///   with one image input (commonly `image` [1,3,H,W]) and raw canonical output depth [1,H,W];
///   metric = raw * focal_at_model_input / 300. Dynamic inputs use aspect-preserving resize
///   with patch-14 alignment; fixed inputs use their exported dimensions.
/// - FoundationStereo: stereo ONNX exported by NVlabs/FoundationStereo with `left` and `right`
///   inputs (BGR->RGB float32 0..255, fixed input dimensions) and one `disp` [1,H,W] output.
///   Rectified stereo images and a positive baseline are required.
class DepthFrontend {
  public:
    static std::unique_ptr<DepthFrontend> create(const DepthFrontendConfig &config);

    ~DepthFrontend();
    DepthFrontend(DepthFrontend &&) noexcept;
    DepthFrontend &operator=(DepthFrontend &&) noexcept;
    DepthFrontend(const DepthFrontend &) = delete;
    DepthFrontend &operator=(const DepthFrontend &) = delete;

    [[nodiscard]] DepthBackend backend() const noexcept;
    [[nodiscard]] const DepthFrontendConfig &config() const noexcept;

    /// Monocular depth in metres for DA V2 / DA V3 (not valid for FoundationStereo).
    [[nodiscard]] cv::Mat estimate_monocular(const cv::Mat &bgr_image, const Intrinsics &intrinsics) const;

    /// Stereo depth in metres for FoundationStereo (left/right must be same-size BGR uint8).
    [[nodiscard]] cv::Mat estimate_stereo(const cv::Mat &left_bgr, const cv::Mat &right_bgr,
                                          const Intrinsics &intrinsics) const;

  private:
    struct Impl;
    explicit DepthFrontend(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace foundationflow
