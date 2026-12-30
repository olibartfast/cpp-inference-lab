#include "engine_internal.hpp"

#include <cmath>
#include <foundationflow/api.hpp>
#include <foundationflow/postprocessing.hpp>
#include <foundationflow/preprocessing.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace foundationflow::internal {

torch::Tensor model_forward(const WeightStore &weights, const torch::Tensor &image1, const torch::Tensor &image2,
                            const torch::Tensor &depth1, const torch::Tensor &depth2, const torch::Tensor &intrinsics,
                            const ModelConfig &config, bool camera_motion_fusion) {
    const BackboneFeatures features = backbone_forward_pair(weights, image1, image2, config);
    return direct_head_forward(weights, image1, depth1, depth2, intrinsics, features, config, camera_motion_fusion);
}

} // namespace foundationflow::internal

namespace foundationflow {
namespace {

torch::Device parse_device(const std::string &device) {
    if (device == "cpu") {
        return torch::Device(torch::kCPU);
    }
    if (device == "cuda" || device == "cuda:0") {
        return torch::Device(torch::kCUDA, 0);
    }
    throw std::invalid_argument("unsupported device '" + device + "' (expected cpu, cuda, or cuda:0)");
}

} // namespace

struct FoundationFlow::Impl {
    Impl(const std::string &weights_path, const std::string &device_name)
        : device(parse_device(device_name)), weights(weights_path, device), config(weights.config()) {}
    torch::Device device;
    internal::WeightStore weights;
    ModelConfig config;
};

FoundationFlow::FoundationFlow(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
FoundationFlow::~FoundationFlow() = default;
FoundationFlow::FoundationFlow(FoundationFlow &&) noexcept = default;
FoundationFlow &FoundationFlow::operator=(FoundationFlow &&) noexcept = default;

std::unique_ptr<FoundationFlow> FoundationFlow::from_pretrained(const std::string &weights_path,
                                                                const std::string &device) {
    auto impl = std::make_unique<Impl>(weights_path, device);
    return std::unique_ptr<FoundationFlow>(new FoundationFlow(std::move(impl)));
}

SceneFlowResult FoundationFlow::predict(const cv::Mat &bgr_image1, const cv::Mat &bgr_image2,
                                        const cv::Mat &depth1_meters, const cv::Mat &depth2_meters,
                                        const Intrinsics &intrinsics, float depth_scale,
                                        std::optional<bool> camera_motion_fusion) const {
    if (!std::isfinite(intrinsics.fx) || !std::isfinite(intrinsics.fy) || !std::isfinite(intrinsics.cx) ||
        !std::isfinite(intrinsics.cy) || intrinsics.fx == 0.0F || intrinsics.fy == 0.0F) {
        throw std::invalid_argument("intrinsics must be finite with non-zero fx and fy");
    }
    const PreparedInputs prepared = prepare_images_and_depths(bgr_image1, bgr_image2, depth1_meters, depth2_meters,
                                                              depth_scale, impl_->config.coarsest_scale);
    const int min_padded = 4 * impl_->config.coarsest_scale;
    if (prepared.padded_height < min_padded || prepared.padded_width < min_padded) {
        throw std::invalid_argument(
            "input is too small: padded dimensions must be at least " + std::to_string(min_padded) + " pixels (got " +
            std::to_string(prepared.padded_width) + "x" + std::to_string(prepared.padded_height) + ")");
    }

    torch::NoGradGuard no_grad;
    const auto options = torch::TensorOptions().dtype(torch::kFloat32);
    const int64_t pad_h = prepared.padded_height;
    const int64_t pad_w = prepared.padded_width;
    auto mutable_data = [](const auto &values) { return const_cast<void *>(static_cast<const void *>(values.data())); };
    torch::Tensor image1 = torch::from_blob(mutable_data(prepared.image1), {1, 3, pad_h, pad_w}, options);
    torch::Tensor image2 = torch::from_blob(mutable_data(prepared.image2), {1, 3, pad_h, pad_w}, options);
    torch::Tensor depth1 = torch::from_blob(mutable_data(prepared.depth1), {1, pad_h, pad_w}, options);
    torch::Tensor depth2 = torch::from_blob(mutable_data(prepared.depth2), {1, pad_h, pad_w}, options);
    std::vector<float> intrinsics_values{intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy};
    torch::Tensor intrinsics_tensor = torch::from_blob(mutable_data(intrinsics_values), {1, 4}, options);

    if (!impl_->device.is_cpu()) {
        image1 = image1.to(impl_->device);
        image2 = image2.to(impl_->device);
        depth1 = depth1.to(impl_->device);
        depth2 = depth2.to(impl_->device);
        intrinsics_tensor = intrinsics_tensor.to(impl_->device);
    }
    const bool use_fusion = camera_motion_fusion.value_or(impl_->config.camera_motion_fusion_enabled);
    torch::Tensor flow = internal::model_forward(impl_->weights, image1, image2, depth1, depth2, intrinsics_tensor,
                                                 impl_->config, use_fusion);
    flow = flow.to(torch::kCPU).to(torch::kFloat32).contiguous();

    const std::span<const float> flow_span(flow.data_ptr<float>(), static_cast<std::size_t>(flow.numel()));
    const std::span<const float> depth_span(prepared.depth1.data(), prepared.depth1.size());
    return decode_scene_flow(flow_span, prepared.padded_height, prepared.padded_width, depth_span,
                             prepared.original_height, prepared.original_width, intrinsics, depth_scale,
                             impl_->config.max_depth_ratio);
}

} // namespace foundationflow
