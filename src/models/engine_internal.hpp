#pragma once

#include <cstdint>
#include <foundationflow/config.hpp>
#include <foundationflow/types.hpp>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <torch/torch.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace foundationflow::internal {

class WeightStore {
  public:
    explicit WeightStore(const std::string &path, const torch::Device &device = torch::Device(torch::kCPU));
    [[nodiscard]] const torch::Tensor &get(const std::string &name) const;
    [[nodiscard]] bool has(const std::string &name) const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] const ModelConfig &config() const;

  private:
    std::shared_ptr<std::vector<std::uint8_t>> buffer_;
    std::unordered_map<std::string, torch::Tensor> tensors_;
    ModelConfig config_;
};

struct BackboneFeatures {
    std::map<int, std::pair<torch::Tensor, torch::Tensor>> backbone_features;
    std::vector<std::pair<torch::Tensor, torch::Tensor>> matching_pyramid;
};

struct RigidMotion {
    torch::Tensor rotation;    // (B, 3, 3)
    torch::Tensor translation; // (B, 3)
};

struct RigidFitResult {
    torch::Tensor rigid_flow; // (B, H, W, 3)
    torch::Tensor inlier;     // (B, H, W)
    RigidMotion motion;
};

// dinov3.cpp
std::vector<torch::Tensor> dinov3_forward(const WeightStore &weights, const torch::Tensor &images,
                                          const std::vector<int> &output_layers);

// pyramids.cpp
BackboneFeatures backbone_forward_pair(const WeightStore &weights, const torch::Tensor &image1,
                                       const torch::Tensor &image2, const ModelConfig &config);
std::vector<torch::Tensor> context_encoder_forward(const WeightStore &weights,
                                                   const std::map<int, torch::Tensor> &frame1_features,
                                                   const ModelConfig &config);

// rigid_prior.cpp
RigidFitResult fit_rigid_motion(const torch::Tensor &coords0, const torch::Tensor &inv_depth1,
                                const torch::Tensor &depth1_valid, const torch::Tensor &flow,
                                const torch::Tensor &intrinsics, const std::optional<RigidMotion> &initial,
                                int iterations, float robust_scale = 1.5F, float inverse_depth_weight = 0.1F,
                                int min_pixels = 64);

// fusion.cpp
torch::Tensor camera_motion_fusion_postprocess(const torch::Tensor &prediction, const torch::Tensor &depth1,
                                               const torch::Tensor &intrinsics, int iterations = 25,
                                               int hypotheses = 1024, int samples = 20000, float threshold = 2.0F,
                                               int seed = 0);

// decoder.cpp
torch::Tensor direct_head_forward(const WeightStore &weights, const torch::Tensor &image1, const torch::Tensor &depth1,
                                  const torch::Tensor &depth2, const torch::Tensor &intrinsics,
                                  const BackboneFeatures &features, const ModelConfig &config,
                                  bool camera_motion_fusion);

// engine.cpp
torch::Tensor model_forward(const WeightStore &weights, const torch::Tensor &image1, const torch::Tensor &image2,
                            const torch::Tensor &depth1, const torch::Tensor &depth2, const torch::Tensor &intrinsics,
                            const ModelConfig &config, bool camera_motion_fusion);

} // namespace foundationflow::internal
