#pragma once

#include <array>

namespace foundationflow {

// Defaults mirror upstream foundationflow/configs/foundationflow.yaml and api.py.
inline constexpr float kDefaultDepthScale = 2.0F;
inline constexpr float kMaxDepthRatio = 10.0F;
inline constexpr int kCoarsestScale = 16;

inline constexpr std::array<int, 4> kDefaultIterations{4, 5, 5, 6};
inline constexpr std::array<int, 4> kContextFeatureLayers{23, 17, 11, 4};
inline constexpr std::array<int, 2> kMatchingFeatureLayers{17, 11};

struct ModelConfig {
    float default_depth_scale{kDefaultDepthScale};
    float max_depth_ratio{kMaxDepthRatio};
    int coarsest_scale{kCoarsestScale};

    int decoder_dim{256};
    int direct_head_dim{256};
    int hidden_dim{256};
    int context_dim{768};

    std::array<int, 4> iterations{kDefaultIterations};
    std::array<int, 4> context_feature_layers{kContextFeatureLayers};
    std::array<int, 2> matching_feature_layers{kMatchingFeatureLayers};

    int correlation_levels{2};
    int correlation_radius{4};
    int rigid_prior_iterations{4};

    bool camera_motion_fusion_enabled{true};
    int camera_motion_fusion_iterations{25};
};

} // namespace foundationflow
