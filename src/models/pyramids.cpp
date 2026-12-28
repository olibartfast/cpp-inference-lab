#include "engine_internal.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace foundationflow::internal {
namespace {

torch::Tensor conv2d_named(const WeightStore &weights, const std::string &prefix, const torch::Tensor &input,
                           std::array<int64_t, 2> stride, std::array<int64_t, 2> padding) {
    return at::conv2d(input, weights.get(prefix + ".weight"), weights.get(prefix + ".bias"), stride, padding);
}

torch::Tensor conv1x1(const WeightStore &weights, const std::string &prefix, const torch::Tensor &input) {
    return conv2d_named(weights, prefix, input, {1, 1}, {0, 0});
}

torch::Tensor conv3x3(const WeightStore &weights, const std::string &prefix, const torch::Tensor &input) {
    return conv2d_named(weights, prefix, input, {1, 1}, {1, 1});
}

std::vector<torch::Tensor> local_encoder(const WeightStore &weights, const torch::Tensor &image) {
    const std::string prefix = "backbone.matching_encoder.local_encoder.";
    const torch::Tensor f2 = at::relu(conv2d_named(weights, prefix + "conv2", image, {2, 2}, {3, 3}));
    const torch::Tensor f4 = at::relu(conv2d_named(weights, prefix + "conv4", f2, {2, 2}, {1, 1}));
    const torch::Tensor f8 = at::relu(conv2d_named(weights, prefix + "conv8", f4, {2, 2}, {1, 1}));
    const torch::Tensor f16 = at::relu(conv2d_named(weights, prefix + "conv16", f8, {2, 2}, {1, 1}));
    return {f16, f8, f4, f2};
}

std::vector<torch::Tensor> matching_one_frame(const WeightStore &weights, const torch::Tensor &image,
                                              const std::map<int, torch::Tensor> &features_by_layer,
                                              const ModelConfig &config) {
    const std::string prefix = "backbone.matching_encoder.";
    const std::vector<torch::Tensor> pyramid = local_encoder(weights, image);
    // matching_feature_layers = (deep, shallow); deeper feeds coarse scales, shallower feeds fine ones.
    const int deep_layer = config.matching_feature_layers[0];
    const int shallow_layer = config.matching_feature_layers[1];
    const std::array<int, 4> scale_feature_layer{deep_layer, deep_layer, shallow_layer, shallow_layer};
    const std::array<int, 4> dino_channels{128, 80, 32, 8};
    std::map<int, torch::Tensor> reduced;
    for (const int layer : config.matching_feature_layers) {
        reduced.emplace(layer,
                        conv1x1(weights, prefix + "reduce." + std::to_string(layer), features_by_layer.at(layer)));
    }

    std::vector<torch::Tensor> outputs;
    outputs.reserve(4);
    for (int i = 0; i < 4; ++i) {
        const std::string index = std::to_string(i);
        torch::Tensor feature =
            at::relu(conv3x3(weights, prefix + "img_proj." + index, pyramid[static_cast<std::size_t>(i)]));
        if (dino_channels[static_cast<std::size_t>(i)] > 0) {
            const int64_t target_h = feature.size(2);
            const int64_t target_w = feature.size(3);
            const torch::Tensor dino =
                at::upsample_bilinear2d(reduced.at(scale_feature_layer[static_cast<std::size_t>(i)]),
                                        std::vector<int64_t>{target_h, target_w}, true);
            const torch::Tensor projected = at::relu(conv3x3(weights, prefix + "dino_proj." + index, dino));
            feature = at::cat({feature, projected}, 1);
        }
        outputs.push_back(conv3x3(weights, prefix + "refine." + index, feature));
    }
    return outputs;
}

} // namespace

std::vector<torch::Tensor> context_encoder_forward(const WeightStore &weights,
                                                   const std::map<int, torch::Tensor> &frame1_features,
                                                   const ModelConfig &config) {
    const std::string prefix = "motion_head.context_encoder.";
    const auto &layers = config.context_feature_layers;
    const torch::Tensor &base = frame1_features.at(layers[0]);
    const int64_t h16 = base.size(2);
    const int64_t w16 = base.size(3);

    std::vector<torch::Tensor> outputs;
    outputs.reserve(4);
    torch::Tensor previous;
    for (int i = 0; i < 4; ++i) {
        const std::string index = std::to_string(i);
        const int64_t target_h = h16 * (int64_t{1} << i);
        const int64_t target_w = w16 * (int64_t{1} << i);
        torch::Tensor x =
            conv1x1(weights, prefix + "reduce." + index, frame1_features.at(layers[static_cast<std::size_t>(i)]));
        if (i > 0) {
            x = at::upsample_bilinear2d(x, std::vector<int64_t>{target_h, target_w}, true);
            x = at::relu(conv3x3(weights, prefix + "resample." + index, x));
            const torch::Tensor previous_up =
                at::upsample_bilinear2d(previous, std::vector<int64_t>{target_h, target_w}, true);
            x = at::relu(conv3x3(weights, prefix + "fuse." + index, x + previous_up));
        }
        previous = x;
        outputs.push_back(conv1x1(weights, prefix + "out." + index, x));
    }
    return outputs;
}

BackboneFeatures backbone_forward_pair(const WeightStore &weights, const torch::Tensor &image1,
                                       const torch::Tensor &image2, const ModelConfig &config) {
    std::vector<int> output_layers;
    for (const int layer : config.context_feature_layers) {
        output_layers.push_back(layer);
    }
    for (const int layer : config.matching_feature_layers) {
        output_layers.push_back(layer);
    }
    std::sort(output_layers.begin(), output_layers.end());
    output_layers.erase(std::unique(output_layers.begin(), output_layers.end()), output_layers.end());
    const torch::Tensor stacked = at::cat({image1, image2}, 0); // (2, 3, H, W)
    const std::vector<torch::Tensor> features = dinov3_forward(weights, stacked, output_layers);

    BackboneFeatures result;
    std::map<int, torch::Tensor> frame1_features;
    std::map<int, torch::Tensor> frame2_features;
    for (std::size_t i = 0; i < output_layers.size(); ++i) {
        const int layer = output_layers[i];
        torch::Tensor f1 = features[i].slice(0, 0, 1);
        torch::Tensor f2 = features[i].slice(0, 1, 2);
        result.backbone_features.emplace(layer, std::make_pair(f1, f2));
        frame1_features.emplace(layer, std::move(f1));
        frame2_features.emplace(layer, std::move(f2));
    }
    const std::vector<torch::Tensor> matching1 = matching_one_frame(weights, image1, frame1_features, config);
    const std::vector<torch::Tensor> matching2 = matching_one_frame(weights, image2, frame2_features, config);
    for (std::size_t i = 0; i < matching1.size(); ++i) {
        result.matching_pyramid.emplace_back(matching1[i], matching2[i]);
    }
    return result;
}

} // namespace foundationflow::internal
