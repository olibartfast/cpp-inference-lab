#include "engine_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace foundationflow::internal {
namespace {

torch::Tensor conv_named(const WeightStore &weights, const std::string &prefix, const torch::Tensor &input,
                         std::array<int64_t, 2> kernel, std::array<int64_t, 2> padding, std::array<int64_t, 2> stride) {
    (void)kernel;
    return at::conv2d(input, weights.get(prefix + ".weight"), weights.get(prefix + ".bias"),
                      at::IntArrayRef(stride), at::IntArrayRef(padding));
}

torch::Tensor signed_log(const torch::Tensor &values) {
    return at::sign(values) * at::log1p(values.abs());
}

torch::Tensor rigid_prior_features(const torch::Tensor &coords0, const torch::Tensor &flow,
                                   const torch::Tensor &rigid, const torch::Tensor &inlier) {
    const int64_t height = coords0.size(1);
    const int64_t width = coords0.size(2);
    const torch::Tensor x = coords0.select(-1, 0) + flow.select(-1, 0);
    const torch::Tensor y = coords0.select(-1, 1) + flow.select(-1, 1);
    const torch::Tensor beyond_x = at::relu(-x) - at::relu(x - static_cast<double>(width - 1));
    const torch::Tensor beyond_y = at::relu(-y) - at::relu(y - static_cast<double>(height - 1));
    const torch::Tensor outside = ((beyond_x != 0.0) | (beyond_y != 0.0)).to(flow.dtype());
    const torch::Tensor far = (at::stack({beyond_x, beyond_y}, -1) / 10.0).clamp(-5.0, 5.0);
    const torch::Tensor rigid_residual = signed_log(rigid.slice(-1, 0, 2) - flow.slice(-1, 0, 2));
    const torch::Tensor depth_residual = (10.0 * (rigid.slice(-1, 2, 3) - flow.slice(-1, 2, 3))).clamp(-50.0, 50.0);
    return at::cat({signed_log(flow.slice(-1, 0, 2)), outside.unsqueeze(-1), far, rigid_residual, depth_residual,
                    inlier.unsqueeze(-1)},
                   -1);
}

std::pair<torch::Tensor, torch::Tensor> safe_inverse_depth(const torch::Tensor &depth) {
    const torch::Tensor valid = at::isfinite(depth) & (depth > 0.0);
    const torch::Tensor inverse = at::where(valid, depth.reciprocal(), at::zeros_like(depth));
    return {inverse, valid};
}

torch::Tensor subsample_depth(const torch::Tensor &depth, int64_t stride) {
    const int64_t offset = (stride - 1) / 2;
    const auto long_options = depth.options().dtype(torch::kLong);
    const torch::Tensor rows = at::arange(offset, depth.size(1), stride, long_options);
    const torch::Tensor cols = at::arange(offset, depth.size(2), stride, long_options);
    return depth.index_select(1, rows).index_select(2, cols);
}

torch::Tensor get_grid(int64_t batch, int64_t height, int64_t width, int64_t scale,
                       const torch::TensorOptions &options) {
    const int64_t h = height / scale;
    const int64_t w = width / scale;
    const auto float_options = options.dtype(torch::kFloat32);
    const torch::Tensor y = at::arange(h, float_options).view({h, 1}).expand({h, w});
    const torch::Tensor x = at::arange(w, float_options).view({1, w}).expand({h, w});
    return at::stack({x, y}, -1).unsqueeze(0).repeat({batch, 1, 1, 1}).contiguous();
}

// depth_sampler from sampling.py: returns sampled (B,H,W) and float in-bounds mask (B,H,W,1).
std::pair<torch::Tensor, torch::Tensor> depth_sampler(const torch::Tensor &depths, const torch::Tensor &coords) {
    const int64_t height = depths.size(1);
    const int64_t width = depths.size(2);
    const torch::Tensor x = coords.select(-1, 0);
    const torch::Tensor y = coords.select(-1, 1);
    const torch::Tensor xgrid = 2.0 * x / static_cast<double>(width - 1) - 1.0;
    const torch::Tensor ygrid = 2.0 * y / static_cast<double>(height - 1) - 1.0;
    const torch::Tensor grid = at::stack({xgrid, ygrid}, -1);
    const torch::Tensor sampled = at::grid_sampler_2d(depths.unsqueeze(1), grid, 0, 0, true).squeeze(1);
    const torch::Tensor mask = (xgrid > -1.0) & (ygrid > -1.0) & (xgrid < 1.0) & (ygrid < 1.0);
    return {sampled, mask.unsqueeze(-1).to(torch::kFloat32)};
}

class CorrBlock {
  public:
    CorrBlock(const torch::Tensor &fmap1, const torch::Tensor &fmap2, int num_levels, int radius)
        : fmap1_(fmap1.contiguous()), radius_(radius) {
        torch::Tensor current = fmap2.contiguous();
        fmap2_levels_.push_back(current);
        for (int level = 1; level < num_levels; ++level) {
            current = at::avg_pool2d(current, {2, 2}, {2, 2});
            fmap2_levels_.push_back(current.contiguous());
        }
        scale_ = 1.0 / std::sqrt(static_cast<double>(fmap1.size(1)));
    }

    torch::Tensor operator()(const torch::Tensor &coords) const {
        const int64_t batch = coords.size(0);
        const int64_t height = coords.size(1);
        const int64_t width = coords.size(2);
        const torch::Tensor coords_c = coords.contiguous();
        std::vector<torch::Tensor> taps;
        taps.reserve(fmap2_levels_.size() * static_cast<std::size_t>((2 * radius_ + 1) * (2 * radius_ + 1)));
        for (std::size_t level = 0; level < fmap2_levels_.size(); ++level) {
            const torch::Tensor &feature2 = fmap2_levels_[level];
            const int64_t height2 = feature2.size(2);
            const int64_t width2 = feature2.size(3);
            const double divisor = std::pow(2.0, static_cast<double>(level));
            const torch::Tensor points = coords_c / divisor;
            const torch::Tensor px = points.select(-1, 0);
            const torch::Tensor py = points.select(-1, 1);
            for (int dx = -radius_; dx <= radius_; ++dx) {
                const torch::Tensor x = px + static_cast<double>(dx);
                for (int dy = -radius_; dy <= radius_; ++dy) {
                    const torch::Tensor y = py + static_cast<double>(dy);
                    const torch::Tensor grid =
                        at::stack({2.0 * x / static_cast<double>(width2 - 1) - 1.0,
                                   2.0 * y / static_cast<double>(height2 - 1) - 1.0},
                                  -1);
                    const torch::Tensor sampled = at::grid_sampler_2d(feature2, grid, 0, 0, true);
                    taps.push_back((fmap1_ * sampled).sum(1) * scale_);
                }
            }
        }
        torch::Tensor output = at::stack(taps, 1);
        (void)batch;
        (void)height;
        (void)width;
        return output;
    }

  private:
    torch::Tensor fmap1_;
    std::vector<torch::Tensor> fmap2_levels_;
    int radius_{};
    double scale_{};
};

torch::Tensor conv_gru(const WeightStore &weights, const std::string &prefix, const torch::Tensor &h,
                       const torch::Tensor &x) {
    const int64_t hidden = h.size(1);
    const torch::Tensor zr_weight = at::cat({weights.get(prefix + "convz1.weight"), weights.get(prefix + "convr1.weight")}, 0);
    const torch::Tensor zr_bias = at::cat({weights.get(prefix + "convz1.bias"), weights.get(prefix + "convr1.bias")}, 0);
    const torch::Tensor zr_weight2 = at::cat({weights.get(prefix + "convz2.weight"), weights.get(prefix + "convr2.weight")}, 0);
    const torch::Tensor zr_bias2 = at::cat({weights.get(prefix + "convz2.bias"), weights.get(prefix + "convr2.bias")}, 0);
    torch::Tensor zr = at::conv2d(h, zr_weight, zr_bias, std::vector<int64_t>{1, 1}, std::vector<int64_t>{1, 1}) +
                       at::conv2d(h, zr_weight2, zr_bias2, std::vector<int64_t>{1, 1}, std::vector<int64_t>{3, 3}, std::vector<int64_t>{3, 3}) +
                       x.slice(1, 0, 2 * hidden);
    zr = at::sigmoid(zr);
    const auto split = zr.split(hidden, 1);
    const torch::Tensor z = split[0];
    const torch::Tensor r = split[1];
    const torch::Tensor rh = r * h;
    const torch::Tensor q = at::tanh(at::conv2d(rh, weights.get(prefix + "convq1.weight"), weights.get(prefix + "convq1.bias"),
                                               std::vector<int64_t>{1, 1}, std::vector<int64_t>{1, 1}) +
                                    at::conv2d(rh, weights.get(prefix + "convq2.weight"), weights.get(prefix + "convq2.bias"),
                                               std::vector<int64_t>{1, 1}, std::vector<int64_t>{3, 3}, std::vector<int64_t>{3, 3}) +
                                    x.slice(1, 2 * hidden, 3 * hidden));
    return at::lerp(h, q, z);
}

torch::Tensor hidden_head(const WeightStore &weights, const std::string &prefix, const torch::Tensor &input,
                          int64_t out_channels) {
    const torch::Tensor h = at::relu(conv_named(weights, prefix + ".0", input, {3, 3}, {1, 1}, {1, 1}));
    return at::conv2d(h, weights.get(prefix + ".2.weight"), weights.get(prefix + ".2.bias"), std::vector<int64_t>{1, 1}, std::vector<int64_t>{0, 0});
}

std::pair<torch::Tensor, torch::Tensor> update_block_forward(const WeightStore &weights, const torch::Tensor &net,
                                                             const torch::Tensor &inp,
                                                             const torch::Tensor &correlation,
                                                             const torch::Tensor &flow,
                                                             const torch::Tensor &depth_residual,
                                                             const torch::Tensor &rigid_prior) {
    const std::string prefix = "motion_head.update_block.";
    torch::Tensor motion = at::cat({flow.slice(-1, 0, 2), 10.0 * flow.slice(-1, 2, 3), 10.0 * depth_residual}, -1);
    motion = motion.clamp(-50.0, 50.0).permute({0, 3, 1, 2});

    const torch::Tensor corr_hidden =
        at::relu(at::conv2d(at::relu(conv_named(weights, prefix + "correlation_encoder.0", correlation, {3, 3}, {1, 1}, {1, 1})),
                            weights.get(prefix + "correlation_encoder.2.weight"),
                            weights.get(prefix + "correlation_encoder.2.bias"), std::vector<int64_t>{1, 1}, std::vector<int64_t>{1, 1}));
    const torch::Tensor motion_hidden =
        at::relu(conv_named(weights, prefix + "motion_enc.0", motion, {7, 7}, {3, 3}, {1, 1}));
    const torch::Tensor extra_hidden =
        at::relu(conv_named(weights, prefix + "motion_extra.0", rigid_prior.permute({0, 3, 1, 2}), {7, 7}, {3, 3}, {1, 1}));

    const torch::Tensor hidden = at::cat({corr_hidden, motion_hidden, extra_hidden}, 1);
    const torch::Tensor projection_weight =
        at::cat({weights.get(prefix + "correlation_encoder.4.weight"), weights.get(prefix + "motion_enc.2.weight"),
                 weights.get(prefix + "motion_extra.2.weight")},
                1);
    const torch::Tensor projection_bias =
        at::stack({weights.get(prefix + "correlation_encoder.4.bias"), weights.get(prefix + "motion_enc.2.bias"),
                   weights.get(prefix + "motion_extra.2.bias")})
            .sum(0);
    const torch::Tensor projection = at::conv2d(hidden, projection_weight, projection_bias, std::vector<int64_t>{1, 1}, std::vector<int64_t>{0, 0});
    const torch::Tensor next_net = conv_gru(weights, prefix + "gru.", net, inp + projection);
    torch::Tensor delta =
        hidden_head(weights, prefix + "delta", next_net, 3).permute({0, 2, 3, 1});
    return {next_net, delta};
}

torch::Tensor mask_head_forward(const WeightStore &weights, const torch::Tensor &net) {
    return hidden_head(weights, "motion_head.update_block.mask", net, 36);
}

torch::Tensor cvx_upsample(const torch::Tensor &data, const torch::Tensor &mask, int64_t mask_scale = 2) {
    const int64_t batch = data.size(0);
    const int64_t ht = data.size(1);
    const int64_t wd = data.size(2);
    const int64_t dim = data.size(3);
    const torch::Tensor data_nchw = data.permute({0, 3, 1, 2});
    torch::Tensor weights_mask = mask.view({batch, 1, 9, mask_scale, mask_scale, ht, wd});
    weights_mask = at::softmax(weights_mask, 2);
    torch::Tensor up_data = at::im2col(data_nchw, {3, 3}, {1, 1}, {1, 1}, {1, 1});
    up_data = up_data.view({batch, dim, 9, 1, 1, ht, wd});
    up_data = (weights_mask * up_data).sum(2);
    up_data = up_data.permute({0, 4, 2, 5, 3, 1});
    return up_data.reshape({batch, mask_scale * ht, mask_scale * wd, dim});
}

torch::Tensor upsample_projective_flow(const torch::Tensor &flow, const torch::Tensor &mask) {
    const torch::Tensor upsampled = cvx_upsample(flow, mask);
    return at::cat({2.0 * upsampled.slice(-1, 0, 2), upsampled.slice(-1, 2, 3)}, -1);
}

} // namespace

torch::Tensor direct_head_forward(const WeightStore &weights, const torch::Tensor &image1,
                                  const torch::Tensor &depth1, const torch::Tensor &depth2,
                                  const torch::Tensor &intrinsics, const BackboneFeatures &features,
                                  const ModelConfig &config, bool camera_motion_fusion) {
    const int64_t batch = image1.size(0);
    const int64_t height = image1.size(2);
    const int64_t width = image1.size(3);
    torch::Tensor flow = at::zeros({batch, height / 16, width / 16, 3}, image1.options());

    std::map<int, torch::Tensor> frame1_features;
    for (const auto &entry : features.backbone_features) {
        frame1_features.emplace(entry.first, entry.second.first);
    }
    std::vector<torch::Tensor> cmap_pyramid = context_encoder_forward(weights, frame1_features);

    std::optional<RigidMotion> rigid_motion;
    for (std::size_t index = 0; index < features.matching_pyramid.size(); ++index) {
        const torch::Tensor &fmap1 = features.matching_pyramid[index].first;
        const torch::Tensor &fmap2 = features.matching_pyramid[index].second;
        const CorrBlock corr_block(fmap1.to(torch::kFloat32), fmap2.to(torch::kFloat32), config.correlation_levels,
                                   config.correlation_radius);

        const torch::Tensor context = cmap_pyramid[index];
        cmap_pyramid[index] = torch::Tensor();
        const auto context_split =
            context.to(torch::kFloat32).split(std::vector<int64_t>{config.hidden_dim, config.context_dim}, 1);
        torch::Tensor net = at::tanh(context_split[0]);
        const torch::Tensor inp = at::relu(context_split[1]);

        const int64_t scale = 16 >> index;
        const torch::Tensor intrinsics_scale = intrinsics / static_cast<double>(scale);
        const torch::Tensor depth1_scale = subsample_depth(depth1, scale);
        const torch::Tensor depth2_scale = subsample_depth(depth2, scale);
        auto inv1_pair = safe_inverse_depth(depth1_scale);
        const torch::Tensor inv_depth1 = inv1_pair.first;
        const torch::Tensor depth1_valid = inv1_pair.second;
        const torch::Tensor inv_depth2 = safe_inverse_depth(depth2_scale).first;
        const torch::Tensor coords0 = get_grid(batch, height, width, scale, image1.options());

        for (int iteration = 0; iteration < config.iterations[index]; ++iteration) {
            const torch::Tensor coords1 = coords0 + flow.slice(-1, 0, 2);
            auto sampled_pair = depth_sampler(inv_depth2, coords1);
            torch::Tensor sampled_inv_depth2 = sampled_pair.first;
            const torch::Tensor depth2_in_bounds = sampled_pair.second;
            const torch::Tensor predicted_inv_depth2 = inv_depth1 + flow.select(-1, 2);
            const torch::Tensor depth2_valid = depth2_in_bounds.squeeze(-1).to(torch::kBool) &
                                               at::isfinite(sampled_inv_depth2) & (sampled_inv_depth2 > 0.0) &
                                               depth1_valid;
            sampled_inv_depth2 = at::where(depth2_valid, sampled_inv_depth2, predicted_inv_depth2);
            const torch::Tensor depth_residual = (sampled_inv_depth2 - predicted_inv_depth2).unsqueeze(-1);
            const torch::Tensor correlation = corr_block(coords1);

            RigidFitResult rigid_fit =
                fit_rigid_motion(coords0, inv_depth1, depth1_valid, flow, intrinsics_scale, rigid_motion,
                                 config.rigid_prior_iterations);
            rigid_motion = rigid_fit.motion;
            const torch::Tensor rigid_prior = rigid_prior_features(coords0, flow, rigid_fit.rigid_flow, rigid_fit.inlier);
            auto updated = update_block_forward(weights, net, inp, correlation, flow, depth_residual, rigid_prior);
            net = updated.first;
            flow = flow + updated.second.to(torch::kFloat32);
        }

        const torch::Tensor mask = mask_head_forward(weights, net);
        flow = upsample_projective_flow(flow, mask);
    }

    torch::Tensor prediction = flow;
    if (camera_motion_fusion) {
        prediction = camera_motion_fusion_postprocess(prediction, depth1, intrinsics,
                                                      config.camera_motion_fusion_iterations);
    }
    return prediction;
}

} // namespace foundationflow::internal
