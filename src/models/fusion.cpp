#include "engine_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

namespace foundationflow::internal {
namespace {

constexpr double kMad = 1.4826;

std::pair<torch::Tensor, torch::Tensor> kabsch(const torch::Tensor &source, const torch::Tensor &target,
                                               const std::optional<torch::Tensor> &weight_opt) {
    torch::Tensor weight;
    if (weight_opt.has_value()) {
        weight = *weight_opt;
    } else {
        std::vector<int64_t> shape(source.sizes().begin(), source.sizes().end() - 1);
        weight = at::ones(shape, source.options());
    }
    const torch::Tensor total = weight.sum(-1, true).clamp_min(1e-12).unsqueeze(-1);
    const torch::Tensor mean_s = (source * weight.unsqueeze(-1)).sum(-2, true) / total;
    const torch::Tensor mean_t = (target * weight.unsqueeze(-1)).sum(-2, true) / total;
    const torch::Tensor covariance =
        at::matmul(((target - mean_t) * weight.unsqueeze(-1)).transpose(-1, -2), source - mean_s);
    const auto svd = at::linalg_svd(covariance, true, std::nullopt);
    const torch::Tensor u = std::get<0>(svd);
    const torch::Tensor vh = std::get<2>(svd);
    const torch::Tensor sign = at::linalg_det(at::matmul(u, vh));
    const torch::Tensor diag = at::stack({at::ones_like(sign), at::ones_like(sign), sign}, -1);
    const torch::Tensor flip = at::diag_embed(diag);
    const torch::Tensor rotation = at::matmul(at::matmul(u, flip), vh);
    const torch::Tensor translation =
        (mean_t - at::matmul(mean_s, rotation.transpose(-1, -2))).select(-2, 0);
    return {rotation, translation};
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
sampled_motion(const torch::Tensor &x, const torch::Tensor &y, const torch::Tensor &rho1,
               const torch::Tensor &prediction, const torch::Tensor &valid, const torch::Tensor &intrinsics,
               int64_t hypotheses, int64_t samples, float threshold, int seed) {
    const int64_t h = rho1.size(0);
    const int64_t w = rho1.size(1);
    const auto parts = intrinsics.unbind();
    const torch::Tensor fx = parts[0];
    const torch::Tensor fy = parts[1];
    const torch::Tensor cx = parts[2];
    const torch::Tensor cy = parts[3];
    const torch::Tensor rho2 = rho1 + prediction.select(-1, 2);
    const torch::Tensor tu = x + prediction.select(-1, 0);
    const torch::Tensor tv = y + prediction.select(-1, 1);
    const torch::Tensor usable = valid & (rho2 > 0.0) & (tu >= 0.0) & (tu <= static_cast<double>(w - 1)) &
                                 (tv >= 0.0) & (tv <= static_cast<double>(h - 1));
    torch::Tensor index = at::nonzero(usable.flatten()).squeeze(1);
    if (index.numel() < 100) {
        return std::nullopt;
    }

    at::manual_seed(static_cast<uint64_t>(seed));
    const int64_t count = std::min<int64_t>(samples, index.numel());
    const torch::Tensor random_index = at::randint(index.numel(), {count}, index.options().dtype(torch::kLong));
    index = index.index_select(0, random_index);

    const torch::Tensor z1 = rho1.flatten().index_select(0, index).reciprocal();
    const torch::Tensor z2 = rho2.flatten().index_select(0, index).reciprocal();
    const torch::Tensor us = tu.flatten().index_select(0, index);
    const torch::Tensor vs = tv.flatten().index_select(0, index);
    const torch::Tensor xs = x.flatten().index_select(0, index);
    const torch::Tensor ys = y.flatten().index_select(0, index);
    const torch::Tensor source = at::stack({(xs - cx) / fx * z1, (ys - cy) / fy * z1, z1}, -1);
    const torch::Tensor target = at::stack({(us - cx) / fx * z2, (vs - cy) / fy * z2, z2}, -1);

    const torch::Tensor picks =
        at::randint(source.size(0), {hypotheses, 3}, source.options().dtype(torch::kLong));
    const torch::Tensor source_picked =
        source.index_select(0, picks.flatten()).reshape({hypotheses, 3, 3});
    const torch::Tensor target_picked =
        target.index_select(0, picks.flatten()).reshape({hypotheses, 3, 3});
    auto kabsch_result = kabsch(source_picked, target_picked, std::nullopt);
    torch::Tensor rotation = kabsch_result.first;
    torch::Tensor translation = kabsch_result.second;

    auto agrees = [&](const torch::Tensor &rot, const torch::Tensor &trans) {
        const torch::Tensor moved =
            at::matmul(source, rot.transpose(-1, -2)) + trans.unsqueeze(-2);
        const torch::Tensor z = moved.select(-1, 2).clamp_min(1e-6);
        const torch::Tensor error2 =
            (fx * moved.select(-1, 0) / z + cx - us).square() +
            (fy * moved.select(-1, 1) / z + cy - vs).square();
        return (error2 < static_cast<double>(threshold) * static_cast<double>(threshold)) &
               (moved.select(-1, 2) > 0.0);
    };
    const int64_t best = agrees(rotation, translation).sum(-1).argmax().item<int64_t>();
    rotation = rotation.select(0, best);
    translation = translation.select(0, best);
    for (int iteration = 0; iteration < 3; ++iteration) {
        const torch::Tensor weight = agrees(rotation, translation).to(source.options().dtype(torch::kFloat32));
        auto refined = kabsch(source, target, weight);
        rotation = refined.first;
        translation = refined.second;
    }
    return std::make_pair(rotation, translation);
}

torch::Tensor fuse_one(const torch::Tensor &prediction, const torch::Tensor &rho1, const torch::Tensor &valid,
                       const torch::Tensor &intrinsics, int iterations, int64_t hypotheses, int64_t samples,
                       float threshold, int seed) {
    const int64_t h = rho1.size(0);
    const int64_t w = rho1.size(1);
    const auto dtype = prediction.dtype();
    const torch::Tensor y = at::arange(h, prediction.options()).view({h, 1}).expand({h, w});
    const torch::Tensor x = at::arange(w, prediction.options()).view({1, w}).expand({h, w});
    const torch::Tensor coords_d = at::stack({x, y}, -1);
    const torch::Tensor coords = coords_d.to(torch::kFloat32).unsqueeze(0);
    const torch::Tensor rho1_f = rho1.to(torch::kFloat32).unsqueeze(0);
    const torch::Tensor valid_b = valid.unsqueeze(0);
    const torch::Tensor pred_f = prediction.to(torch::kFloat32).unsqueeze(0);
    const torch::Tensor intr_f = intrinsics.to(torch::kFloat32).unsqueeze(0);

    const auto sampled =
        sampled_motion(x.to(torch::kFloat32), y.to(torch::kFloat32), rho1.to(torch::kFloat32),
                       prediction.to(torch::kFloat32), valid, intrinsics.to(torch::kFloat32), hypotheses, samples,
                       threshold, seed);
    RigidFitResult fitted = fit_rigid_motion(coords, rho1_f, valid_b, pred_f, intr_f, std::nullopt, iterations,
                                             1.5F, 1e-4F, 64);
    torch::Tensor rigid = fitted.rigid_flow;
    torch::Tensor inlier = fitted.inlier;
    if (sampled.has_value()) {
        RigidMotion initial{sampled->first.unsqueeze(0).to(torch::kFloat32),
                            sampled->second.unsqueeze(0).to(torch::kFloat32)};
        RigidFitResult other =
            fit_rigid_motion(coords, rho1_f, valid_b, pred_f, intr_f, initial, iterations, 1.5F, 1e-4F, 64);
        if (other.inlier.sum().item<double>() > inlier.sum().item<double>()) {
            rigid = other.rigid_flow;
            inlier = other.inlier;
        }
    }
    rigid = rigid.select(0, 0).to(dtype);
    inlier = inlier.select(0, 0).to(dtype);

    const torch::Tensor tu = x + prediction.select(-1, 0);
    const torch::Tensor tv = y + prediction.select(-1, 1);
    const torch::Tensor inside = (tu >= 0.0) & (tu <= static_cast<double>(w - 1)) & (tv >= 0.0) &
                                 (tv <= static_cast<double>(h - 1));
    const torch::Tensor background = valid & inside & (inlier > 0.5);
    const torch::Tensor deviation = rigid.slice(-1, 0, 2) - prediction.slice(-1, 0, 2);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const torch::Tensor nan_deviation =
        at::where(background.unsqueeze(-1), deviation.abs(), at::full_like(deviation, nan));
    const torch::Tensor sigma_flow = kMad * at::nanmedian(nan_deviation);
    const torch::Tensor depth_deviation = prediction.select(-1, 2) - rigid.select(-1, 2);
    const torch::Tensor nan_depth_deviation =
        at::where(background, depth_deviation.abs(), at::full_like(depth_deviation, nan));
    const torch::Tensor variance = (kMad * at::nanmedian(nan_depth_deviation)).square();
    const torch::Tensor fx = intrinsics.select(0, 0);
    const torch::Tensor bias2 =
        0.5 * (deviation.square().sum(-1) - 2.0 * sigma_flow.square()).clamp_min(0.0) * rho1.square() /
        fx.square();
    torch::Tensor gain = at::where(inside, variance / (variance + bias2).clamp_min(1e-30), inlier);
    if (background.sum().item<int64_t>() < 100) {
        gain = at::zeros_like(gain);
    }
    return prediction.select(-1, 2) + gain * (rigid.select(-1, 2) - prediction.select(-1, 2));
}

} // namespace

torch::Tensor camera_motion_fusion_postprocess(const torch::Tensor &prediction, const torch::Tensor &depth1,
                                               const torch::Tensor &intrinsics, int iterations, int hypotheses,
                                               int samples, float threshold, int seed) {
    const int64_t batch = prediction.size(0);
    const int64_t height = prediction.size(1);
    const int64_t width = prediction.size(2);
    const torch::Tensor depth1_d = depth1.slice(1, 0, height).slice(2, 0, width).to(torch::kFloat64);
    const torch::Tensor valid = at::isfinite(depth1_d) & (depth1_d > 0.0);
    const torch::Tensor rho1 = at::where(valid, depth1_d.reciprocal(), at::zeros_like(depth1_d));
    torch::Tensor processed = prediction.clone();
    for (int64_t b = 0; b < batch; ++b) {
        const torch::Tensor drho =
            fuse_one(prediction.select(0, b).to(torch::kFloat64), rho1.select(0, b), valid.select(0, b),
                     intrinsics.select(0, b), iterations, hypotheses, samples, threshold, seed);
        const torch::Tensor condition = valid.select(0, b) & at::isfinite(drho);
        const torch::Tensor updated = at::where(condition, drho.to(prediction.dtype()),
                                                processed.select(0, b).select(-1, 2));
        processed.select(0, b).select(-1, 2).copy_(updated);
    }
    return processed;
}

} // namespace foundationflow::internal
