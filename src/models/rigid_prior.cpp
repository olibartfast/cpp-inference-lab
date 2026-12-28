#include "engine_internal.hpp"

#include <array>
#include <tuple>

namespace foundationflow::internal {
namespace {

torch::Tensor skew(const torch::Tensor &vectors) {
    const auto parts = vectors.unbind(-1);
    const torch::Tensor &x = parts[0];
    const torch::Tensor &y = parts[1];
    const torch::Tensor &z = parts[2];
    const torch::Tensor zero = at::zeros_like(x);
    const torch::Tensor row0 = at::stack({zero, -z, y}, -1);
    const torch::Tensor row1 = at::stack({z, zero, -x}, -1);
    const torch::Tensor row2 = at::stack({-y, x, zero}, -1);
    return at::stack({row0, row1, row2}, -2);
}

torch::Tensor rodrigues(const torch::Tensor &omega) {
    const torch::Tensor theta = omega.norm(2, -1, true).unsqueeze(-1);
    const torch::Tensor small = theta < 1e-6;
    const torch::Tensor safe = at::where(small, at::ones_like(theta), theta);
    const torch::Tensor k = skew(omega) / safe;
    const torch::Tensor eye = at::eye(3, omega.options()).expand_as(k);
    const torch::Tensor rotation = eye + at::sin(safe) * k + (1.0 - at::cos(safe)) * at::matmul(k, k);
    return at::where(small, eye + skew(omega), rotation);
}

struct Residual {
    torch::Tensor X;
    torch::Tensor Y;
    torch::Tensor Z;
    torch::Tensor z;
    torch::Tensor e0;
    torch::Tensor e1;
    torch::Tensor e2;
};

torch::Tensor robust_weight(const Residual &residual, float robust_scale) {
    const torch::Tensor norm =
        (residual.e0.square() + residual.e1.square() + residual.e2.square()).sqrt();
    const torch::Tensor scaled = norm / robust_scale;
    return 1.0 / (1.0 + scaled.square()).square();
}

} // namespace

RigidFitResult fit_rigid_motion(const torch::Tensor &coords0, const torch::Tensor &inv_depth1,
                                const torch::Tensor &depth1_valid, const torch::Tensor &flow,
                                const torch::Tensor &intrinsics, const std::optional<RigidMotion> &initial,
                                int iterations, float robust_scale, float inverse_depth_weight, int min_pixels) {
    const int64_t batch = flow.size(0);
    const int64_t height = flow.size(1);
    const int64_t width = flow.size(2);
    const torch::Tensor flow_f = flow.to(torch::kFloat32);
    const torch::Tensor depth1_valid_bool = depth1_valid.to(torch::kBool);
    const auto intrinsic_parts = intrinsics.to(torch::kFloat32).unbind(-1);
    const torch::Tensor fx = intrinsic_parts[0].view({batch, 1, 1});
    const torch::Tensor fy = intrinsic_parts[1].view({batch, 1, 1});
    const torch::Tensor cx = intrinsic_parts[2].view({batch, 1, 1});
    const torch::Tensor cy = intrinsic_parts[3].view({batch, 1, 1});

    const torch::Tensor x = coords0.select(-1, 0);
    const torch::Tensor y = coords0.select(-1, 1);
    const torch::Tensor depth = at::where(depth1_valid_bool, inv_depth1.clamp_min(1e-6).reciprocal(),
                                          at::ones_like(inv_depth1));
    const torch::Tensor px = (x - cx) / fx * depth;
    const torch::Tensor py = (y - cy) / fy * depth;
    const torch::Tensor pz = depth;

    const torch::Tensor target_u = x + flow_f.select(-1, 0);
    const torch::Tensor target_v = y + flow_f.select(-1, 1);
    const torch::Tensor target_q = inv_depth1 + flow_f.select(-1, 2);
    const torch::Tensor fitting = depth1_valid_bool & (target_u >= 0.0) & (target_u <= static_cast<double>(width - 1)) &
                                 (target_v >= 0.0) & (target_v <= static_cast<double>(height - 1)) & (target_q > 0.0);
    const torch::Tensor q_weight = static_cast<double>(inverse_depth_weight) * fx;

    torch::Tensor rotation;
    torch::Tensor translation;
    if (!initial.has_value()) {
        rotation = at::eye(3, flow_f.options()).expand({batch, 3, 3}).clone();
        translation = at::zeros({batch, 3}, flow_f.options());
    } else {
        rotation = initial->rotation.to(torch::kFloat32).clone();
        translation = initial->translation.to(torch::kFloat32).clone();
    }

    auto residual = [&](const torch::Tensor &rot, const torch::Tensor &trans) {
        const torch::Tensor r = rot.view({batch, 3, 3, 1, 1});
        const torch::Tensor t = trans.view({batch, 3, 1, 1});
        auto r_entry = [&](int row, int col) { return r.select(1, row).select(1, col); };
        auto t_entry = [&](int row) { return t.select(1, row); };
        const torch::Tensor X = r_entry(0, 0) * px + r_entry(0, 1) * py + r_entry(0, 2) * pz + t_entry(0);
        const torch::Tensor Y = r_entry(1, 0) * px + r_entry(1, 1) * py + r_entry(1, 2) * pz + t_entry(1);
        const torch::Tensor Z = r_entry(2, 0) * px + r_entry(2, 1) * py + r_entry(2, 2) * pz + t_entry(2);
        const torch::Tensor z = Z.clamp_min(1e-3);
        const torch::Tensor e0 = fx * X / z + cx - target_u;
        const torch::Tensor e1 = fy * Y / z + cy - target_v;
        const torch::Tensor e2 = q_weight * (z.reciprocal() - target_q);
        return Residual{X, Y, Z, z, e0, e1, e2};
    };

    const torch::Tensor enough = fitting.flatten(1).sum(1) >= static_cast<double>(min_pixels);
    const torch::Tensor fitting_float = fitting.to(torch::kFloat32);
    const torch::Tensor zeros = at::zeros_like(depth);
    const torch::Tensor identity = at::eye(6, flow_f.options());

    for (int iteration = 0; iteration < iterations; ++iteration) {
        const Residual res = residual(rotation, translation);
        const torch::Tensor root = (fitting_float * robust_weight(res, robust_scale)).sqrt();
        const torch::Tensor z2 = res.z.square();
        const torch::Tensor wx = root * fx;
        const torch::Tensor wy = root * fy;
        const torch::Tensor a = wx / res.z;
        const torch::Tensor b = wy / res.z;
        const torch::Tensor pu = -wx * res.X / z2;
        const torch::Tensor pv = -wy * res.Y / z2;
        const torch::Tensor pq = -root * q_weight / z2;
        const torch::Tensor rows =
            at::stack({a, zeros, zeros, zeros, b, zeros, pu, pv, pq, pu * res.Y, pv * res.Y - b * res.Z, pq * res.Y,
                       a * res.Z - pu * res.X, -pv * res.X, -pq * res.X, -a * res.Y, b * res.X, zeros},
                      1)
                .view({batch, 6, -1});
        const torch::Tensor weighted_error =
            at::stack({root * res.e0, root * res.e1, root * res.e2}, 1).view({batch, -1, 1});
        torch::Tensor hessian = at::matmul(rows, rows.transpose(1, 2));
        const torch::Tensor gradient = at::matmul(rows, weighted_error).squeeze(-1);
        const torch::Tensor damping =
            1e-4 * hessian.diagonal(0, -2, -1).mean(-1).clamp_min(1e-6);
        hessian = hessian + damping.view({batch, 1, 1}) * identity;
        const auto solved = at::linalg_solve_ex(hessian, gradient.unsqueeze(-1));
        torch::Tensor step = -std::get<0>(solved).squeeze(-1);
        const torch::Tensor step_valid = enough.view({batch, 1}) & at::isfinite(step).all(-1, true);
        step = at::where(step_valid, step, at::zeros_like(step));
        const torch::Tensor update = rodrigues(step.slice(1, 3, 6));
        rotation = at::matmul(update, rotation);
        translation = at::einsum("bij,bj->bi", {update, translation}) + step.slice(1, 0, 3);
    }

    const Residual res = residual(rotation, translation);
    torch::Tensor rigid = at::stack({fx * res.X / res.z + cx - x, fy * res.Y / res.z + cy - y,
                                     res.z.reciprocal() - inv_depth1},
                                    -1);
    const torch::Tensor usable = depth1_valid_bool & enough.view({batch, 1, 1}) & at::isfinite(rigid).all(-1);
    rigid = at::where(usable.unsqueeze(-1), rigid, flow_f);
    const torch::Tensor inlier = at::where(usable, robust_weight(res, robust_scale), at::zeros_like(res.z));
    return RigidFitResult{rigid, inlier, RigidMotion{rotation, translation}};
}

} // namespace foundationflow::internal
