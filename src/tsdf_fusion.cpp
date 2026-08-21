// =============================================================================
// 稠密 TSDF 融合实现（KinectFusion 风格）
//
// 流程概要：
//   Reset        → 按 AABB / voxel_length 分配 tsdf_ / weight_
//   Integrate    → 视锥 AABB 裁剪后，体素→图像投影，加权写截断 SDF
//   Extract*     → 预览点 / 定向点 / Surface Nets 三角网
//
// 距离含义：投影式 sdf = D(u,v) - cam_z，非欧氏最近表面距离。
// 详见 docs/tsdf-concepts-notes.md、docs/architecture-meshing.md。
// =============================================================================

#include "tsdf_recon/tsdf_fusion.hpp"

#include "tsdf_recon/marching_cubes.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tsdf_recon {

TsdfFusion::TsdfFusion(const FusionConfig& cfg, const Intrinsics& intrinsics)
    : cfg_(cfg), intrinsics_(intrinsics) {
  Reset();
}

void TsdfFusion::Reset() {
  // 体积角点（世界系，米）；体素中心 = origin + (i+0.5)*voxel_length。
  origin_ = Eigen::Vector3f(static_cast<float>(cfg_.volume_min_x),
                            static_cast<float>(cfg_.volume_min_y),
                            static_cast<float>(cfg_.volume_min_z));
  const float vx = static_cast<float>(cfg_.voxel_length);
  // 各维至少 8，避免过小 AABB 导致构网退化。
  dim_x_ = std::max(8, static_cast<int>(std::ceil((cfg_.volume_max_x - cfg_.volume_min_x) / vx)));
  dim_y_ = std::max(8, static_cast<int>(std::ceil((cfg_.volume_max_y - cfg_.volume_min_y) / vx)));
  dim_z_ = std::max(8, static_cast<int>(std::ceil((cfg_.volume_max_z - cfg_.volume_min_z) / vx)));
  const size_t n = static_cast<size_t>(dim_x_) * dim_y_ * dim_z_;
  // 未观测：weight=0；tsdf 初值 +1（自由空间假设），抽面时靠 weight 过滤。
  tsdf_.assign(n, 1.0f);
  weight_.assign(n, 0.0f);
  if (cfg_.integrate_color) {
    color_r_.assign(n, 0.0f);
    color_g_.assign(n, 0.0f);
    color_b_.assign(n, 0.0f);
  } else {
    color_r_.clear();
    color_g_.clear();
    color_b_.clear();
  }
  integrated_frames_ = 0;
}

bool TsdfFusion::WorldToVoxel(const Eigen::Vector3f& p, int& ix, int& iy, int& iz) const {
  const float inv = 1.0f / static_cast<float>(cfg_.voxel_length);
  ix = static_cast<int>(std::floor((p.x() - origin_.x()) * inv));
  iy = static_cast<int>(std::floor((p.y() - origin_.y()) * inv));
  iz = static_cast<int>(std::floor((p.z() - origin_.z()) * inv));
  return ix >= 0 && iy >= 0 && iz >= 0 && ix < dim_x_ && iy < dim_y_ && iz < dim_z_;
}

Eigen::Vector3f TsdfFusion::VoxelToWorld(int ix, int iy, int iz) const {
  // 取体素中心（非角点），与 MarchingCubes / Surface Nets 一致。
  const float v = static_cast<float>(cfg_.voxel_length);
  return origin_ + Eigen::Vector3f((ix + 0.5f) * v, (iy + 0.5f) * v, (iz + 0.5f) * v);
}

void TsdfFusion::Integrate(const FramePacket& frame,
                           const Eigen::Matrix4d& camera_to_world) {
  // camera_to_world：相机系 → 世界系；融合时需要世界 → 相机（投影）。
  const Eigen::Matrix4d w2c = camera_to_world.inverse();
  const Eigen::Matrix3f R = w2c.block<3, 3>(0, 0).cast<float>();
  const Eigen::Vector3f t = w2c.block<3, 1>(0, 3).cast<float>();
  // 视锥角点反投影到世界时用 c2w。
  const Eigen::Matrix3f Rc2w = camera_to_world.block<3, 3>(0, 0).cast<float>();
  const Eigen::Vector3f tc2w = camera_to_world.block<3, 1>(0, 3).cast<float>();
  const float trunc = static_cast<float>(cfg_.sdf_trunc);       // μ：截断带宽（米）
  const float depth_trunc = static_cast<float>(cfg_.depth_trunc);
  const float depth_scale = static_cast<float>(cfg_.depth_scale);  // 原始深度 / scale → 米
  const float fx = static_cast<float>(intrinsics_.fx);
  const float fy = static_cast<float>(intrinsics_.fy);
  const float cx = static_cast<float>(intrinsics_.cx);
  const float cy = static_cast<float>(intrinsics_.cy);
  const int dw = frame.depth.width;
  const int dh = frame.depth.height;
  const float vx = static_cast<float>(cfg_.voxel_length);
  const float inv_vx = 1.0f / vx;

  // -------------------------------------------------------------------------
  // 视锥 ∩ 体积 → 体素 AABB
  // 取近/远平面四角共 8 点变到世界，再按 μ 外扩，映射为体素下标范围。
  // 避免每帧扫 dim_x*dim_y*dim_z 全体积（桌面场景加速显著）。
  // -------------------------------------------------------------------------
  int x0 = 0, y0 = 0, z0 = 0;
  int x1 = dim_x_ - 1, y1 = dim_y_ - 1, z1 = dim_z_ - 1;
  {
    const float us[2] = {0.f, static_cast<float>(dw - 1)};
    const float vs[2] = {0.f, static_cast<float>(dh - 1)};
    const float zs[2] = {0.08f, depth_trunc};  // 近裁约 8cm，远裁用 depth_trunc
    float bmin[3] = {1e9f, 1e9f, 1e9f};
    float bmax[3] = {-1e9f, -1e9f, -1e9f};
    for (float z : zs) {
      for (float u : us) {
        for (float v : vs) {
          // 像素 (u,v) 在深度 z 处的相机系点 → 世界系。
          Eigen::Vector3f pc((u - cx) / fx * z, (v - cy) / fy * z, z);
          Eigen::Vector3f pw = Rc2w * pc + tc2w;
          for (int k = 0; k < 3; ++k) {
            bmin[k] = std::min(bmin[k], pw[k]);
            bmax[k] = std::max(bmax[k], pw[k]);
          }
        }
      }
    }
    // 截断带外扩：表面后方仍有 μ 厚度需更新。
    for (int k = 0; k < 3; ++k) {
      bmin[k] -= trunc;
      bmax[k] += trunc;
    }
    auto to_i = [&](float w, float o, int dim) {
      return std::max(0, std::min(dim - 1, static_cast<int>(std::floor((w - o) * inv_vx))));
    };
    x0 = to_i(bmin[0], origin_.x(), dim_x_);
    y0 = to_i(bmin[1], origin_.y(), dim_y_);
    z0 = to_i(bmin[2], origin_.z(), dim_z_);
    x1 = to_i(bmax[0], origin_.x(), dim_x_);
    y1 = to_i(bmax[1], origin_.y(), dim_y_);
    z1 = to_i(bmax[2], origin_.z(), dim_z_);
  }

  const uint16_t* depth_ptr = frame.depth.data.data();
  const bool use_color =
      cfg_.integrate_color && !color_r_.empty() && frame.color.width > 0 &&
      frame.color.height > 0 && frame.color.channels >= 3 &&
      frame.color.data.size() >= static_cast<size_t>(frame.color.width) *
                                     frame.color.height * frame.color.channels;
  const int cw = frame.color.width;
  const int ch = frame.color.height;
  const int cc = frame.color.channels;
  const uint8_t* color_ptr = use_color ? frame.color.data.data() : nullptr;

  // 外层按 z 并行；dynamic 调度缓解视锥内负载不均。
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2)
#endif
  for (int iz = z0; iz <= z1; ++iz) {
    const float pz = origin_.z() + (iz + 0.5f) * vx;
    for (int iy = y0; iy <= y1; ++iy) {
      const float py = origin_.y() + (iy + 0.5f) * vx;
      for (int ix = x0; ix <= x1; ++ix) {
        const float px = origin_.x() + (ix + 0.5f) * vx;
        const Eigen::Vector3f pw(px, py, pz);
        // 世界体素中心 → 相机系。
        const Eigen::Vector3f pc = R * pw + t;
        if (pc.z() <= 1e-4f) continue;  // 相机后方

        // 针孔投影到像素（四舍五入到最近整数）。
        const float invz = 1.0f / pc.z();
        const int ui = static_cast<int>(fx * pc.x() * invz + cx + 0.5f);
        const int vi = static_cast<int>(fy * pc.y() * invz + cy + 0.5f);
        if (ui < 0 || vi < 0 || ui >= dw || vi >= dh) continue;

        const uint16_t d_raw = depth_ptr[static_cast<size_t>(vi) * dw + ui];
        if (d_raw == 0) continue;  // 无效深度
        const float depth = static_cast<float>(d_raw) / depth_scale;
        if (depth <= 0.0f || depth > depth_trunc) continue;

        // 投影 SDF：测量深度 − 体素沿光轴深度。
        //   >0 体素在表面前（自由空间）
        //   <0 体素在表面后（内部侧）
        const float sdf = depth - pc.z();
        // 过深内部不更新（避免整块涂成 -1）；前方与截断带内照常写。
        if (sdf < -trunc) continue;
        // 归一化截断到 [-1,1]。
        const float tsdf = std::max(-1.0f, std::min(1.0f, sdf / trunc));

        // 加权平均；每帧权重 +1，累计上限 64（旧观测逐渐「锁死」）。
        const int idx = Index(ix, iy, iz);
        const float w_old = weight_[idx];
        const float w_new = w_old + 1.0f;
        tsdf_[idx] = (tsdf_[idx] * w_old + tsdf) / w_new;
        weight_[idx] = std::min(w_new, 64.0f);

        if (use_color) {
          const int cu = std::min(cw - 1, (ui * cw) / std::max(1, dw));
          const int cv = std::min(ch - 1, (vi * ch) / std::max(1, dh));
          const size_t cidx =
              (static_cast<size_t>(cv) * cw + static_cast<size_t>(cu)) * cc;
          const float cr = color_ptr[cidx] / 255.f;
          const float cg = color_ptr[cidx + 1] / 255.f;
          const float cb = color_ptr[cidx + 2] / 255.f;
          color_r_[idx] = (color_r_[idx] * w_old + cr) / w_new;
          color_g_[idx] = (color_g_[idx] * w_old + cg) / w_new;
          color_b_[idx] = (color_b_[idx] * w_old + cb) / w_new;
        }
      }
    }
  }
  ++integrated_frames_;
}

Eigen::Vector3f TsdfFusion::GradientAt(int ix, int iy, int iz) const {
  // 中心差分 ∇tsdf；指向 +TSDF（自由空间）增大方向。
  // 外法向常用 -∇tsdf（指向物体外侧 / 朝向相机一侧）。
  const int xm = std::max(0, ix - 1);
  const int xp = std::min(dim_x_ - 1, ix + 1);
  const int ym = std::max(0, iy - 1);
  const int yp = std::min(dim_y_ - 1, iy + 1);
  const int zm = std::max(0, iz - 1);
  const int zp = std::min(dim_z_ - 1, iz + 1);
  const float inv = 1.0f / static_cast<float>(cfg_.voxel_length);
  Eigen::Vector3f g(
      (tsdf_[Index(xp, iy, iz)] - tsdf_[Index(xm, iy, iz)]) * 0.5f * inv,
      (tsdf_[Index(ix, yp, iz)] - tsdf_[Index(ix, ym, iz)]) * 0.5f * inv,
      (tsdf_[Index(ix, iy, zp)] - tsdf_[Index(ix, iy, zm)]) * 0.5f * inv);
  if (g.squaredNorm() < 1e-12f) return Eigen::Vector3f(0, 0, 1);
  return g.normalized();
}

float TsdfFusion::SampleTsdf(const Eigen::Vector3f& world, float* weight_out) const {
  int ix = 0, iy = 0, iz = 0;
  if (!WorldToVoxel(world, ix, iy, iz)) {
    if (weight_out) *weight_out = 0.f;
    return 1.f;
  }
  const int id = Index(ix, iy, iz);
  if (weight_out) *weight_out = weight_[static_cast<size_t>(id)];
  return tsdf_[static_cast<size_t>(id)];
}

bool TsdfFusion::SampleColor(const Eigen::Vector3f& world,
                             Eigen::Vector3f& rgb) const {
  if (color_r_.empty()) return false;
  int ix = 0, iy = 0, iz = 0;
  if (!WorldToVoxel(world, ix, iy, iz)) return false;
  const size_t id = static_cast<size_t>(Index(ix, iy, iz));
  if (weight_[id] < 0.5f) return false;
  rgb = Eigen::Vector3f(color_r_[id], color_g_[id], color_b_[id]);
  return true;
}

void TsdfFusion::ColorizeMeshVertices(TriangleMesh& mesh) const {
  if (color_r_.empty() || mesh.vertices.empty()) return;
  mesh.colors.resize(mesh.vertices.size());
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    Eigen::Vector3f rgb(0.75f, 0.78f, 0.85f);
    SampleColor(mesh.vertices[i], rgb);
    mesh.colors[i] = rgb;
  }
}

void TsdfFusion::RaycastVertexMap(const Eigen::Matrix4d& camera_to_world,
                                  int pixel_stride,
                                  std::vector<Eigen::Vector3f>& cam_pts,
                                  std::vector<uint8_t>& valid,
                                  int& map_w,
                                  int& map_h) const {
  const Eigen::Matrix3f R = camera_to_world.block<3, 3>(0, 0).cast<float>();
  const Eigen::Vector3f t = camera_to_world.block<3, 1>(0, 3).cast<float>();
  const Eigen::Matrix4d w2c = camera_to_world.inverse();
  const Eigen::Matrix3f Rw = w2c.block<3, 3>(0, 0).cast<float>();
  const Eigen::Vector3f tw = w2c.block<3, 1>(0, 3).cast<float>();
  const float fx = static_cast<float>(intrinsics_.fx);
  const float fy = static_cast<float>(intrinsics_.fy);
  const float cx = static_cast<float>(intrinsics_.cx);
  const float cy = static_cast<float>(intrinsics_.cy);
  const int w = intrinsics_.width;
  const int h = intrinsics_.height;
  const int step = std::max(2, pixel_stride);
  map_w = (w + step - 1) / step;
  map_h = (h + step - 1) / step;
  cam_pts.assign(static_cast<size_t>(map_w * map_h), Eigen::Vector3f::Zero());
  valid.assign(static_cast<size_t>(map_w * map_h), 0);

  const float vx = static_cast<float>(cfg_.voxel_length);
  const float z_near = 0.08f;
  const float z_far = static_cast<float>(cfg_.depth_trunc);
  // 粗步进加速；命中后再在区间内细分
  const float march = std::max(vx * 1.2f, 0.01f);

  for (int mv = 0; mv < map_h; ++mv) {
    const int v = std::min(mv * step, h - 1);
    for (int mu = 0; mu < map_w; ++mu) {
      const int u = std::min(mu * step, w - 1);
      Eigen::Vector3f dir_c((static_cast<float>(u) - cx) / fx,
                            (static_cast<float>(v) - cy) / fy, 1.f);
      dir_c.normalize();
      const Eigen::Vector3f dir_w = R * dir_c;
      float prev_tsdf = 1.f;
      bool have_prev = false;
      float prev_r = z_near;
      for (float r = z_near; r <= z_far; r += march) {
        const Eigen::Vector3f pw = t + dir_w * r;
        float wt = 0.f;
        const float s = SampleTsdf(pw, &wt);
        if (wt < 0.5f) {
          have_prev = false;
          continue;
        }
        if (have_prev && prev_tsdf > 0.f && s <= 0.f) {
          // 在 [prev_r, r] 内细分求零交叉
          float lo = prev_r, hi = r;
          float slo = prev_tsdf, shi = s;
          for (int k = 0; k < 4; ++k) {
            const float mid = 0.5f * (lo + hi);
            float wtm = 0.f;
            const float sm = SampleTsdf(t + dir_w * mid, &wtm);
            if (wtm < 0.5f) break;
            if (slo > 0.f && sm <= 0.f) {
              hi = mid;
              shi = sm;
            } else {
              lo = mid;
              slo = sm;
            }
          }
          const float denom = slo - shi;
          const float alpha =
              (std::abs(denom) > 1e-6f) ? (slo / denom) : 0.5f;
          const float r_hit = lo + std::max(0.f, std::min(1.f, alpha)) * (hi - lo);
          const Eigen::Vector3f p_w = t + dir_w * r_hit;
          const Eigen::Vector3f p_c = Rw * p_w + tw;
          if (p_c.z() > 0.05f) {
            const size_t idx = static_cast<size_t>(mv * map_w + mu);
            cam_pts[idx] = p_c;
            valid[idx] = 1;
          }
          break;
        }
        prev_tsdf = s;
        prev_r = r;
        have_prev = true;
      }
    }
  }
}

namespace {

Eigen::Matrix4d RigidFromCorrespondences(const std::vector<Eigen::Vector3f>& a,
                                         const std::vector<Eigen::Vector3f>& b) {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  if (a.size() < 30 || a.size() != b.size()) return T;
  Eigen::Vector3f ca = Eigen::Vector3f::Zero(), cb = Eigen::Vector3f::Zero();
  for (size_t i = 0; i < a.size(); ++i) {
    ca += a[i];
    cb += b[i];
  }
  ca /= static_cast<float>(a.size());
  cb /= static_cast<float>(b.size());
  Eigen::Matrix3f H = Eigen::Matrix3f::Zero();
  for (size_t i = 0; i < a.size(); ++i) {
    H += (a[i] - ca) * (b[i] - cb).transpose();
  }
  Eigen::JacobiSVD<Eigen::Matrix3f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3f R = svd.matrixV() * svd.matrixU().transpose();
  if (R.determinant() < 0.f) {
    Eigen::Matrix3f V = svd.matrixV();
    V.col(2) *= -1.f;
    R = V * svd.matrixU().transpose();
  }
  const Eigen::Vector3f t = cb - R * ca;
  T.block<3, 3>(0, 0) = R.cast<double>();
  T.block<3, 1>(0, 3) = t.cast<double>();
  return T;
}

}  // namespace

Eigen::Matrix4d TsdfFusion::TrackFrameToModel(const FramePacket& frame,
                                              const Eigen::Matrix4d& prev_c2w,
                                              double max_corr_dist) const {
  if (integrated_frames_ <= 0) return prev_c2w;

  // 模型顶点图（上一帧相机系）——投影关联，避免全局最近邻对错平面
  std::vector<Eigen::Vector3f> model_cam;
  std::vector<uint8_t> model_valid;
  int map_w = 0, map_h = 0;
  RaycastVertexMap(prev_c2w, /*pixel_stride=*/4, model_cam, model_valid, map_w, map_h);
  size_t n_valid = 0;
  for (uint8_t v : model_valid) n_valid += v ? 1 : 0;
  if (n_valid < 80) return prev_c2w;

  const float scale = static_cast<float>(cfg_.depth_scale);
  const float z_max = static_cast<float>(cfg_.depth_trunc);
  const float fx = static_cast<float>(intrinsics_.fx);
  const float fy = static_cast<float>(intrinsics_.fy);
  const float cx = static_cast<float>(intrinsics_.cx);
  const float cy = static_cast<float>(intrinsics_.cy);
  const int step = 4;
  const float max_dz = static_cast<float>(std::max(0.03, max_corr_dist));
  const int img_w = frame.depth.width;
  const int img_h = frame.depth.height;
  const int pix_stride = std::max(2, (intrinsics_.width + map_w - 1) / map_w);

  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();  // prev ← curr：T * p_curr ≈ p_model
  int last_corr = 0;
  for (int it = 0; it < 10; ++it) {
    const Eigen::Matrix3f R = T.block<3, 3>(0, 0).cast<float>();
    const Eigen::Vector3f tt = T.block<3, 1>(0, 3).cast<float>();
    std::vector<Eigen::Vector3f> src, dst;
    src.reserve(3000);
    dst.reserve(3000);

    for (int v = 0; v < frame.depth.height; v += step) {
      for (int u = 0; u < frame.depth.width; u += step) {
        const uint16_t d = frame.depth.At(u, v);
        if (!d) continue;
        const float z = static_cast<float>(d) / scale;
        if (z < 0.08f || z > z_max) continue;
        const Eigen::Vector3f p((u - cx) / fx * z, (v - cy) / fy * z, z);
        const Eigen::Vector3f q = R * p + tt;  // 当前估计下的上一帧相机系
        if (q.z() < 0.08f) continue;
        const float uu = fx * q.x() / q.z() + cx;
        const float vv = fy * q.y() / q.z() + cy;
        const int ui = static_cast<int>(std::round(uu));
        const int vi = static_cast<int>(std::round(vv));
        if (ui < 0 || vi < 0 || ui >= img_w || vi >= img_h) continue;
        const int mu = ui / pix_stride;
        const int mv = vi / pix_stride;
        if (mu < 0 || mv < 0 || mu >= map_w || mv >= map_h) continue;
        const size_t midx = static_cast<size_t>(mv * map_w + mu);
        if (!model_valid[midx]) continue;
        const Eigen::Vector3f& m = model_cam[midx];
        if (std::abs(m.z() - q.z()) > max_dz) continue;
        if ((m - q).squaredNorm() > max_dz * max_dz) continue;
        src.push_back(p);
        dst.push_back(m);
      }
    }
    last_corr = static_cast<int>(src.size());
    if (src.size() < 40) break;
    // 每轮用全部对应点直接重估 T（避免增量 dT 累积误差）
    T = RigidFromCorrespondences(src, dst);
  }

  if (last_corr < 40) return prev_c2w;
  return prev_c2w * T;
}

std::vector<Eigen::Matrix4d> TsdfFusion::RefinePosesAgainstModel(
    const std::vector<FramePacket>& frames,
    const std::vector<Eigen::Matrix4d>& initial_poses,
    double max_corr_dist,
    PoseRefineStats* stats,
    const PoseRefineProgressFn& on_progress) const {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();

  const size_t n = std::min(frames.size(), initial_poses.size());
  std::vector<Eigen::Matrix4d> out = initial_poses;
  if (out.size() > n) out.resize(n);

  PoseRefineStats local;
  local.frames = static_cast<int>(n);
  double sum_t = 0.0;
  double sum_r = 0.0;

  auto rot_deg = [](const Eigen::Matrix3d& Ra, const Eigen::Matrix3d& Rb) {
    const Eigen::Matrix3d R = Ra.transpose() * Rb;
    const double c = std::max(-1.0, std::min(1.0, 0.5 * (R.trace() - 1.0)));
    return std::acos(c) * 180.0 / 3.14159265358979323846;
  };

  for (size_t i = 0; i < n; ++i) {
    const Eigen::Matrix4d& p0 = initial_poses[i];
    const Eigen::Matrix4d p1 =
        TrackFrameToModel(frames[i], p0, max_corr_dist);
    out[i] = p1;
    const double dt = (p1.block<3, 1>(0, 3) - p0.block<3, 1>(0, 3)).norm();
    const double dr = rot_deg(p0.block<3, 3>(0, 0), p1.block<3, 3>(0, 0));
    sum_t += dt;
    sum_r += dr;
    if (dt > 1e-5 || dr > 1e-3) ++local.updated;
    if (dt > local.max_trans_delta) local.max_trans_delta = dt;
    if (dr > local.max_rot_delta_deg) local.max_rot_delta_deg = dr;
    if (on_progress) on_progress(i, n);
  }

  if (n > 0) {
    local.mean_trans_delta = sum_t / static_cast<double>(n);
    local.mean_rot_delta_deg = sum_r / static_cast<double>(n);
  }
  local.refine_ms =
      std::chrono::duration<double, std::milli>(clock::now() - t0).count();
  if (stats) *stats = local;
  return out;
}

PointCloud TsdfFusion::ExtractOrientedPointCloud(float iso, float band) const {
  // 供 Face3D Poisson：等值边零点 + 紧邻表面体素中心，附外法向 -∇tsdf。
  PointCloud cloud;
  // band 过大易带进厚壳噪声；硬限制到 0.12（归一化 TSDF 空间）。
  const float tight = std::min(band, 0.12f);

  auto push = [&](const Eigen::Vector3f& p, Eigen::Vector3f n) {
    if (n.squaredNorm() < 1e-12f) n = Eigen::Vector3f(0, 0, 1);
    else n.normalize();
    cloud.points.push_back(p);
    cloud.normals.push_back(n);
  };

  // 边上两端均 weight≥0.5 且跨越 iso 时，线性插值零点。
  auto try_edge = [&](int x0, int y0, int z0, int x1, int y1, int z1) {
    const int i0 = Index(x0, y0, z0);
    const int i1 = Index(x1, y1, z1);
    if (weight_[i0] < 0.5f || weight_[i1] < 0.5f) return;
    const float d0 = tsdf_[i0];
    const float d1 = tsdf_[i1];
    if (!((d0 > iso && d1 <= iso) || (d0 < iso && d1 >= iso))) return;
    const float t = (iso - d0) / (d1 - d0 + 1e-8f);
    const Eigen::Vector3f p =
        VoxelToWorld(x0, y0, z0) +
        t * (VoxelToWorld(x1, y1, z1) - VoxelToWorld(x0, y0, z0));
    const Eigen::Vector3f n0 = GradientAt(x0, y0, z0);
    const Eigen::Vector3f n1 = GradientAt(x1, y1, z1);
    // 插值梯度后取反 → 外法向。
    push(p, -((1.0f - t) * n0 + t * n1));
  };

  for (int iz = 1; iz < dim_z_ - 1; ++iz) {
    for (int iy = 1; iy < dim_y_ - 1; ++iy) {
      for (int ix = 1; ix < dim_x_ - 1; ++ix) {
        // 每个体素只测 +X/+Y/+Z 三条边，避免重复。
        try_edge(ix, iy, iz, ix + 1, iy, iz);
        try_edge(ix, iy, iz, ix, iy + 1, iz);
        try_edge(ix, iy, iz, ix, iy, iz + 1);

        // 紧邻等值面的体素中心也采样，加密度（Poisson 需要）。
        const int id = Index(ix, iy, iz);
        if (weight_[id] < 0.5f) continue;
        if (std::abs(tsdf_[id] - iso) > tight) continue;
        push(VoxelToWorld(ix, iy, iz), -GradientAt(ix, iy, iz));
      }
    }
  }
  return cloud;
}

PointCloud TsdfFusion::ExtractPointCloud(float iso, int stride) const {
  // UI 预览：只采等值边上的零交叉点（贴表面）。
  // 若改采「|tsdf|<ε 的体素中心」，会落在截断带厚度内，相对当前帧深度呈整层偏移。
  PointCloud cloud;
  const int step = std::max(1, stride);
  cloud.points.reserve(static_cast<size_t>(dim_x_ * dim_y_) / static_cast<size_t>(step));
  const bool with_color = !color_r_.empty();
  if (with_color) {
    cloud.colors.reserve(static_cast<size_t>(dim_x_ * dim_y_) /
                         static_cast<size_t>(step));
  }

  auto try_edge = [&](int x0, int y0, int z0, int x1, int y1, int z1) {
    const int i0 = Index(x0, y0, z0);
    const int i1 = Index(x1, y1, z1);
    if (weight_[i0] < 0.5f || weight_[i1] < 0.5f) return;
    const float d0 = tsdf_[i0];
    const float d1 = tsdf_[i1];
    if (!((d0 > iso && d1 <= iso) || (d0 < iso && d1 >= iso))) return;
    const float t = (iso - d0) / (d1 - d0 + 1e-8f);
    cloud.points.push_back(VoxelToWorld(x0, y0, z0) +
                           t * (VoxelToWorld(x1, y1, z1) - VoxelToWorld(x0, y0, z0)));
    if (with_color) {
      cloud.colors.emplace_back(
          color_r_[i0] + t * (color_r_[i1] - color_r_[i0]),
          color_g_[i0] + t * (color_g_[i1] - color_g_[i0]),
          color_b_[i0] + t * (color_b_[i1] - color_b_[i0]));
    }
  };

  // stride>1：边跨越 step 个体素，预览更稀、更快；终网仍用全体素构网。
  for (int iz = 1; iz < dim_z_ - 1; iz += step) {
    for (int iy = 1; iy < dim_y_ - 1; iy += step) {
      for (int ix = 1; ix < dim_x_ - 1; ix += step) {
        try_edge(ix, iy, iz, std::min(ix + step, dim_x_ - 1), iy, iz);
        try_edge(ix, iy, iz, ix, std::min(iy + step, dim_y_ - 1), iz);
        try_edge(ix, iy, iz, ix, iy, std::min(iz + step, dim_z_ - 1));
      }
    }
  }
  return cloud;
}

TriangleMesh TsdfFusion::ExtractTriangleMesh(int cell_stride) const {
  // min_weight=0.5：边两端都有一定观测才参与；勿要求 cell 八角全满。
  const int s = std::max(1, cell_stride);
  TriangleMesh mesh;
  if (s == 1) {
    mesh = MarchingCubes(tsdf_, weight_, dim_x_, dim_y_, dim_z_, origin_,
                         static_cast<float>(cfg_.voxel_length), 0.5f);
  } else {
    // 边扫粗预览：隔 s 体素抽一层再构网（等价更大体素）
    const int dx = (dim_x_ + s - 1) / s;
    const int dy = (dim_y_ + s - 1) / s;
    const int dz = (dim_z_ + s - 1) / s;
    std::vector<float> ts(static_cast<size_t>(dx) * dy * dz);
    std::vector<float> wt(static_cast<size_t>(dx) * dy * dz);
    for (int z = 0; z < dz; ++z) {
      for (int y = 0; y < dy; ++y) {
        for (int x = 0; x < dx; ++x) {
          const int ox = std::min(x * s, dim_x_ - 1);
          const int oy = std::min(y * s, dim_y_ - 1);
          const int oz = std::min(z * s, dim_z_ - 1);
          const int dst = (z * dy + y) * dx + x;
          const int src = Index(ox, oy, oz);
          ts[static_cast<size_t>(dst)] = tsdf_[static_cast<size_t>(src)];
          wt[static_cast<size_t>(dst)] = weight_[static_cast<size_t>(src)];
        }
      }
    }
    mesh = MarchingCubes(
        ts, wt, dx, dy, dz, origin_,
        static_cast<float>(cfg_.voxel_length) * static_cast<float>(s), 0.5f);
  }
  ColorizeMeshVertices(mesh);
  return mesh;
}

}  // namespace tsdf_recon
