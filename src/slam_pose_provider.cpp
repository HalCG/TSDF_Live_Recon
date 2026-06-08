// =============================================================================
// 帧间 ICP + 丢帧后 Δ 外推初值 + 恢复时加严门控（防误 ACCEPT 带歪后续融合）
// icp_mode: nn_point（3D NN + 点到点）| projective_plane（投影对应 + 点到平面）
// =============================================================================

#include "tsdf_recon/slam_pose_provider.hpp"
#include "tsdf_recon/voxel_hash_nn.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <sstream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tsdf_recon {
namespace {

double RotationAngleDeg(const Eigen::Matrix3d& R) {
  const double c = std::max(-1.0, std::min(1.0, 0.5 * (R.trace() - 1.0)));
  return std::acos(c) * 180.0 / 3.14159265358979323846;
}

Eigen::Matrix4d RigidFromCorrespondences(const std::vector<Eigen::Vector3f>& a,
                                         const std::vector<Eigen::Vector3f>& b) {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  if (a.size() < 16 || a.size() != b.size()) return T;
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
  T.block<3, 3>(0, 0) = R.cast<double>();
  T.block<3, 1>(0, 3) = (cb - R * ca).cast<double>();
  return T;
}

// 点到平面增量：对当前 T 求小运动 (ω, υ)，使 n·(ω×p_t + υ) ≈ n·(q - p_t)
Eigen::Matrix4d PointToPlaneDelta(const std::vector<Eigen::Vector3f>& p_t,
                                  const std::vector<Eigen::Vector3f>& q,
                                  const std::vector<Eigen::Vector3f>& n) {
  Eigen::Matrix4d dT = Eigen::Matrix4d::Identity();
  if (p_t.size() < 16 || p_t.size() != q.size() || p_t.size() != n.size()) {
    return dT;
  }
  Eigen::Matrix<double, 6, 6> AtA = Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> Atb = Eigen::Matrix<double, 6, 1>::Zero();
  for (size_t i = 0; i < p_t.size(); ++i) {
    const Eigen::Vector3d nn = n[i].cast<double>();
    const Eigen::Vector3d pp = p_t[i].cast<double>();
    const Eigen::Vector3d qq = q[i].cast<double>();
    if (nn.squaredNorm() < 1e-12) continue;
    Eigen::Matrix<double, 6, 1> J;
    const Eigen::Vector3d c = pp.cross(nn);
    J << c.x(), c.y(), c.z(), nn.x(), nn.y(), nn.z();
    const double r = nn.dot(qq - pp);
    AtA += J * J.transpose();
    Atb += J * r;
  }
  AtA.diagonal().array() += 1e-6;
  const Eigen::Matrix<double, 6, 1> x = AtA.ldlt().solve(Atb);
  const Eigen::Vector3d w = x.head<3>();
  const Eigen::Vector3d v = x.tail<3>();
  const double ang = w.norm();
  Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
  if (ang > 1e-12) {
    dR = Eigen::AngleAxisd(ang, w / ang).toRotationMatrix();
  }
  dT.block<3, 3>(0, 0) = dR;
  dT.block<3, 1>(0, 3) = v;
  return dT;
}

bool IsProjectivePlane(const std::string& mode) {
  return mode == "projective_plane" || mode == "proj_plane";
}

}  // namespace

Eigen::Matrix4d SlamPoseProvider::RepeatDelta(const Eigen::Matrix4d& delta, int times) {
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  const int n = std::max(0, times);
  for (int i = 0; i < n; ++i) T = delta * T;
  return T;
}

Eigen::Matrix4d SlamPoseProvider::ScaleDelta(const Eigen::Matrix4d& delta, double s) {
  Eigen::Matrix4d out = Eigen::Matrix4d::Identity();
  const Eigen::AngleAxisd aa(delta.block<3, 3>(0, 0));
  out.block<3, 3>(0, 0) =
      Eigen::AngleAxisd(aa.angle() * s, aa.axis()).toRotationMatrix();
  out.block<3, 1>(0, 3) = delta.block<3, 1>(0, 3) * s;
  return out;
}

SlamPoseProvider::SlamPoseProvider(const SlamConfig& cfg,
                                   const Intrinsics& intrinsics,
                                   double depth_scale,
                                   double depth_trunc)
    : cfg_(cfg),
      intrinsics_(intrinsics),
      depth_scale_(depth_scale),
      depth_trunc_(depth_trunc) {}

void SlamPoseProvider::ClearKeyframeMaps() {
  keyframe_depth_ = ImageU16{};
  kf_w_ = kf_h_ = 0;
  kf_valid_count_ = 0;
  keyframe_vertex_.clear();
  keyframe_normal_.clear();
  keyframe_valid_.clear();
}

void SlamPoseProvider::BuildKeyframeMaps(const ImageU16& depth) {
  kf_w_ = depth.width;
  kf_h_ = depth.height;
  const size_t n = static_cast<size_t>(kf_w_ * kf_h_);
  keyframe_vertex_.assign(n, Eigen::Vector3f::Zero());
  keyframe_normal_.assign(n, Eigen::Vector3f::Zero());
  keyframe_valid_.assign(n, 0);

  const float scale = static_cast<float>(depth_scale_);
  const float z_max = static_cast<float>(depth_trunc_);
  const float fx = static_cast<float>(intrinsics_.fx);
  const float fy = static_cast<float>(intrinsics_.fy);
  const float cx = static_cast<float>(intrinsics_.cx);
  const float cy = static_cast<float>(intrinsics_.cy);

  auto backproj = [&](int u, int v, Eigen::Vector3f& out) -> bool {
    if (u < 0 || v < 0 || u >= kf_w_ || v >= kf_h_) return false;
    const uint16_t d = depth.At(u, v);
    if (!d) return false;
    const float z = static_cast<float>(d) / scale;
    if (z < 0.08f || z > z_max) return false;
    out = Eigen::Vector3f((u - cx) / fx * z, (v - cy) / fy * z, z);
    return true;
  };

  kf_valid_count_ = 0;
  for (int v = 0; v < kf_h_; ++v) {
    for (int u = 0; u < kf_w_; ++u) {
      Eigen::Vector3f p;
      if (!backproj(u, v, p)) continue;
      const size_t idx = static_cast<size_t>(v * kf_w_ + u);
      keyframe_vertex_[idx] = p;
      keyframe_valid_[idx] = 1;
      ++kf_valid_count_;
    }
  }

  for (int v = 1; v < kf_h_ - 1; ++v) {
    for (int u = 1; u < kf_w_ - 1; ++u) {
      const size_t idx = static_cast<size_t>(v * kf_w_ + u);
      if (!keyframe_valid_[idx]) continue;
      const size_t il = static_cast<size_t>(v * kf_w_ + (u - 1));
      const size_t ir = static_cast<size_t>(v * kf_w_ + (u + 1));
      const size_t iu = static_cast<size_t>((v - 1) * kf_w_ + u);
      const size_t id = static_cast<size_t>((v + 1) * kf_w_ + u);
      if (!keyframe_valid_[il] || !keyframe_valid_[ir] || !keyframe_valid_[iu] ||
          !keyframe_valid_[id]) {
        continue;
      }
      const Eigen::Vector3f dx = keyframe_vertex_[ir] - keyframe_vertex_[il];
      const Eigen::Vector3f dy = keyframe_vertex_[id] - keyframe_vertex_[iu];
      Eigen::Vector3f n = dx.cross(dy);
      if (n.squaredNorm() < 1e-12f) continue;
      n.normalize();
      // 相机看向 +Z，法向朝向相机（与深度面一致）
      if (n.z() > 0.f) n = -n;
      keyframe_normal_[idx] = n;
    }
  }
}

void SlamPoseProvider::SetKeyframe(const FramePacket& frame, PointCloud cloud) {
  keyframe_cloud_ = std::move(cloud);
  keyframe_depth_ = frame.depth;
  if (IsProjectivePlane(cfg_.icp_mode)) {
    BuildKeyframeMaps(keyframe_depth_);
  } else {
    ClearKeyframeMaps();
    // 仍保留深度副本，便于运行中切换对照（体积可忽略）
    keyframe_depth_ = frame.depth;
  }
}

void SlamPoseProvider::Reset() {
  has_keyframe_ = false;
  keyframe_cloud_.Clear();
  ClearKeyframeMaps();
  keyframe_c2w_ = Eigen::Matrix4d::Identity();
  last_delta_ = Eigen::Matrix4d::Identity();
  current_c2w_ = Eigen::Matrix4d::Identity();
  skipped_since_accept_ = 0;
  accepted_count_ = 0;
  rejected_count_ = 0;
  align_calls_ = 0;
  align_ms_total_ = 0.0;
  align_ms_max_ = 0.0;
  align_ms_min_ = 1e9;
  last_icp_src_pts_ = 0;
  last_icp_dst_pts_ = 0;
}

std::string SlamPoseProvider::PerfFileTag() const {
  if (IsProjectivePlane(cfg_.icp_mode)) {
    return std::string("proj_plane") + (cfg_.icp_omp ? "_omp1" : "_omp0");
  }
  return cfg_.nn_backend + (cfg_.icp_omp ? "_omp1" : "_omp0");
}

std::string SlamPoseProvider::FormatPerfSummary() const {
  int omp_threads = 1;
#ifdef _OPENMP
  if (cfg_.icp_omp) omp_threads = omp_get_max_threads();
#else
  omp_threads = 0;  // 编译未开 OpenMP
#endif
  std::ostringstream os;
  os << "icp_mode=" << cfg_.icp_mode
     << "  nn_backend=" << cfg_.nn_backend
     << "  icp_omp=" << (cfg_.icp_omp ? "1" : "0")
     << "  omp_threads=" << omp_threads
     << "  align_calls=" << align_calls_
     << "  align_total_ms=" << align_ms_total_
     << "  align_avg_ms=" << AlignAvgMs()
     << "  align_min_ms=" << AlignMinMs()
     << "  align_max_ms=" << align_ms_max_
     << "  last_icp_pts=" << last_icp_src_pts_ << "/" << last_icp_dst_pts_
     << "  accepted=" << accepted_count_
     << "  rejected=" << rejected_count_
     << "  max_icp_points=" << cfg_.max_icp_points
     << "  icp_iters=" << cfg_.icp_iterations
     << "  backproject_stride=" << cfg_.backproject_stride;
  return os.str();
}

PointCloud SlamPoseProvider::BackProject(const FramePacket& frame) const {
  PointCloud cloud;
  const float scale = static_cast<float>(depth_scale_);
  const float z_max = static_cast<float>(depth_trunc_);
  const int step = std::max(1, cfg_.backproject_stride);
  const float fx = static_cast<float>(intrinsics_.fx);
  const float fy = static_cast<float>(intrinsics_.fy);
  const float cx = static_cast<float>(intrinsics_.cx);
  const float cy = static_cast<float>(intrinsics_.cy);
  cloud.points.reserve(static_cast<size_t>(frame.depth.width * frame.depth.height) /
                       static_cast<size_t>(step * step));
  for (int v = 0; v < frame.depth.height; v += step) {
    for (int u = 0; u < frame.depth.width; u += step) {
      const uint16_t d = frame.depth.At(u, v);
      if (!d) continue;
      const float z = static_cast<float>(d) / scale;
      if (z < 0.08f || z > z_max) continue;
      cloud.points.emplace_back((u - cx) / fx * z, (v - cy) / fy * z, z);
    }
  }
  return cloud;
}

bool SlamPoseProvider::AlignNnPoint(const PointCloud& src,
                                    const PointCloud& dst,
                                    const Eigen::Matrix4d& T_init,
                                    Eigen::Matrix4d& T_out,
                                    int& corr_out,
                                    float& inlier_ratio_out,
                                    float& rmse_out) const {
  if (src.points.size() < 40 || dst.points.size() < 40) {
    corr_out = 0;
    inlier_ratio_out = 0.f;
    rmse_out = 1e3f;
    return false;
  }

  const float max_corr = static_cast<float>(cfg_.max_corr_dist);
  const float max_corr2 = max_corr * max_corr;
  const int icp_iters = std::max(1, cfg_.icp_iterations);
  const size_t max_pts = static_cast<size_t>(std::max(200, cfg_.max_icp_points));
  const bool use_hash = (cfg_.nn_backend != "brute");

  auto subsample = [&](const PointCloud& cloud) {
    std::vector<Eigen::Vector3f> out;
    if (cloud.points.empty()) return out;
    const size_t step = std::max<size_t>(1, cloud.points.size() / max_pts);
    out.reserve((cloud.points.size() + step - 1) / step);
    for (size_t i = 0; i < cloud.points.size(); i += step) {
      out.push_back(cloud.points[i]);
    }
    return out;
  };
  const std::vector<Eigen::Vector3f> src_pts = subsample(src);
  const std::vector<Eigen::Vector3f> dst_pts = subsample(dst);
  last_icp_src_pts_ = src_pts.size();
  last_icp_dst_pts_ = dst_pts.size();
  if (src_pts.size() < 40 || dst_pts.size() < 40) {
    corr_out = 0;
    inlier_ratio_out = 0.f;
    rmse_out = 1e3f;
    return false;
  }

  VoxelHashNN dst_nn;
  if (use_hash) dst_nn.Build(dst_pts, max_corr);

  auto nearest = [&](const Eigen::Vector3f& q, Eigen::Vector3f& qbest,
                     float& best_d2) -> bool {
    if (use_hash) return dst_nn.Nearest(q, max_corr2, qbest, best_d2);
    float best = max_corr2;
    bool hit = false;
    for (const auto& dp : dst_pts) {
      const float d2 = (dp - q).squaredNorm();
      if (d2 < best) {
        best = d2;
        qbest = dp;
        hit = true;
      }
    }
    if (!hit) return false;
    best_d2 = best;
    return true;
  };

  const bool use_omp = cfg_.icp_omp;
  const int n_src = static_cast<int>(src_pts.size());

  auto collect_corrs = [&](const Eigen::Matrix3f& R, const Eigen::Vector3f& t,
                           std::vector<Eigen::Vector3f>& a,
                           std::vector<Eigen::Vector3f>& b, double& sum_e2,
                           int& attempts) {
    std::vector<char> hit(static_cast<size_t>(n_src), 0);
    std::vector<Eigen::Vector3f> qbests(static_cast<size_t>(n_src));
    std::vector<float> d2s(static_cast<size_t>(n_src), 0.f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_omp)
#endif
    for (int i = 0; i < n_src; ++i) {
      const Eigen::Vector3f q = R * src_pts[static_cast<size_t>(i)] + t;
      Eigen::Vector3f qbest;
      float best = 0.f;
      if (nearest(q, qbest, best)) {
        hit[static_cast<size_t>(i)] = 1;
        qbests[static_cast<size_t>(i)] = qbest;
        d2s[static_cast<size_t>(i)] = best;
      }
    }

    attempts = n_src;
    a.clear();
    b.clear();
    a.reserve(static_cast<size_t>(n_src));
    b.reserve(static_cast<size_t>(n_src));
    sum_e2 = 0.0;
    for (int i = 0; i < n_src; ++i) {
      if (!hit[static_cast<size_t>(i)]) continue;
      a.push_back(src_pts[static_cast<size_t>(i)]);
      b.push_back(qbests[static_cast<size_t>(i)]);
      sum_e2 += static_cast<double>(d2s[static_cast<size_t>(i)]);
    }
  };

  Eigen::Matrix4d T = T_init;
  int best_corr = 0;
  float best_inlier = 0.f;
  float best_rmse = 1e3f;

  for (int it = 0; it < icp_iters; ++it) {
    const Eigen::Matrix3f R = T.block<3, 3>(0, 0).cast<float>();
    const Eigen::Vector3f t = T.block<3, 1>(0, 3).cast<float>();

    std::vector<Eigen::Vector3f> a, b;
    int attempts = 0;
    double sum_e2 = 0.0;
    collect_corrs(R, t, a, b, sum_e2, attempts);

    if (a.size() < 30) break;
    T = RigidFromCorrespondences(a, b);

    best_corr = static_cast<int>(a.size());
    best_inlier = (attempts > 0)
                      ? static_cast<float>(a.size()) / static_cast<float>(attempts)
                      : 0.f;
    best_rmse = static_cast<float>(std::sqrt(sum_e2 / static_cast<double>(a.size())));
  }

  {
    const Eigen::Matrix3f R = T.block<3, 3>(0, 0).cast<float>();
    const Eigen::Vector3f t = T.block<3, 1>(0, 3).cast<float>();
    std::vector<Eigen::Vector3f> a, b;
    int attempts = 0;
    double sum_e2 = 0.0;
    collect_corrs(R, t, a, b, sum_e2, attempts);
    const int inl = static_cast<int>(a.size());
    corr_out = inl;
    inlier_ratio_out =
        (attempts > 0) ? static_cast<float>(inl) / static_cast<float>(attempts) : 0.f;
    rmse_out = (inl > 0)
                   ? static_cast<float>(std::sqrt(sum_e2 / static_cast<double>(inl)))
                   : 1e3f;
    if (corr_out < best_corr) {
      corr_out = best_corr;
      inlier_ratio_out = best_inlier;
      rmse_out = best_rmse;
    }
  }

  T_out = T;
  return corr_out >= 30;
}

bool SlamPoseProvider::AlignProjectivePlane(const PointCloud& src,
                                            const Eigen::Matrix4d& T_init,
                                            Eigen::Matrix4d& T_out,
                                            int& corr_out,
                                            float& inlier_ratio_out,
                                            float& rmse_out) const {
  if (src.points.size() < 40 || kf_w_ <= 2 || kf_h_ <= 2 ||
      keyframe_valid_.size() != static_cast<size_t>(kf_w_ * kf_h_)) {
    corr_out = 0;
    inlier_ratio_out = 0.f;
    rmse_out = 1e3f;
    return false;
  }

  const float max_corr = static_cast<float>(cfg_.max_corr_dist);
  const float max_corr2 = max_corr * max_corr;
  const float max_dz = max_corr;
  const int icp_iters = std::max(1, cfg_.icp_iterations);
  const size_t max_pts = static_cast<size_t>(std::max(200, cfg_.max_icp_points));

  std::vector<Eigen::Vector3f> src_pts;
  {
    const size_t step = std::max<size_t>(1, src.points.size() / max_pts);
    src_pts.reserve((src.points.size() + step - 1) / step);
    for (size_t i = 0; i < src.points.size(); i += step) {
      src_pts.push_back(src.points[i]);
    }
  }
  last_icp_src_pts_ = src_pts.size();
  last_icp_dst_pts_ = kf_valid_count_;
  if (src_pts.size() < 40) {
    corr_out = 0;
    inlier_ratio_out = 0.f;
    rmse_out = 1e3f;
    return false;
  }

  const float fx = static_cast<float>(intrinsics_.fx);
  const float fy = static_cast<float>(intrinsics_.fy);
  const float cx = static_cast<float>(intrinsics_.cx);
  const float cy = static_cast<float>(intrinsics_.cy);
  const bool use_omp = cfg_.icp_omp;
  const int n_src = static_cast<int>(src_pts.size());

  auto collect_corrs = [&](const Eigen::Matrix3f& R, const Eigen::Vector3f& t,
                           std::vector<Eigen::Vector3f>& p_t,
                           std::vector<Eigen::Vector3f>& q,
                           std::vector<Eigen::Vector3f>& n, double& sum_e2,
                           int& attempts) {
    std::vector<char> hit(static_cast<size_t>(n_src), 0);
    std::vector<Eigen::Vector3f> pbuf(static_cast<size_t>(n_src));
    std::vector<Eigen::Vector3f> qbuf(static_cast<size_t>(n_src));
    std::vector<Eigen::Vector3f> nbuf(static_cast<size_t>(n_src));
    std::vector<float> e2s(static_cast<size_t>(n_src), 0.f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_omp)
#endif
    for (int i = 0; i < n_src; ++i) {
      const Eigen::Vector3f pt = R * src_pts[static_cast<size_t>(i)] + t;
      if (pt.z() < 0.08f) continue;
      const float uu = fx * pt.x() / pt.z() + cx;
      const float vv = fy * pt.y() / pt.z() + cy;
      const int ui = static_cast<int>(std::round(uu));
      const int vi = static_cast<int>(std::round(vv));
      if (ui < 1 || vi < 1 || ui >= kf_w_ - 1 || vi >= kf_h_ - 1) continue;
      const size_t idx = static_cast<size_t>(vi * kf_w_ + ui);
      if (!keyframe_valid_[idx]) continue;
      const Eigen::Vector3f& qq = keyframe_vertex_[idx];
      const Eigen::Vector3f& nn = keyframe_normal_[idx];
      if (nn.squaredNorm() < 1e-12f) continue;
      if (std::abs(qq.z() - pt.z()) > max_dz) continue;
      const Eigen::Vector3f diff = pt - qq;
      if (diff.squaredNorm() > max_corr2) continue;
      const float plane_e = nn.dot(diff);
      hit[static_cast<size_t>(i)] = 1;
      pbuf[static_cast<size_t>(i)] = pt;
      qbuf[static_cast<size_t>(i)] = qq;
      nbuf[static_cast<size_t>(i)] = nn;
      e2s[static_cast<size_t>(i)] = plane_e * plane_e;
    }

    attempts = n_src;
    p_t.clear();
    q.clear();
    n.clear();
    p_t.reserve(static_cast<size_t>(n_src));
    q.reserve(static_cast<size_t>(n_src));
    n.reserve(static_cast<size_t>(n_src));
    sum_e2 = 0.0;
    for (int i = 0; i < n_src; ++i) {
      if (!hit[static_cast<size_t>(i)]) continue;
      p_t.push_back(pbuf[static_cast<size_t>(i)]);
      q.push_back(qbuf[static_cast<size_t>(i)]);
      n.push_back(nbuf[static_cast<size_t>(i)]);
      sum_e2 += static_cast<double>(e2s[static_cast<size_t>(i)]);
    }
  };

  Eigen::Matrix4d T = T_init;
  int best_corr = 0;
  float best_inlier = 0.f;
  float best_rmse = 1e3f;

  for (int it = 0; it < icp_iters; ++it) {
    const Eigen::Matrix3f R = T.block<3, 3>(0, 0).cast<float>();
    const Eigen::Vector3f t = T.block<3, 1>(0, 3).cast<float>();

    std::vector<Eigen::Vector3f> p_t, q, n;
    int attempts = 0;
    double sum_e2 = 0.0;
    collect_corrs(R, t, p_t, q, n, sum_e2, attempts);
    if (p_t.size() < 30) break;

    const Eigen::Matrix4d dT = PointToPlaneDelta(p_t, q, n);
    T = dT * T;

    best_corr = static_cast<int>(p_t.size());
    best_inlier = (attempts > 0)
                      ? static_cast<float>(p_t.size()) / static_cast<float>(attempts)
                      : 0.f;
    best_rmse =
        static_cast<float>(std::sqrt(sum_e2 / static_cast<double>(p_t.size())));
  }

  {
    const Eigen::Matrix3f R = T.block<3, 3>(0, 0).cast<float>();
    const Eigen::Vector3f t = T.block<3, 1>(0, 3).cast<float>();
    std::vector<Eigen::Vector3f> p_t, q, n;
    int attempts = 0;
    double sum_e2 = 0.0;
    collect_corrs(R, t, p_t, q, n, sum_e2, attempts);
    const int inl = static_cast<int>(p_t.size());
    corr_out = inl;
    inlier_ratio_out =
        (attempts > 0) ? static_cast<float>(inl) / static_cast<float>(attempts) : 0.f;
    rmse_out = (inl > 0)
                   ? static_cast<float>(std::sqrt(sum_e2 / static_cast<double>(inl)))
                   : 1e3f;
    if (corr_out < best_corr) {
      corr_out = best_corr;
      inlier_ratio_out = best_inlier;
      rmse_out = best_rmse;
    }
  }

  T_out = T;
  return corr_out >= 30;
}

bool SlamPoseProvider::AlignClouds(const PointCloud& src,
                                   const PointCloud& dst,
                                   const Eigen::Matrix4d& T_init,
                                   Eigen::Matrix4d& T_out,
                                   int& corr_out,
                                   float& inlier_ratio_out,
                                   float& rmse_out) const {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();

  auto finish_timing = [&]() {
    const double ms =
        std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    ++align_calls_;
    align_ms_total_ += ms;
    if (ms > align_ms_max_) align_ms_max_ = ms;
    if (ms < align_ms_min_) align_ms_min_ = ms;
  };

  bool ok = false;
  if (IsProjectivePlane(cfg_.icp_mode)) {
    ok = AlignProjectivePlane(src, T_init, T_out, corr_out, inlier_ratio_out,
                              rmse_out);
  } else {
    ok = AlignNnPoint(src, dst, T_init, T_out, corr_out, inlier_ratio_out,
                      rmse_out);
  }
  finish_timing();
  return ok;
}

PoseTrackResult SlamPoseProvider::Track(const FramePacket& frame) {
  PoseTrackResult res;
  res.skipped_before = skipped_since_accept_;
  PointCloud cloud = BackProject(frame);
  if (cloud.points.size() < 40) {
    res.accepted = false;
    res.reason = "too_few_depth_points";
    ++skipped_since_accept_;
    res.c2w = keyframe_c2w_ * RepeatDelta(last_delta_, skipped_since_accept_);
    current_c2w_ = res.c2w;
    ++rejected_count_;
    return res;
  }

  if (!has_keyframe_) {
    SetKeyframe(frame, std::move(cloud));
    keyframe_c2w_ = Eigen::Matrix4d::Identity();
    current_c2w_ = keyframe_c2w_;
    last_delta_ = Eigen::Matrix4d::Identity();
    has_keyframe_ = true;
    skipped_since_accept_ = 0;
    res.c2w = current_c2w_;
    res.accepted = true;
    res.correspondences = static_cast<int>(keyframe_cloud_.points.size());
    res.inlier_ratio = 1.f;
    res.rmse = 0.f;
    res.reason = "keyframe0";
    ++accepted_count_;
    return res;
  }

  const int steps = skipped_since_accept_ + 1;
  const Eigen::Matrix4d T_init = RepeatDelta(last_delta_, steps);

  Eigen::Matrix4d T_rel;
  int corr = 0;
  float inlier = 0.f, rmse = 0.f;
  const bool ok_align =
      AlignClouds(cloud, keyframe_cloud_, T_init, T_rel, corr, inlier, rmse);

  res.correspondences = corr;
  res.inlier_ratio = inlier;
  res.rmse = rmse;
  res.step_trans = T_rel.block<3, 1>(0, 3).norm();
  res.step_rot_deg = RotationAngleDeg(T_rel.block<3, 3>(0, 0));

  const double step_scale = static_cast<double>(steps);
  const double max_trans = std::min(cfg_.max_step_trans * step_scale, 0.45);
  const double max_rot = std::min(cfg_.max_step_rot_deg * step_scale, 35.0);

  double min_inlier = cfg_.min_inlier_ratio;
  double max_rmse = cfg_.max_rmse;
  int min_corr = cfg_.min_correspondences;
  if (skipped_since_accept_ >= 2) {
    min_inlier = std::max(min_inlier, 0.42);
    max_rmse = std::min(max_rmse, 0.022);
    min_corr = std::max(min_corr, 80);
  }
  if (skipped_since_accept_ >= 8) {
    min_inlier = std::max(min_inlier, 0.52);
    max_rmse = std::min(max_rmse, 0.018);
  }

  auto fail = [&](const char* why) {
    ++skipped_since_accept_;
    res.accepted = false;
    res.reason = why;
    res.c2w = keyframe_c2w_ * RepeatDelta(last_delta_, skipped_since_accept_);
    current_c2w_ = res.c2w;
    ++rejected_count_;
    return res;
  };

  if (!ok_align) return fail("align_failed");
  if (corr < min_corr) return fail("few_correspondences");
  if (inlier < static_cast<float>(min_inlier)) return fail("low_inlier_ratio");
  if (rmse > static_cast<float>(max_rmse)) return fail("high_rmse");
  if (res.step_trans > max_trans) return fail("step_trans_too_large");
  if (res.step_rot_deg > max_rot) return fail("step_rot_too_large");

  const int skipped_now = skipped_since_accept_;
  current_c2w_ = keyframe_c2w_ * T_rel;
  if (steps <= 1) {
    last_delta_ = T_rel;
  } else {
    last_delta_ = ScaleDelta(T_rel, 1.0 / static_cast<double>(steps));
  }
  SetKeyframe(frame, std::move(cloud));
  keyframe_c2w_ = current_c2w_;
  has_keyframe_ = true;
  skipped_since_accept_ = 0;

  res.c2w = current_c2w_;
  res.accepted = true;
  res.skipped_before = skipped_now;
  res.reason = (skipped_now > 0) ? "ok_recover" : "ok";
  ++accepted_count_;
  return res;
}

Eigen::Matrix4d SlamPoseProvider::NextPose(const FramePacket& frame) {
  return Track(frame).c2w;
}

bool SlamPoseProvider::SupportsGlobalRefine() const {
  return cfg_.global_ba_enabled && cfg_.global_ba_trigger == "on_scan_end";
}

std::vector<Eigen::Matrix4d> SlamPoseProvider::GlobalRefine(
    const std::vector<FramePacket>& frames,
    const std::vector<Eigen::Matrix4d>& initial_poses) {
  // 真正的扫完校正在 scan_app：TsdfFusion::RefinePosesAgainstModel + 可选重融。
  // 本接口仅作 IPoseProvider 兼容；无体积时无法单独完成 frame-to-model。
  (void)frames;
  std::cout << "[BA] GlobalRefine via pose provider is a no-op; "
               "scan_app uses RefinePosesAgainstModel when enabled ("
            << initial_poses.size() << " poses)\n";
  return initial_poses;
}

}  // namespace tsdf_recon
