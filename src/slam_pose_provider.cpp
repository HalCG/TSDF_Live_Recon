// =============================================================================
// 帧间 ICP + 丢帧后 Δ 外推初值 + 恢复时加严门控（防误 ACCEPT 带歪后续融合）
// =============================================================================

#include "tsdf_recon/slam_pose_provider.hpp"
#include "tsdf_recon/voxel_hash_nn.hpp"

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

void SlamPoseProvider::Reset() {
  has_keyframe_ = false;
  keyframe_cloud_.Clear();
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
  os << "nn_backend=" << cfg_.nn_backend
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

  if (src.points.size() < 40 || dst.points.size() < 40) {
    corr_out = 0;
    inlier_ratio_out = 0.f;
    rmse_out = 1e3f;
    finish_timing();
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
    finish_timing();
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

  // 并行找对应：先写 per-point 缓冲，再串行归约（刚体求解仍串行）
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
  finish_timing();
  return corr_out >= 30;
}

PoseTrackResult SlamPoseProvider::Track(const FramePacket& frame) {
  PoseTrackResult res;
  res.skipped_before = skipped_since_accept_;
  PointCloud cloud = BackProject(frame);
  if (cloud.points.size() < 40) {
    res.accepted = false;
    res.reason = "too_few_depth_points";
    ++skipped_since_accept_;
    // 显示用预测位姿，不更新关键帧
    res.c2w = keyframe_c2w_ * RepeatDelta(last_delta_, skipped_since_accept_);
    current_c2w_ = res.c2w;
    ++rejected_count_;
    return res;
  }

  if (!has_keyframe_) {
    keyframe_cloud_ = cloud;
    keyframe_c2w_ = Eigen::Matrix4d::Identity();
    current_c2w_ = keyframe_c2w_;
    last_delta_ = Eigen::Matrix4d::Identity();
    has_keyframe_ = true;
    skipped_since_accept_ = 0;
    res.c2w = current_c2w_;
    res.accepted = true;
    res.correspondences = static_cast<int>(cloud.points.size());
    res.inlier_ratio = 1.f;
    res.rmse = 0.f;
    res.reason = "keyframe0";
    ++accepted_count_;
    return res;
  }

  // 丢帧后：用单步 Δ 外推 (skip+1) 步作 ICP 初值，避免仍用「一步 Δ」对远帧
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

  // 相对关键帧允许的步长随跳过帧数放大（有上限）
  const double step_scale = static_cast<double>(steps);
  const double max_trans = std::min(cfg_.max_step_trans * step_scale, 0.45);
  const double max_rot = std::min(cfg_.max_step_rot_deg * step_scale, 35.0);

  // 丢帧恢复：加严，防止「勉强对上」却写进错误位姿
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
    // 界面：恒速外推，仍显示「在动」；不融、不换关键帧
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

  // 合格：更新关键帧；单步 Δ 从多步相对位姿折回，供下一帧初值
  const int skipped_now = skipped_since_accept_;
  current_c2w_ = keyframe_c2w_ * T_rel;
  if (steps <= 1) {
    last_delta_ = T_rel;
  } else {
    last_delta_ = ScaleDelta(T_rel, 1.0 / static_cast<double>(steps));
  }
  keyframe_cloud_ = std::move(cloud);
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
  (void)frames;
  std::cout << "[BA] placeholder: keep " << initial_poses.size() << " poses\n";
  return initial_poses;
}

}  // namespace tsdf_recon
