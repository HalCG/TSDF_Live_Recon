#pragma once

#include "tsdf_recon/config.hpp"
#include "tsdf_recon/pose_provider.hpp"

namespace tsdf_recon {

// 一帧跟踪结果：质量门控决定是否融入与是否成为后续参考
struct PoseTrackResult {
  Eigen::Matrix4d c2w = Eigen::Matrix4d::Identity();
  bool accepted = false;       // 合格才 Integrate / 更新关键参考帧
  int correspondences = 0;
  float inlier_ratio = 0.f;
  float rmse = 0.f;            // 米（nn_point=点距；projective_plane=点到平面）
  double step_trans = 0.0;     // 相对上一合格关键帧平移（米）
  double step_rot_deg = 0.0;
  int skipped_before = 0;      // 本帧之前连续 REJECT 次数
  std::string reason;
};

// ---------------------------------------------------------------------------
// 帧间位姿（当前帧 ↔ 上一合格关键帧）
//
//   初值：last_delta 按「距关键帧跳过帧数」外推（避免丢帧后仍用单步 Δ 导致误接受）
//   丢帧后恢复：提高门控；预测位姿仅用于显示，不更新关键帧
//   icp_mode=nn_point：3D NN + 点到点；projective_plane：投影对应 + 点到平面
// ---------------------------------------------------------------------------
class SlamPoseProvider : public IPoseProvider {
 public:
  SlamPoseProvider(const SlamConfig& cfg,
                   const Intrinsics& intrinsics,
                   double depth_scale,
                   double depth_trunc);

  void Reset() override;
  Eigen::Matrix4d NextPose(const FramePacket& frame) override;
  PoseTrackResult Track(const FramePacket& frame);

  bool SupportsGlobalRefine() const override;
  std::vector<Eigen::Matrix4d> GlobalRefine(
      const std::vector<FramePacket>& frames,
      const std::vector<Eigen::Matrix4d>& initial_poses) override;
  std::string Name() const override { return "slam:frame_to_frame_gated"; }

  int AcceptedCount() const { return accepted_count_; }
  int RejectedCount() const { return rejected_count_; }
  int SkippedStreak() const { return skipped_since_accept_; }

  // ICP AlignClouds 计时（跨帧累计，供 brute vs voxel_hash / proj 对比）
  int AlignCallCount() const { return align_calls_; }
  double AlignTotalMs() const { return align_ms_total_; }
  double AlignAvgMs() const {
    return align_calls_ > 0 ? align_ms_total_ / static_cast<double>(align_calls_)
                            : 0.0;
  }
  double AlignMaxMs() const { return align_ms_max_; }
  double AlignMinMs() const {
    return align_calls_ > 0 ? align_ms_min_ : 0.0;
  }
  const std::string& NnBackend() const { return cfg_.nn_backend; }
  const std::string& IcpMode() const { return cfg_.icp_mode; }
  bool IcpOmp() const { return cfg_.icp_omp; }
  // 写盘标签，如 proj_plane_omp1 / voxel_hash_omp0
  std::string PerfFileTag() const;
  std::string FormatPerfSummary() const;

 private:
  PointCloud BackProject(const FramePacket& frame) const;
  void SetKeyframe(const FramePacket& frame, PointCloud cloud);
  void ClearKeyframeMaps();
  void BuildKeyframeMaps(const ImageU16& depth);

  bool AlignClouds(const PointCloud& src,
                   const PointCloud& dst,
                   const Eigen::Matrix4d& T_init,
                   Eigen::Matrix4d& T_out,
                   int& corr_out,
                   float& inlier_ratio_out,
                   float& rmse_out) const;
  bool AlignNnPoint(const PointCloud& src,
                    const PointCloud& dst,
                    const Eigen::Matrix4d& T_init,
                    Eigen::Matrix4d& T_out,
                    int& corr_out,
                    float& inlier_ratio_out,
                    float& rmse_out) const;
  bool AlignProjectivePlane(const PointCloud& src,
                            const Eigen::Matrix4d& T_init,
                            Eigen::Matrix4d& T_out,
                            int& corr_out,
                            float& inlier_ratio_out,
                            float& rmse_out) const;

  static Eigen::Matrix4d RepeatDelta(const Eigen::Matrix4d& delta, int times);
  static Eigen::Matrix4d ScaleDelta(const Eigen::Matrix4d& delta, double s);

  SlamConfig cfg_;
  Intrinsics intrinsics_;
  double depth_scale_ = 1000.0;
  double depth_trunc_ = 3.5;

  bool has_keyframe_ = false;
  PointCloud keyframe_cloud_;
  ImageU16 keyframe_depth_;
  int kf_w_ = 0;
  int kf_h_ = 0;
  size_t kf_valid_count_ = 0;
  std::vector<Eigen::Vector3f> keyframe_vertex_;
  std::vector<Eigen::Vector3f> keyframe_normal_;
  std::vector<uint8_t> keyframe_valid_;

  Eigen::Matrix4d keyframe_c2w_ = Eigen::Matrix4d::Identity();
  Eigen::Matrix4d last_delta_ = Eigen::Matrix4d::Identity();  // 单步 key←curr
  Eigen::Matrix4d current_c2w_ = Eigen::Matrix4d::Identity();
  int skipped_since_accept_ = 0;

  int accepted_count_ = 0;
  int rejected_count_ = 0;

  mutable int align_calls_ = 0;
  mutable double align_ms_total_ = 0.0;
  mutable double align_ms_max_ = 0.0;
  mutable double align_ms_min_ = 1e9;
  mutable size_t last_icp_src_pts_ = 0;
  mutable size_t last_icp_dst_pts_ = 0;
};

}  // namespace tsdf_recon
