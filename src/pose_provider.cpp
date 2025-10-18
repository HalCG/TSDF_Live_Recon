// =============================================================================
// 位姿工厂：pose_source=dataset → 真值；slam → 帧间门控 ICP
// =============================================================================

#include "tsdf_recon/pose_provider.hpp"

#include "tsdf_recon/slam_pose_provider.hpp"

#include <stdexcept>

namespace tsdf_recon {

FixedPoseProvider::FixedPoseProvider(std::vector<Eigen::Matrix4d> poses,
                                     std::string name)
    : poses_(std::move(poses)), name_(std::move(name)) {}

void FixedPoseProvider::Reset() { cursor_ = 0; }

Eigen::Matrix4d FixedPoseProvider::NextPose(const FramePacket& frame) {
  (void)frame;
  if (cursor_ >= poses_.size()) {
    throw std::runtime_error("FixedPoseProvider: no more poses");
  }
  return poses_[cursor_++];
}

std::unique_ptr<IPoseProvider> CreatePoseProvider(
    const AppConfig& cfg,
    const Intrinsics& intrinsics,
    std::vector<Eigen::Matrix4d> known_poses) {
  if (cfg.pose_source == "slam") {
    return std::make_unique<SlamPoseProvider>(cfg.slam, intrinsics,
                                              cfg.fusion.depth_scale,
                                              cfg.fusion.depth_trunc);
  }
  if (known_poses.empty()) {
    throw std::runtime_error(
        "pose_source=dataset 需要 poses.txt（真值 camera_to_world）；"
        "若要改用估位姿请设 pose_source=slam");
  }
  return std::make_unique<FixedPoseProvider>(std::move(known_poses), "dataset_gt");
}

}  // namespace tsdf_recon
