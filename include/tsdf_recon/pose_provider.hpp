#pragma once

#include "tsdf_recon/config.hpp"
#include "tsdf_recon/types.hpp"
#include <memory>
#include <string>
#include <vector>

namespace tsdf_recon {

// ---------------------------------------------------------------------------
// 位姿提供接口：融合假定每帧已知 camera_to_world
//
//   FixedPoseProvider — 数据集真值（poses.txt）
//   SlamPoseProvider  — 运行时估位姿（占位；方案另定）
//   CreatePoseProvider 按 AppConfig.pose_source 选择
// ---------------------------------------------------------------------------
class IPoseProvider {
 public:
  virtual ~IPoseProvider() = default;
  virtual void Reset() {}
  virtual Eigen::Matrix4d NextPose(const FramePacket& frame) = 0;
  virtual bool SupportsGlobalRefine() const { return false; }
  virtual std::vector<Eigen::Matrix4d> GlobalRefine(
      const std::vector<FramePacket>& frames,
      const std::vector<Eigen::Matrix4d>& initial_poses) {
    (void)frames;
    return initial_poses;
  }
  virtual std::string Name() const = 0;
};

class FixedPoseProvider : public IPoseProvider {
 public:
  FixedPoseProvider(std::vector<Eigen::Matrix4d> poses, std::string name);
  void Reset() override;
  Eigen::Matrix4d NextPose(const FramePacket& frame) override;
  std::string Name() const override { return name_; }

 private:
  std::vector<Eigen::Matrix4d> poses_;
  std::string name_;
  size_t cursor_ = 0;
};

std::unique_ptr<IPoseProvider> CreatePoseProvider(
    const AppConfig& cfg,
    const Intrinsics& intrinsics,
    std::vector<Eigen::Matrix4d> known_poses);

}  // namespace tsdf_recon
