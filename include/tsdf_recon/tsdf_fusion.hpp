#pragma once

#include "tsdf_recon/config.hpp"
#include "tsdf_recon/types.hpp"
#include <functional>
#include <vector>

namespace tsdf_recon {

// ---------------------------------------------------------------------------
// 稠密 TSDF 融合（KinectFusion 风格，简化实现）
//
// 体积布局：
//   origin_ = (volume_min_x, volume_min_y, volume_min_z)
//   体素中心世界坐标 = origin + ((i+0.5)*vx, (j+0.5)*vy, (k+0.5)*vz)
//   线性下标 Index = (iz * dim_y + iy) * dim_x + ix
//
// 符号约定（与构网一致）：
//   tsdf ∈ [-1, 1]，经 sdf_trunc 归一化；
//   负值 ≈ 表面后方 / 物体侧；正值 ≈ 相机与表面之间的自由空间；
//   零交叉 ≈ 表面。未观测处 weight=0，tsdf 初始为 +1。
//
// 更新方式：体素→图像投影；sdf = D - cam_z；sdf < -μ 跳过（见 .cpp）。
//
// 构网入口：
//   ExtractTriangleMesh()           → Surface Nets（默认推荐）
//   ExtractOrientedPointCloud()     → 供可选 Poisson 使用
// 概念说明：docs/tsdf-concepts-notes.md
// ---------------------------------------------------------------------------
class TsdfFusion {
 public:
  TsdfFusion(const FusionConfig& cfg, const Intrinsics& intrinsics);

  // 按当前 FusionConfig 重建空体积（BA 重融前会调用）。
  void Reset();

  // 将一帧深度按 camera_to_world 融入体积（体素投影到图像再写回 SDF）。
  void Integrate(const FramePacket& frame, const Eigen::Matrix4d& camera_to_world);

  // 帧到模型跟踪（KinectFusion 风格）：
  //   用 prev_c2w 对体积做 raycast → 模型点；当前深度反投影 → ICP → 新的 c2w。
  //   对应点过少时返回 prev_c2w（跟丢保底）。
  Eigen::Matrix4d TrackFrameToModel(const FramePacket& frame,
                                    const Eigen::Matrix4d& prev_c2w,
                                    double max_corr_dist = 0.08) const;

  // 扫完全局精炼：冻结当前体积，逐帧 TrackFrameToModel 校正位姿（非实时边扫路径）。
  struct PoseRefineStats {
    int frames = 0;
    int updated = 0;               // 位姿相对初值有明显变化的帧数
    double mean_trans_delta = 0;   // 米
    double max_trans_delta = 0;    // 米
    double mean_rot_delta_deg = 0;
    double max_rot_delta_deg = 0;
    double refine_ms = 0;
  };
  // on_progress(i, n)：完成第 i 帧（0-based）后回调，便于 UI 心跳；可为空。
  using PoseRefineProgressFn = std::function<void(size_t i, size_t n)>;
  std::vector<Eigen::Matrix4d> RefinePosesAgainstModel(
      const std::vector<FramePacket>& frames,
      const std::vector<Eigen::Matrix4d>& initial_poses,
      double max_corr_dist,
      PoseRefineStats* stats = nullptr,
      const PoseRefineProgressFn& on_progress = {}) const;

  // UI 预览：等值边零点；stride>1 抽稀加速。
  PointCloud ExtractPointCloud(float iso = 0.0f, int stride = 1) const;

  // 等值边零点 + 紧邻表面采样，附外法向 -∇tsdf，供 Face3D Poisson。
  PointCloud ExtractOrientedPointCloud(float iso = 0.0f,
                                       float band = 0.4f) const;

  // Surface Nets 抽 tsdf=0；cell_stride>1 时隔格采样，边扫粗预览用。
  // integrate_color 时为顶点填体积融合色。
  TriangleMesh ExtractTriangleMesh(int cell_stride = 1) const;

  int IntegratedFrames() const { return integrated_frames_; }

 private:
  bool WorldToVoxel(const Eigen::Vector3f& p, int& ix, int& iy, int& iz) const;
  Eigen::Vector3f VoxelToWorld(int ix, int iy, int iz) const;
  // 中心差分梯度；指向自由空间（+TSDF 增大方向），构网/泊松时常取反作外法向。
  Eigen::Vector3f GradientAt(int ix, int iy, int iz) const;
  float SampleTsdf(const Eigen::Vector3f& world, float* weight_out = nullptr) const;
  // 最近体素 RGB；无色体积或未观测返回 false。
  bool SampleColor(const Eigen::Vector3f& world, Eigen::Vector3f& rgb) const;
  void ColorizeMeshVertices(TriangleMesh& mesh) const;
  // 上一帧位姿下的模型顶点图（相机系）；invalid 处置 z<=0。
  void RaycastVertexMap(const Eigen::Matrix4d& camera_to_world,
                        int pixel_stride,
                        std::vector<Eigen::Vector3f>& cam_pts,
                        std::vector<uint8_t>& valid,
                        int& map_w,
                        int& map_h) const;
  int Index(int ix, int iy, int iz) const { return (iz * dim_y_ + iy) * dim_x_ + ix; }

  FusionConfig cfg_;
  Intrinsics intrinsics_;
  int dim_x_ = 0, dim_y_ = 0, dim_z_ = 0;
  Eigen::Vector3f origin_{0, 0, 0};
  std::vector<float> tsdf_;    // 截断符号距离，[-1,1]
  std::vector<float> weight_;  // 观测权重；0=未观测；上限在 Integrate 内钳到 64
  // integrate_color 时分配；与 tsdf_ 等长，线性 RGB [0,1]
  std::vector<float> color_r_;
  std::vector<float> color_g_;
  std::vector<float> color_b_;
  int integrated_frames_ = 0;
};

}  // namespace tsdf_recon
