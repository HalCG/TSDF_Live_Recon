#pragma once

#include "tsdf_recon/types.hpp"
#include <string>
#include <vector>

namespace tsdf_recon {

// 数据集元数据：内参、深度尺度、位姿约定、逐帧路径。
struct DatasetMeta {
  Intrinsics intrinsics;
  double depth_scale = 1000.0;
  double depth_trunc = 1.2;
  // 当前实现期望位姿为 camera_to_world（4×4 行主序文本或配套格式）。
  std::string pose_convention = "camera_to_world";
  std::vector<Eigen::Matrix4d> poses;
  std::vector<std::string> color_paths;
  std::vector<std::string> depth_paths;
};

// 从 root_dir 加载 RGB-D 序列（meta + 图像）；LoadFrame 按需读盘。
class Dataset {
 public:
  explicit Dataset(const std::string& root_dir);
  const DatasetMeta& Meta() const { return meta_; }
  // 以深度帧数为准；poses 可缺省（SLAM 路径不依赖文件位姿）
  size_t NumFrames() const { return meta_.depth_paths.size(); }
  FramePacket LoadFrame(size_t index) const;

 private:
  std::string root_;
  DatasetMeta meta_;
};

// 独立位姿文件读写（数据集 poses.txt、合成序列导出等）。
std::vector<Eigen::Matrix4d> LoadPosesFile(const std::string& path);
void SavePosesFile(const std::string& path, const std::vector<Eigen::Matrix4d>& poses);

}  // namespace tsdf_recon
