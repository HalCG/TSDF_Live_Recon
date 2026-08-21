#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <string>
#include <vector>

namespace tsdf_recon {

struct Intrinsics {
  int width = 640;
  int height = 480;
  double fx = 525.0;
  double fy = 525.0;
  double cx = 319.5;
  double cy = 239.5;
};

struct ImageU8 {
  int width = 0;
  int height = 0;
  int channels = 3;
  std::vector<uint8_t> data;
};

struct ImageU16 {
  int width = 0;
  int height = 0;
  std::vector<uint16_t> data;
  uint16_t At(int x, int y) const { return data[static_cast<size_t>(y * width + x)]; }
};

// 一帧：深度必填；color 可选（有则用于真彩点云 / integrate_color）；位姿由 SLAM 写入融合
struct FramePacket {
  ImageU8 color;
  ImageU16 depth;
  Eigen::Matrix4d camera_to_world = Eigen::Matrix4d::Identity();
  int index = 0;
};

struct PointCloud {
  std::vector<Eigen::Vector3f> points;
  std::vector<Eigen::Vector3f> normals;
  std::vector<Eigen::Vector3f> colors;  // 可选，0..1 RGB；与 points 等长时 Viewer 按顶点色画
  void Clear() {
    points.clear();
    normals.clear();
    colors.clear();
  }
};

struct TriangleMesh {
  std::vector<Eigen::Vector3f> vertices;
  std::vector<Eigen::Vector3i> triangles;
  std::vector<Eigen::Vector3f> normals;
  std::vector<Eigen::Vector3f> colors;  // 可选顶点色 0..1
};

}  // namespace tsdf_recon
