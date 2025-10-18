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

// 一帧：深度必填；color 可选（本版融合/构网不用色）；位姿由 SLAM 写入融合
struct FramePacket {
  ImageU8 color;
  ImageU16 depth;
  Eigen::Matrix4d camera_to_world = Eigen::Matrix4d::Identity();
  int index = 0;
};

struct PointCloud {
  std::vector<Eigen::Vector3f> points;
  std::vector<Eigen::Vector3f> normals;
  void Clear() {
    points.clear();
    normals.clear();
  }
};

struct TriangleMesh {
  std::vector<Eigen::Vector3f> vertices;
  std::vector<Eigen::Vector3i> triangles;
  std::vector<Eigen::Vector3f> normals;
};

}  // namespace tsdf_recon
