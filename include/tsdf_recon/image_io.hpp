#pragma once

#include "tsdf_recon/types.hpp"
#include <string>

namespace tsdf_recon {

// ---------------------------------------------------------------------------
// 图像与几何文件 I/O（stb_image + 自写 PLY）
//
// 【谁在用】
//   Load*  —— Dataset::LoadFrame 读盘
//   Save*  —— 工具/转换脚本侧可选落盘
//   Save*Ply —— 扫完导出预览点云 / 三角网（mesh_postprocess）
//
// 融合只用深度；彩色可加载但不参与 TSDF（integrate_color 预留）。
// ---------------------------------------------------------------------------

// 读 RGB（强制 3 通道）；jpg/png 等 stb 支持的格式。
bool LoadColorImage(const std::string& path, ImageU8& out);

// 读 16 位灰度深度 PNG；米深 = raw / fusion.depth_scale（常 1000 或 TUM 的 5000）。
bool LoadDepthImage16(const std::string& path, ImageU16& out);

// 写彩色：路径以 .png 则 PNG，否则 JPEG。
bool SaveColorImage(const std::string& path, const ImageU8& img);

// 写深度：预览用 8 位 PNG（压显示）+ 旁路 path.u16 保留完整 uint16。
// 注意：回读请用 LoadDepthImage16 读真正的 16 位源；预览 PNG 不能当精确深度。
bool SaveDepthImage16(const std::string& path, const ImageU16& img);

bool SavePointCloudPly(const std::string& path, const PointCloud& cloud);
bool SaveMeshPly(const std::string& path, const TriangleMesh& mesh);

}  // namespace tsdf_recon
