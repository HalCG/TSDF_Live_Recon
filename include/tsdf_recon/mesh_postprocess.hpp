#pragma once

#include "tsdf_recon/config.hpp"
#include "tsdf_recon/types.hpp"

namespace tsdf_recon {

// 构网后处理：去退化三角、估法向、可选简化（轻量栈默认关）。
TriangleMesh PostProcessMesh(const TriangleMesh& input, const PostProcessConfig& cfg);

// 导出 ASCII/二进制 PLY（实现见 mesh_postprocess.cpp）。
bool ExportMesh(const TriangleMesh& mesh, const std::string& path);
bool ExportPointCloud(const PointCloud& cloud, const std::string& path);

}  // namespace tsdf_recon
