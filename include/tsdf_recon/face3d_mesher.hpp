#pragma once

#include "tsdf_recon/types.hpp"

namespace tsdf_recon {

// Face3DReconEngine 构网选项（仅构网，不做贴图）。
// 注意：Face3D 内部单位为毫米；本工程对外统一用米。
struct Face3dMeshOptions {
  double meters_to_mm = 1000.0;
  // 体素抽稀（mm）。↑更稀更快；↓更密保细节。桌面约 0.5~1。
  double voxel_size_mm = 1.0;
  // 泊松八叉树深度。↑网更细、更慢更吃内存；↓更粗。桌面约 9~10。
  int poisson_depth = 10;
  // 包围盒相对点云外扩。↑边缘更宽松；过小可能裁切表面。
  double poisson_scale = 1.05;
  // 置信度裁剪。↑更狠剪粘连桥/飞边；过大易破洞。桌面约 5。
  double trim_threshold = 5.0;
  bool repair_holes = true;
  double max_hole_perimeter_mm = 80.0;
};

// 流水线：米制点云 →(×1000)→ VoxelFusion → Screened Poisson → 可选补洞 → 米制三角网。
// 适合「只有定向点云」的场景；已有 TSDF 时默认应走 Surface Nets，而非本路径。
// 参数直观效果 / 现象对照：docs/architecture-meshing.md §4、docs/config-reference.md §6。
bool MeshWithFace3d(const PointCloud& cloud_m,
                    TriangleMesh& out_mesh_m,
                    const Face3dMeshOptions& opt = Face3dMeshOptions());

}  // namespace tsdf_recon
