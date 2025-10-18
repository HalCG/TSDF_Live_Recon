#pragma once

#include "tsdf_recon/types.hpp"
#include <vector>

namespace tsdf_recon {

// ---------------------------------------------------------------------------
// TSDF 等值面构网（实现为 Surface Nets，函数名沿用 MarchingCubes）
//
// 输入：
//   tsdf / weight — 与体积同尺寸的稠密数组，下标 (z*dim_y+y)*dim_x+x
//   origin        — 体素 (0,0,0) 角点对应的世界坐标（米）
//   voxel_length  — 体素边长（米）
//   min_weight    — 边上两端点权重均须 ≥ 此值才参与零交叉（建议 0.5）
//
// 约定：
//   tsdf < 0 物体内部（或表面后方）；tsdf > 0 自由空间；0 为表面。
//   截断带外 weight≈0，切勿要求「格子八角全有观测」——否则表面附近几乎无网。
//
// 为何用 Surface Nets 而非经典 MC 查表：
//   部分观测体积上更稳；实现短；对桌面等平面更干净。
//   详见 docs/architecture-meshing.md 与 docs/case-tsdf-meshing-fix.md。
// ---------------------------------------------------------------------------
TriangleMesh MarchingCubes(
    const std::vector<float>& tsdf,
    const std::vector<float>& weight,
    int dim_x, int dim_y, int dim_z,
    const Eigen::Vector3f& origin,
    float voxel_length,
    float min_weight = 0.5f);

}  // namespace tsdf_recon
