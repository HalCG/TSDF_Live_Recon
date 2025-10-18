// =============================================================================
// Face3D 可选构网路径（仅构网，无贴图）
// 米制定向点云 → mm → VoxelFusion → Screened Poisson → 可选补洞 → 米制网格
// 已有 TSDF 时默认应走 Surface Nets；本路径适合「只有点云」或对比实验。
// =============================================================================

#include "tsdf_recon/face3d_mesher.hpp"

#include "face_recon/common/logger.h"
#include "face_recon/meshing/halfedge_mesh.h"
#include "face_recon/meshing/mesh_hole_repair.h"
#include "face_recon/meshing/poisson_recon.h"
#include "face_recon/meshing/voxel_fusion.h"

#include <iostream>

namespace tsdf_recon {

bool MeshWithFace3d(const PointCloud& cloud_m,
                    TriangleMesh& out_mesh_m,
                    const Face3dMeshOptions& opt) {
  out_mesh_m = TriangleMesh{};
  if (cloud_m.points.empty()) {
    std::cerr << "[Face3D] empty input cloud\n";
    return false;
  }

  face_recon::Logger::instance().init(face_recon::LogLevel::INFO, "");

  // ---- 1) 米 → 毫米，并保证每点有单位法向 ----
  face_recon::PointCloud cloud_mm;
  cloud_mm.reserve(cloud_m.points.size());
  const bool has_n = cloud_m.normals.size() == cloud_m.points.size();
  for (size_t i = 0; i < cloud_m.points.size(); ++i) {
    const Eigen::Vector3f& p = cloud_m.points[i];
    face_recon::Point3D q;
    q.pos = p.cast<double>() * opt.meters_to_mm;
    if (has_n) {
      q.normal = cloud_m.normals[i].cast<double>();
      // squaredNorm = |n|²；够长才 normalize，避免零向量除零
      if (q.normal.squaredNorm() > 1e-12) {
        q.normal.normalize();
        q.has_normal = true;
      }
    }
    if (!q.has_normal) {
      q.normal = Eigen::Vector3d(0, 0, 1);  // 缺法向时占位，泊松需要方向
      q.has_normal = true;
    }
    cloud_mm.push_back(q);
  }

  // ---- 2) 体素融合：同格点合并，得到各向同性单层点云 ----
  face_recon::VoxelFusionOptions vf;
  vf.voxel_size = opt.voxel_size_mm;
  vf.average_normals = true;
  vf.min_points_per_voxel = 1;
  face_recon::PointCloud fused =
      face_recon::VoxelFusion::fusePointClouds({cloud_mm}, vf);
  fused.autoFixNormalsOutward();
  std::cout << "[Face3D] fused points=" << fused.size()
            << " (voxel=" << opt.voxel_size_mm << " mm)\n";

  // ---- 3) Screened Poisson 隐式场重建 ----
  // TODO(回顾): depth/scale/trim 调大调小的观感与「现象→先动谁」
  //   → docs/architecture-meshing.md §4.1～§4.2
  //   → docs/config-reference.md §6「泊松参数直观效果」
  //   → 桌面锯齿案例 docs/case-tsdf-meshing-fix.md（勿只靠加 depth）
  face_recon::PoissonOptions po;
  po.depth = opt.poisson_depth;          // TODO: 八叉树深度 ↔ 网细/锯齿密
  po.scale = opt.poisson_scale;          // TODO: 包围盒外扩 ↔ 边缘裁切
  po.trim_threshold = opt.trim_threshold; // TODO: 置信裁剪 ↔ 粘连桥 / 破洞


  face_recon::HalfEdgeMesh raw;
  if (!face_recon::PoissonRecon::reconstruct(fused, raw, po)) {
    std::cerr << "[Face3D] Poisson reconstruct failed\n";
    return false;
  }
  std::cout << "[Face3D] poisson verts=" << raw.vertexCount()
            << " faces=" << raw.faceCount() << "\n";

  // ---- 4) 可选孔洞修补（小周长边界）----
  face_recon::HalfEdgeMesh repaired;
  const face_recon::HalfEdgeMesh* mesh_ptr = &raw;
  if (opt.repair_holes) {
    face_recon::HoleRepairOptions hr;
    hr.max_hole_perimeter = opt.max_hole_perimeter_mm;
    auto report = face_recon::MeshHoleRepair::repairHoles(raw, repaired, hr);
    std::cout << "[Face3D] holes_repaired=" << report.holes_repaired
              << " faces_added=" << report.faces_added << "\n";
    mesh_ptr = &repaired;
  }

  // ---- 5) 导出三角网并毫米 → 米；在米制下重算法向 ----
  std::vector<Eigen::Vector3d> verts;
  std::vector<Eigen::Vector3i> tris;
  mesh_ptr->exportTriangles(verts, tris);

  out_mesh_m.vertices.reserve(verts.size());
  out_mesh_m.triangles.reserve(tris.size());
  out_mesh_m.normals.reserve(verts.size());
  const double inv = 1.0 / opt.meters_to_mm;
  for (const auto& v : verts) {
    out_mesh_m.vertices.emplace_back((v * inv).cast<float>());
  }
  for (const auto& t : tris) {
    out_mesh_m.triangles.emplace_back(t.x(), t.y(), t.z());
  }
  out_mesh_m.normals.assign(out_mesh_m.vertices.size(), Eigen::Vector3f::Zero());
  for (const auto& t : out_mesh_m.triangles) {
    const Eigen::Vector3f& a = out_mesh_m.vertices[t.x()];
    const Eigen::Vector3f& b = out_mesh_m.vertices[t.y()];
    const Eigen::Vector3f& c = out_mesh_m.vertices[t.z()];
    Eigen::Vector3f n = (b - a).cross(c - a);
    out_mesh_m.normals[t.x()] += n;
    out_mesh_m.normals[t.y()] += n;
    out_mesh_m.normals[t.z()] += n;
  }
  for (auto& n : out_mesh_m.normals) {
    // 面累加后单位化；退化顶点用法向占位
    if (n.squaredNorm() > 1e-12f) n.normalize();
    else n = Eigen::Vector3f(0, 0, 1);
  }

  std::cout << "[Face3D] output mesh verts=" << out_mesh_m.vertices.size()
            << " tris=" << out_mesh_m.triangles.size() << " (meters)\n";
  return !out_mesh_m.vertices.empty() && !out_mesh_m.triangles.empty();
}

}  // namespace tsdf_recon
