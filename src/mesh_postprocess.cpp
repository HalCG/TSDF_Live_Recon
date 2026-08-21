// =============================================================================
// 网格后处理与 PLY 导出
// =============================================================================

#include "tsdf_recon/mesh_postprocess.hpp"

#include "tsdf_recon/image_io.hpp"

#include <cmath>
#include <iostream>
#include <unordered_map>
#include <vector>

namespace tsdf_recon {
namespace {

bool FiniteVec(const Eigen::Vector3f& p) {
  return std::isfinite(p.x()) && std::isfinite(p.y()) && std::isfinite(p.z()) &&
         std::abs(p.x()) < 1e3f && std::abs(p.y()) < 1e3f && std::abs(p.z()) < 1e3f;
}

}  // namespace

TriangleMesh PostProcessMesh(const TriangleMesh& input, const PostProcessConfig& cfg) {
  TriangleMesh mesh;

  // 1) 丢掉非有限 / 爆炸坐标顶点，并建立「旧下标 → 新下标」映射。
  std::vector<int> remap(input.vertices.size(), -1);
  const bool keep_color = input.colors.size() == input.vertices.size();
  mesh.vertices.reserve(input.vertices.size());
  if (keep_color) mesh.colors.reserve(input.vertices.size());
  for (size_t i = 0; i < input.vertices.size(); ++i) {
    if (!FiniteVec(input.vertices[i])) continue;
    remap[i] = static_cast<int>(mesh.vertices.size());
    mesh.vertices.push_back(input.vertices[i]);
    if (keep_color) mesh.colors.push_back(input.colors[i]);
  }

  // 2) 重写三角：跳过越界、退化（重复顶点）、近零面积三角形。
  mesh.triangles.reserve(input.triangles.size());
  for (const auto& t : input.triangles) {
    if (t.x() < 0 || t.y() < 0 || t.z() < 0) continue;
    if (t.x() >= static_cast<int>(remap.size()) ||
        t.y() >= static_cast<int>(remap.size()) ||
        t.z() >= static_cast<int>(remap.size())) {
      continue;
    }
    const int a = remap[t.x()], b = remap[t.y()], c = remap[t.z()];
    if (a < 0 || b < 0 || c < 0 || a == b || b == c || a == c) continue;
    const Eigen::Vector3f& pa = mesh.vertices[a];
    const Eigen::Vector3f& pb = mesh.vertices[b];
    const Eigen::Vector3f& pc = mesh.vertices[c];
    if ((pb - pa).cross(pc - pa).squaredNorm() < 1e-16f) continue;
    mesh.triangles.emplace_back(a, b, c);
  }

  // 3) 可选：按面叉积累加到顶点再归一化，得到顶点法向。
  if (cfg.compute_normals) {
    mesh.normals.assign(mesh.vertices.size(), Eigen::Vector3f::Zero());
    for (const auto& t : mesh.triangles) {
      const Eigen::Vector3f& a = mesh.vertices[t.x()];
      const Eigen::Vector3f& b = mesh.vertices[t.y()];
      const Eigen::Vector3f& c = mesh.vertices[t.z()];
      Eigen::Vector3f n = (b - a).cross(c - a);
      mesh.normals[t.x()] += n;
      mesh.normals[t.y()] += n;
      mesh.normals[t.z()] += n;
    }
    for (auto& n : mesh.normals) {
      if (n.squaredNorm() > 1e-12f) n.normalize();
      else n = Eigen::Vector3f(0, 0, 1);
    }
  }

  // 打印包围盒，便于发现单位错乱（例如毫米当米）或空网。
  Eigen::Vector3f bmin(1e9f, 1e9f, 1e9f), bmax(-1e9f, -1e9f, -1e9f);
  for (const auto& v : mesh.vertices) {
    bmin = bmin.cwiseMin(v);
    bmax = bmax.cwiseMax(v);
  }
  std::cout << "[PostProcess] vertices=" << mesh.vertices.size()
            << " triangles=" << mesh.triangles.size()
            << " bbox=[" << bmin.transpose() << "]..[" << bmax.transpose() << "]"
            << (mesh.colors.size() == mesh.vertices.size() ? " (with vertex color)\n"
                                                           : " (geometry only)\n");
  return mesh;
}

bool ExportMesh(const TriangleMesh& mesh, const std::string& path) {
  if (mesh.vertices.empty()) {
    std::cerr << "[Export] refuse empty mesh: " << path << "\n";
    return false;
  }
  const bool ok = SaveMeshPly(path, mesh);
  if (ok) std::cout << "[Export] mesh -> " << path << "\n";
  return ok;
}

bool ExportPointCloud(const PointCloud& cloud, const std::string& path) {
  const bool ok = SavePointCloudPly(path, cloud);
  if (ok) std::cout << "[Export] cloud -> " << path << "\n";
  return ok;
}

}  // namespace tsdf_recon
