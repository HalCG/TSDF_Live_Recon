// =============================================================================
// Surface Nets 等值面（导出符号名仍为 MarchingCubes）
//
// 两遍：
//   1) 每个跨越零交叉的 cell → 边上零点平均，得一个顶点
//   2) 每条 primal 变号边 → 环绕 4 个 cell 顶点拼四边形（拆成两三角）
//
// 关键：边两端 weight 都 ≥ min_weight，适配部分观测体积。
// =============================================================================

#include "tsdf_recon/marching_cubes.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace tsdf_recon {
namespace {

// 过滤 NaN / Inf / 爆炸坐标，避免坏点污染导出。
inline bool FiniteVec(const Eigen::Vector3f& p) {
  return std::isfinite(p.x()) && std::isfinite(p.y()) && std::isfinite(p.z()) &&
         std::abs(p.x()) < 1e3f && std::abs(p.y()) < 1e3f && std::abs(p.z()) < 1e3f;
}

// 立方体 12 条边：每条边由两个角点编号构成（角点定义见 kCorner）。
constexpr int kEdgeCorners[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},  // 底面 z
    {4, 5}, {5, 6}, {6, 7}, {7, 4},  // 顶面 z
    {0, 4}, {1, 5}, {2, 6}, {3, 7},  // 竖边
};

// 立方体 8 个角相对 cell 下标 (x,y,z) 的偏移。
// 角序与常见 MC 文献一致，便于对照。
constexpr int kCorner[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

}  // namespace

TriangleMesh MarchingCubes(
    const std::vector<float>& tsdf,
    const std::vector<float>& weight,
    int dim_x, int dim_y, int dim_z,
    const Eigen::Vector3f& origin,
    float voxel_length,
    float min_weight) {
  // cell 数量：相邻 8 个采样点围成一个 cell，故各维减 1。
  const int nx = dim_x - 1;
  const int ny = dim_y - 1;
  const int nz = dim_z - 1;
  if (nx <= 0 || ny <= 0 || nz <= 0 || voxel_length <= 0.f) {
    std::cerr << "[MC] bad dims/voxel\n";
    return {};
  }

  // 三维下标 → 线性下标（与 TsdfFusion::Index 一致）。
  auto lin = [&](int x, int y, int z) -> int {
    return (z * dim_y + y) * dim_x + x;
  };
  // 体素中心世界坐标（米）。用分量写法，避免 Eigen 表达式歧义。
  auto world = [&](int x, int y, int z) -> Eigen::Vector3f {
    return Eigen::Vector3f(origin.x() + (static_cast<float>(x) + 0.5f) * voxel_length,
                           origin.y() + (static_cast<float>(y) + 0.5f) * voxel_length,
                           origin.z() + (static_cast<float>(z) + 0.5f) * voxel_length);
  };

  // cell_vert[i] = 该 cell 对应网格顶点下标；-1 表示该 cell 无表面。
  std::vector<int> cell_vert(static_cast<size_t>(nx) * static_cast<size_t>(ny) *
                                 static_cast<size_t>(nz),
                             -1);
  auto cell_i = [&](int x, int y, int z) -> int {
    return (z * ny + y) * nx + x;
  };

  TriangleMesh mesh;
  mesh.vertices.reserve(80000);
  mesh.triangles.reserve(160000);

  int crossing_edges = 0;   // 统计：有多少条 cell 边发生零交叉（诊断用）
  int cells_with_vert = 0;  // 统计：多少 cell 生成了顶点

  // -------------------------------------------------------------------------
  // 第一遍：每个跨越等值面的 cell 放置一个顶点
  //   - 遍历 cell 的 12 条边
  //   - 仅当两端 weight 足够且 tsdf 变号时，线性插值零点
  //   - 顶点取该 cell 上所有零点的平均（Surface Nets）
  // -------------------------------------------------------------------------
  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        Eigen::Vector3f sum(0, 0, 0);
        int count = 0;
        for (int e = 0; e < 12; ++e) {
          const int* a = kCorner[kEdgeCorners[e][0]];
          const int* b = kCorner[kEdgeCorners[e][1]];
          const int x0 = x + a[0], y0 = y + a[1], z0 = z + a[2];
          const int x1 = x + b[0], y1 = y + b[1], z1 = z + b[2];
          const int i0 = lin(x0, y0, z0);
          const int i1 = lin(x1, y1, z1);

          // 关键：部分观测体积必须两端都有权重，否则会在扫描前沿拉出「墙」。
          if (weight[i0] < min_weight || weight[i1] < min_weight) continue;

          const float v0 = tsdf[i0];
          const float v1 = tsdf[i1];
          if ((v0 < 0.f) == (v1 < 0.f)) continue;  // 同号：无零交叉

          // 插值参数 t，使 (1-t)*v0 + t*v1 = 0  ⇒  t = -v0/(v1-v0)
          float t = 0.5f;
          const float denom = v1 - v0;
          if (std::abs(denom) > 1e-8f) {
            t = std::max(0.f, std::min(1.f, -v0 / denom));
          }
          const Eigen::Vector3f p0 = world(x0, y0, z0);
          const Eigen::Vector3f p1 = world(x1, y1, z1);
          sum += p0 + t * (p1 - p0);
          ++count;
          ++crossing_edges;
        }
        if (count == 0) continue;
        const Eigen::Vector3f p = sum / static_cast<float>(count);
        if (!FiniteVec(p)) continue;
        cell_vert[static_cast<size_t>(cell_i(x, y, z))] =
            static_cast<int>(mesh.vertices.size());
        mesh.vertices.push_back(p);
        ++cells_with_vert;
      }
    }
  }

  // 将四边形拆成两个三角；flip 用于统一法向朝向。
  auto add_quad = [&](int v0, int v1, int v2, int v3, bool flip) {
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) return;
    if (!flip) {
      mesh.triangles.emplace_back(v0, v1, v2);
      mesh.triangles.emplace_back(v0, v2, v3);
    } else {
      mesh.triangles.emplace_back(v0, v2, v1);
      mesh.triangles.emplace_back(v0, v3, v2);
    }
  };

  // -------------------------------------------------------------------------
  // 第二遍：对每条「有零交叉」的体素网格边，用环绕它的 4 个 cell 顶点拼 dual 四边形
  //
  //   体素网格边（primal edge）两端点变号 ⇒ 表面穿过该边
  //   共享该边的最多 4 个 cell 若都有顶点，则这 4 点构成表面上一片面元
  // -------------------------------------------------------------------------
  auto emit_edge_quad = [&](int x0, int y0, int z0, int x1, int y1, int z1) {
    const int i0 = lin(x0, y0, z0);
    const int i1 = lin(x1, y1, z1);
    if (weight[i0] < min_weight || weight[i1] < min_weight) return;
    const float v0 = tsdf[i0];
    const float v1 = tsdf[i1];
    if ((v0 < 0.f) == (v1 < 0.f)) return;

    // 边沿哪个轴：决定环绕 4 个 cell 的下标排布。
    const int ax = (x0 != x1) ? 0 : (y0 != y1) ? 1 : 2;
    const int ex = std::min(x0, x1);
    const int ey = std::min(y0, y1);
    const int ez = std::min(z0, z1);

    // c[0..3]：环绕 primal 边的 4 个 cell 的「下角」坐标（cell 索引空间）。
    int c[4][3];
    if (ax == 0) {
      // 沿 +X 的边：cell 在该边的 -Y/-Z 组合上
      c[0][0] = ex;
      c[0][1] = ey - 1;
      c[0][2] = ez - 1;
      c[1][0] = ex;
      c[1][1] = ey;
      c[1][2] = ez - 1;
      c[2][0] = ex;
      c[2][1] = ey;
      c[2][2] = ez;
      c[3][0] = ex;
      c[3][1] = ey - 1;
      c[3][2] = ez;
    } else if (ax == 1) {
      c[0][0] = ex - 1;
      c[0][1] = ey;
      c[0][2] = ez - 1;
      c[1][0] = ex;
      c[1][1] = ey;
      c[1][2] = ez - 1;
      c[2][0] = ex;
      c[2][1] = ey;
      c[2][2] = ez;
      c[3][0] = ex - 1;
      c[3][1] = ey;
      c[3][2] = ez;
    } else {
      c[0][0] = ex - 1;
      c[0][1] = ey - 1;
      c[0][2] = ez;
      c[1][0] = ex;
      c[1][1] = ey - 1;
      c[1][2] = ez;
      c[2][0] = ex;
      c[2][1] = ey;
      c[2][2] = ez;
      c[3][0] = ex - 1;
      c[3][1] = ey;
      c[3][2] = ez;
    }

    int vids[4];
    for (int i = 0; i < 4; ++i) {
      const int cx = c[i][0], cy = c[i][1], cz = c[i][2];
      // 体积边界上不足 4 个 cell 时跳过（开放边界，不强行封口）。
      if (cx < 0 || cy < 0 || cz < 0 || cx >= nx || cy >= ny || cz >= nz) return;
      vids[i] = cell_vert[static_cast<size_t>(cell_i(cx, cy, cz))];
      if (vids[i] < 0) return;
    }

    // 法向应指向自由空间（+TSDF）。用三角叉积与「朝外」边方向比较，必要时 flip。
    const Eigen::Vector3f& pa = mesh.vertices[vids[0]];
    const Eigen::Vector3f& pb = mesh.vertices[vids[1]];
    const Eigen::Vector3f& pc = mesh.vertices[vids[2]];
    const Eigen::Vector3f n = (pb - pa).cross(pc - pa);
    const Eigen::Vector3f out_dir = (v1 > v0) ? (world(x1, y1, z1) - world(x0, y0, z0))
                                              : (world(x0, y0, z0) - world(x1, y1, z1));
    add_quad(vids[0], vids[1], vids[2], vids[3], n.dot(out_dir) < 0.f);
  };

  // 遍历体素网格全部 primal 边（三条轴方向）。
  for (int z = 0; z < dim_z; ++z) {
    for (int y = 0; y < dim_y; ++y) {
      for (int x = 0; x < dim_x - 1; ++x) emit_edge_quad(x, y, z, x + 1, y, z);
    }
  }
  for (int z = 0; z < dim_z; ++z) {
    for (int y = 0; y < dim_y - 1; ++y) {
      for (int x = 0; x < dim_x; ++x) emit_edge_quad(x, y, z, x, y + 1, z);
    }
  }
  for (int z = 0; z < dim_z - 1; ++z) {
    for (int y = 0; y < dim_y; ++y) {
      for (int x = 0; x < dim_x; ++x) emit_edge_quad(x, y, z, x, y, z + 1);
    }
  }

  std::cout << "[MC/SurfaceNets] verts=" << mesh.vertices.size()
            << " tris=" << mesh.triangles.size()
            << " cells=" << cells_with_vert
            << " crossings=" << crossing_edges << "\n";
  return mesh;
}

}  // namespace tsdf_recon
