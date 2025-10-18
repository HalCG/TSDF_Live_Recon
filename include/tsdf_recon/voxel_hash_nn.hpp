#pragma once

// 固定半径最近邻：目标点云建体素哈希，查询扫邻域格。
// 用于帧间 ICP，替代 O(N·M) 暴力扫；cell ≈ max_corr 时每查询 3×3×3 桶。

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace tsdf_recon {

class VoxelHashNN {
 public:
  void Build(const std::vector<Eigen::Vector3f>& points, float cell_size) {
    points_ = &points;
    buckets_.clear();
    cell_ = std::max(cell_size, 1e-6f);
    inv_cell_ = 1.f / cell_;
    buckets_.reserve(points.size() * 2 + 16);
    for (int i = 0; i < static_cast<int>(points.size()); ++i) {
      buckets_[KeyOf(points[static_cast<size_t>(i)])].push_back(i);
    }
  }

  // 在 max_dist2 内找最近点；无命中返回 false（best_d2 保持传入上界语义由调用方处理）
  bool Nearest(const Eigen::Vector3f& q, float max_dist2, Eigen::Vector3f& best_pt,
               float& best_d2) const {
    if (!points_ || points_->empty() || buckets_.empty()) return false;

    const int cx = FloorCoord(q.x());
    const int cy = FloorCoord(q.y());
    const int cz = FloorCoord(q.z());

    float best = max_dist2;
    int best_i = -1;

    // cell_size >= radius 时 3×3×3 覆盖半径球
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const Key k{cx + dx, cy + dy, cz + dz};
          const auto it = buckets_.find(k);
          if (it == buckets_.end()) continue;
          for (int idx : it->second) {
            const Eigen::Vector3f& p = (*points_)[static_cast<size_t>(idx)];
            const float d2 = (p - q).squaredNorm();
            if (d2 < best) {
              best = d2;
              best_i = idx;
            }
          }
        }
      }
    }

    if (best_i < 0) return false;
    best_pt = (*points_)[static_cast<size_t>(best_i)];
    best_d2 = best;
    return true;
  }

 private:
  struct Key {
    int x = 0;
    int y = 0;
    int z = 0;
    bool operator==(const Key& o) const {
      return x == o.x && y == o.y && z == o.z;
    }
  };

  struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept {
      // 整数坐标混合，避免简单异或碰撞
      std::uint64_t h = static_cast<std::uint32_t>(k.x) * 73856093u;
      h ^= static_cast<std::uint32_t>(k.y) * 19349663u;
      h ^= static_cast<std::uint32_t>(k.z) * 83492791u;
      return static_cast<std::size_t>(h);
    }
  };

  int FloorCoord(float v) const {
    return static_cast<int>(std::floor(v * inv_cell_));
  }

  Key KeyOf(const Eigen::Vector3f& p) const {
    return Key{FloorCoord(p.x()), FloorCoord(p.y()), FloorCoord(p.z())};
  }

  const std::vector<Eigen::Vector3f>* points_ = nullptr;
  float cell_ = 0.05f;
  float inv_cell_ = 20.f;
  std::unordered_map<Key, std::vector<int>, KeyHash> buckets_;
};

}  // namespace tsdf_recon
