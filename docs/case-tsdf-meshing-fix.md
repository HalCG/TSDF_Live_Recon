# 案例：TSDF 构网「桌面锯齿碎面 / mesh 坨在一起」

> 日期：2026-12-18  
> 症状：MeshLab 里物体（如凸起块）还算干净，桌面却成高对比锯齿碎面；早前 Poisson 结果还曾「三角过大、整体糊成一团」。  
> 结论：**TSDF 体积上应优先用 Surface Nets / MC 抽等值面；Poisson 适合定向点云，不适合直接当 TSDF 的默认构网。**  
> 架构与关键代码索引：[architecture-meshing.md](architecture-meshing.md)（§4 含泊松参数直观效果）  
> 配置字段：[config-reference.md](config-reference.md) §6

---

## 1. 现象

| 阶段 | 表现 |
|------|------|
| 错误 MC（face-based） | `verts≈0` 或几何塌缩；几乎构不出正确三角 |
| Face3D Poisson（depth=8, voxel=2mm） | 顶点数不少，但桌面过平滑/粘连，三角偏大，「坨」成一团 |
| Poisson 调细（depth=10, voxel=0.8mm） | 约 24 万顶点，细节更多，**桌面仍呈条纹锯齿碎面** |
| 修复后 Surface Nets | 约 2.3 万顶点 / 4.4 万三角，包围盒正常，平面干净 |

典型误导：看到「三角太大」就只加 `poisson_depth`，结果更密了，**平面噪声也被放大**，观感更差。

---

## 2. 根因（两层）

### 2.1 算法选型错误（主因）

流水线是：

```text
深度帧 → TSDF 融合（带 weight）→ 构网
```

- **Screened Poisson**：吃的是「带法向的点云」，会做隐式光滑拟合。  
  - 薄桌面 + 深度噪声 → 法向抖动 → 平面出现条纹/锯齿。  
  - 物体间隙会被隐式场「填桥」，看起来像坨在一起。
- **TSDF 等值面抽取（MC / Surface Nets）**：直接跟 `tsdf=0`，平面更贴体数据，不会二次过拟合。

因此：**已有可靠 TSDF 时，默认构网应走等值面，而不是再 Poisson 一遍。**

Poisson 仍保留为可选（`mesh_backend: "poisson"`），适合「只有定向点云、没有 TSDF」的路径（如 Face3DReconEngine 人脸流程）。

### 2.2 错误的 Marching Cubes 实现（次因）

曾用「逐面片、要求 3～4 个交点才出三角」的 face-based 方案，且常要求 **cell 八个角 weight 都够**：

1. 等值面穿过一个格子面时，多数情况只有 **2 个边交点** → 被跳过 → 面大量缺失。  
2. TSDF 截断带外 `weight=0`，表面附近几乎没有「八角全观测」的 cell → 整网为空。

这与 KinectFusion 类实现的经验一致：**部分 weight 的体积不能用「八角全满」硬门槛。**

---

## 3. 修复做法

### 3.1 默认改回 TSDF 等值面：Surface Nets

文件：`src/marching_cubes.cpp`（接口名仍叫 `MarchingCubes`，实现为 Surface Nets）

要点：

1. **只在两端都有 weight 的边上** 找 `tsdf` 变号，插值零点。  
2. 每个有交点的 cell 放 **一个** 顶点（交点平均）。  
3. 每条有变号的 primal 边，用环绕它的 **4 个 cell 顶点** 拼 dual 四边形（2 三角）。  
4. 用 TSDF 符号决定绕序，使法向大致朝向自由空间（+TSDF）。  
5. `min_weight` 用 `0.5` 量级，不要强制八角全满。

配置：

```json
"post": {
  "mesh_backend": "marching_cubes"
}
```

### 3.2 合成场景小优化（辅助）

- 桌面加厚（半高约 12mm），减轻薄板顶底 TSDF 对打。  
- `depth_noise_sigma` 略降（如 `0.0012 → 0.0006`），减少平面噪声源。

### 3.3 Poisson 若仍要用，记住旋钮含义

| 参数 | 作用 | 备注 |
|------|------|------|
| `poisson_depth` | 越大三角越细 | 噪声平面也会更碎 |
| `poisson_voxel_mm` | 融合抽稀（mm） | 过小保留噪声 |
| `poisson_trim` | 裁低置信度「桥」 | 可减轻粘连，治不好平面锯齿 |

定向点采样应尽量在 **等值边零点** 上，而不是厚壳体素中心，否则 Poisson 更容易糊。

---

## 4. 排查清单（可复用）

构网异常时按顺序查：

1. **TSDF 是否健康**  
   - 有足够 `weight>0` 体素；存在 `tsdf<0` 与 `tsdf>0`（否则无零交叉）。  
2. **看的是哪种 backend**  
   - `marching_cubes` vs `poisson`；先确认配置真的生效（嵌套 JSON 解析勿匹配到字符串值里的同名词）。  
3. **MC 空网**  
   - 是否要求八角 weight？面片算法是否在「仅 2 交点」时丢面？  
4. **Poisson 平面烂、物体还行**  
   - 高度可疑是过拟合噪声平面 → 改等值面，而不是只加 depth。  
5. **导出后 verts 同点 / tris=0**  
   - 查插值与 `world(i,j,k)`；PostProcess 会丢掉退化三角，留下重合顶点。

---

## 5. 经验一句话

> **数据是什么结构，就用匹配的重建器。**  
> TSDF → 等值面（Surface Nets/MC）；定向点云 → Poisson。  
> 用错一层，参数怎么调都像在「越调越碎」或「越调越坨」。

---

## 6. 相关代码与配置

完整模块表与算法步骤见 [architecture-meshing.md](architecture-meshing.md)。

- `src/marching_cubes.cpp` — Surface Nets（中文注释）  
- `src/tsdf_fusion.cpp` — 融合 + `ExtractTriangleMesh` / `ExtractOrientedPointCloud`  
- `src/face3d_mesher.cpp` — Face3D Poisson 可选路径  
- `src/scan_app.cpp` — `mesh_backend` 分支  
- `configs/live_scan.json` — 默认 `marching_cubes`（Surface Nets）
