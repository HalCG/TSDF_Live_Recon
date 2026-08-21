# TSDF 融合与构网：架构与关键代码

本文面向后续继续改本项目的人：说明**数据怎么流、体积怎么存、两种构网怎么选、代码落在哪**。  
排障案例（桌面锯齿 / 坨在一起）见 [case-tsdf-meshing-fix.md](case-tsdf-meshing-fix.md)。

---

## 0. 单一运行路径

仅一条链路：磁盘 RGB-D（`dataset_dir`）+ `playback_fps` + ICP 位姿 + TSDF + **方案 A** 周期粗网格。  
主配置：`configs/live_scan.json`。字段说明：[config-reference.md](config-reference.md)。

推荐数据：BundleFusion（`scripts/convert_bundlefusion_to_dataset.py`）；TUM 仅作联调。

---

## 1. 总览

```text
Dataset（depth[/color]）
        │
        ▼
   SlamPoseProvider（ICP → camera_to_world）
        │
        ▼
   TsdfFusion::Integrate
        │
        ├── preview_every_n ──► 橙点
        ├── preview_mesh_every_n ──► 粗 Surface Nets → Viewer
        ▼ 扫描结束
   ┌────┴────────────────────────────┐
   │ mesh_backend                    │
   │  marching_cubes（默认）         │  poisson（可选 Face3D）
   │  ExtractTriangleMesh            │  ExtractOrientedPointCloud
   │  → Surface Nets                 │  → MeshWithFace3d
   └────┬────────────────────────────┘
        ▼
   PostProcessMesh → out/*.ply（无色）
```

| 模块 | 路径 | 职责 |
|------|------|------|
| 应用编排 | `src/scan_app.cpp` | 喂数、ICP、边扫粗网、终稿导出 |
| TSDF 体积 | `src/tsdf_fusion.cpp` | 融合、预览点、定向点、构网（含 cell_stride） |
| 等值面构网 | `src/marching_cubes.cpp` | Surface Nets（接口名 MarchingCubes） |
| Poisson 构网 | `src/face3d_mesher.cpp` | 调 Face3DReconEngine（mm） |
| 配置 | `include/tsdf_recon/config.hpp`、`configs/live_scan.json` | 扫描回放与构网参数 |
| 后处理 | `src/mesh_postprocess.cpp` | 去退化、法线、写 PLY |

单位约定：**工程对外一律米**；Face3D 内部毫米，进出时 ×1000 / ÷1000。

---

## 2. TSDF 体积

### 2.1 布局

```text
origin_ = (volume_min_x, volume_min_y, volume_min_z)
体素中心 = origin + ((ix+0.5)*vx, (iy+0.5)*vy, (iz+0.5)*vz)
Index(ix,iy,iz) = (iz * dim_y + iy) * dim_x + ix
```

- `tsdf_[i] ∈ [-1,1]`，由 `sdf / sdf_trunc` 截断得到。  
- `weight_[i]`：观测次数（上限 64）；**0 = 未观测**。  
- 初始：`tsdf=1`（自由空间假设），`weight=0`。

### 2.2 融合（`Integrate`）

对每个体素中心：

1. 用 `camera_to_world` 的逆变换到相机系；  
2. 针孔投影到深度像素；  
3. `sdf = depth_meas - pc.z()`；  
4. 若 `sdf < -sdf_trunc` 跳过（深入表面后方太深）；  
5. 加权平均写入 `tsdf_` / `weight_`。

符号：

| sdf / tsdf | 含义 |
|------------|------|
| `> 0` | 体素在表面前方（自由空间） |
| `< 0` | 体素在表面后方（物体侧） |
| `≈ 0` | 表面 |

外法向常用 **`-∇tsdf`**（梯度指向自由空间）。

### 2.3 相关代码

```cpp
// include/tsdf_recon/tsdf_fusion.hpp — 类职责与符号约定
// src/tsdf_fusion.cpp
void TsdfFusion::Integrate(...);           // 逐体素投影融合
PointCloud ExtractPointCloud(...);         // UI 预览
PointCloud ExtractOrientedPointCloud(...); // 泊松用定向点
TriangleMesh ExtractTriangleMesh(...);     // → MarchingCubes / Surface Nets
```

---

## 3. 默认构网：Surface Nets

配置：`"mesh_backend": "marching_cubes"`（默认）。

### 3.1 为什么不用「残缺 face-MC」或默认 Poisson

| 方案 | 问题 |
|------|------|
| 要求格子八角 weight 全满 | 截断带外 weight=0，表面 cell 几乎被跳过 → 空网 |
| face 上必须 ≥3 交点才出三角 | 常见只有 2 个边交点 → 面大量缺失 |
| Poisson 当 TSDF 默认 | 对噪声平面过拟合 → 桌面锯齿；间隙被糊成一团 |

Surface Nets：**只在两端都有 weight 的边上**找零交叉，适合部分观测体积。

### 3.2 算法两遍

**第一遍 — 每 cell 一个顶点**

```text
对每个 cell (x,y,z)：
  对 12 条边：
    若两端 weight≥min_weight 且 tsdf 变号：
      插值零点，累加
  若有零点：顶点 = 零点平均，记入 cell_vert[cell]
```

插值：`t = -v0 / (v1 - v0)`，使 `(1-t)*v0 + t*v1 = 0`。

**第二遍 — dual 四边形**

```text
对体素网格每条 primal 边（沿 X/Y/Z）：
  若该边两端变号且 weight 够：
    取环绕该边的 4 个 cell 顶点
    若 4 个都存在 → 输出 2 个三角
    用叉积与「朝 +TSDF」方向比较，必要时翻转绕序
```

### 3.3 调用链

```text
scan_app
  → fusion.ExtractTriangleMesh()
      → MarchingCubes(tsdf, weight, ..., min_weight=0.5)
  → PostProcessMesh
  → ExportMesh(out/recon.ply)
```

关键文件：`src/marching_cubes.cpp`（实现内有逐步中文注释）。

---

## 4. 可选构网：Face3D Poisson

配置：`"mesh_backend": "poisson"`（需编译时找到 `Face3DReconEngine`）。  
**桌面 TSDF 默认应保持 `marching_cubes`。** 本节供对照实验与读 `face3d_mesher.cpp` 时查阅。

```text
ExtractOrientedPointCloud（米，带外法向）
  → ×1000 变毫米
  → VoxelFusion（poisson_voxel_mm）     ← 抽稀点云，不是 TSDF Integrate
  → autoFixNormalsOutward               ← 法向朝外
  → Screened Poisson（depth/scale/trim）
  → 可选 MeshHoleRepair
  → ÷1000 回米 + 重算法向
```

### 4.1 参数 → 你肉眼会看到什么

对照配置字段 `post.poisson_*`（结构体见 `Face3dMeshOptions` / `PostProcessConfig`）。

| 字段 | 逻辑上做什么 | 调大时观感 | 调小时观感 | 桌面经验 |
|------|--------------|------------|------------|----------|
| `poisson_voxel_mm` | 体素格合并点，抽稀 | 点更少、表面更糊、更快 | 点更密、噪声也更密、更慢 | 约 0.5～1 mm |
| `poisson_depth` | 泊松八叉树最深层 | 三角更碎更细；平面噪声锯齿也更明显；内存/时间↑ | 三角大、细节少、像「坨」 | 约 9～10；**不要指望靠它救桌面** |
| `poisson_scale` | 重建包围盒相对点云外扩 | 盒更松，边缘少被硬裁 | 盒紧，场景边缘可能被切掉一块 | 约 1.05 |
| `poisson_trim` | 按置信度剪掉低可靠三角 | 粘连桥、飞边更少；过大→真表面破洞 | 桥和飞边更容易留下来 | 约 5 |
| `poisson_repair_holes` | 是否补小周长孔洞 | `true`：小洞可能被补上 | `false`：边界洞原样保留 | 桌面可开；补不了大洞 |

**和默认路径的关键差别（读代码时抓住这个）**

- Surface Nets：直接抽 `tsdf=0`，平面跟体积走。  
- Poisson：先变成有向点云，再**光滑拟合**一张隐式面——桌面薄层 + 深度噪声 → 条纹碎面；间隙易被「糊成桥」。  
- 所以：觉得「三角太大」就只加 `poisson_depth`，往往得到「更密的锯齿」，不是更干净的桌面。案例见 [case-tsdf-meshing-fix.md](case-tsdf-meshing-fix.md)。

### 4.2 现象 → 先动哪个旋钮（泊松路径）

| 你看到的 | 优先试 | 别先盲目做 |
|----------|--------|------------|
| 整体糊成一团、三角很大 | 略增 `depth`，或减小 `voxel_mm` | 一直加 depth 到 12+ |
| 桌面条纹/锯齿碎面 | **改回 `marching_cubes`**；或加大 `trim` 只能减粘连，治不好平面噪声本质 | 只加 depth |
| 物体之间粘连桥 | 加大 `trim` | 无限加 depth |
| 表面破很多洞 | 减小 `trim`；检查点云/法向是否过稀 | 继续加 trim |
| 场景边缘被切掉 | 加大 `scale` | 改 fusion 体积（那是 TSDF AABB，与泊松盒无关） |
| 极慢 / 内存爆 | 加大 `voxel_mm` 或减小 `depth` | — |

代码：`src/face3d_mesher.cpp`、`include/tsdf_recon/face3d_mesher.hpp`。  
字段总表：[config-reference.md](config-reference.md) §6。

---

## 5. 应用层线程模型（`scan_app`）

```text
主线程（GLFW）              Worker 线程
  Poll / Draw  ←──mutex──  GenerateFrame / Integrate
  应用 UiSnapshot            ExtractPointCloud 预览
  （不碰 TSDF）              构网 MarchingCubes / Poisson
```

- GLFW / OpenGL **仅主线程**。  
- TSDF 融合与合成深度在 **worker**；通过 `UiSnapshot` 把点云/网格拷到主线程绘制。  
- 关窗时 `cancel` 原子标志，worker 尽快退出。

构网分支仍在 worker 末尾：`mesh_backend` 为 `poisson` 时走 Face3D，否则 Surface Nets。

无头验证：`TSDF_AUTO_EXIT=1`。

---

## 6. 配置速查

**完整字段说明书（推荐）**：[config-reference.md](config-reference.md)  
（每个字段的含义、单位、默认值、贯穿哪段逻辑、调参顺序。）

与构网最相关的几项：

| 字段 | 作用 |
|------|------|
| `fusion.voxel_length` | 体素边长；越小网越密、内存↑ |
| `fusion.sdf_trunc` | 截断带宽；建议约 2～4×voxel |
| `fusion.volume_*` | 稠密 AABB，须盖住场景 |
| `post.mesh_backend` | `marching_cubes`（默认）或 `poisson` |
| `post.poisson_*` | 仅 poisson 时生效 |

想试泊松：改 `mesh_backend` 为 `"poisson"`，再调 depth/voxel/trim（桌面场景见案例文档）。

---

## 7. 阅读顺序建议

1. 本文 §1～§3（流程 + Surface Nets）  
2. `tsdf_fusion.hpp` / `tsdf_fusion.cpp`（融合与符号）  
3. `marching_cubes.cpp`（两遍算法注释）  
4. `scan_app.cpp` 构网分支  
5. [case-tsdf-meshing-fix.md](case-tsdf-meshing-fix.md)（踩坑与选型教训）  
6. 若需要：`face3d_mesher.cpp` + Face3DReconEngine 头文件  
7. 概念补强：[tsdf-concepts-notes.md](tsdf-concepts-notes.md)  
8. 配置字段：[config-reference.md](config-reference.md)  


---

## 8. 一句话原则

> **有可靠 TSDF → 抽等值面（Surface Nets）。**  
> **只有定向点云 → Poisson。**  
> 用错一层，调参只会在「更碎」和「更坨」之间摇摆。

---

## 9. 后续优化项：实时构网预览

> 状态：**已接通**（`preview_mesh_every_n>0` → worker `ExtractTriangleMesh(cell_stride=2)` 上屏；live/bench 默认 6）。  
> 背景：实时点云 + 低频粗网；扫完仍走精构网。

### 9.1 结论

**可以做「实时粗网格预览」，不适合每帧全分辨率定稿构网。**

### 9.2 量级（本仓库典型配置）

| 配置 | 体素 | 约体积素数 | 说明 |
|------|------|------------|------|
| `live_scan.json`（默认体素） | 10 mm | 视体积而定 | 边扫演示 |
| 更细体素（自改 `voxel_length`） | 2–4 mm | 显著增大 | 质量优先，构网更重 |

点云预览只采近表面，便宜；全量 Surface Nets 要扫体素邻域建面，成本高一个数量级以上。Poisson 为秒级，只适合扫完定稿。

### 9.3 方案对比

| 方案 | 可行性 | 说明 |
|------|--------|------|
| 每 N 帧粗网格预览（Surface Nets，抽稀 / 脏区） | **高** | 与现有 worker + `UiSnapshot.mesh` 契合；Viewer 已能画 mesh |
| 每帧全分辨率、质量版同级构网 | **低** | 与融合抢同一 worker；2 mm 易卡到百毫秒～秒级 |
| 实时 Poisson | **不建议** | 秒级起步，仅作扫完定稿 |

### 9.4 建议落地形态（若排期）

1. 配置项如 `preview_mesh_every_n`（例如 5～10），仅 Surface Nets。  
2. 预览用更粗有效分辨率（TSDF stride=2 构网，或独立 low-res 体积）。  
3. 仍在 **worker** 抽网，经快照交给主线程；主线程不碰 TSDF。  
4. 扫描结束仍走现有精构网（4 mm / 2 mm 定稿路径不变）。  
5. 产品形态：**实时点云 + 低频粗 mesh 预览，结束再精构网**。

### 9.5 不做的边界

- 不以「实时网格质量 = 最终 PLY」为目标。  
- 不把实时 Poisson 列入预览路径。

---

## 10. 后续优化项：边扫边出有色点云

> 状态：**已落地 A/B**：当前帧真彩反投影 + `integrate_color` 体积 RGB；Viewer/PLY 支持顶点色。  
> 网格多视角贴图仍不做；顶点色由体积色采样。

### 10.1 现状

| 显示 | 来源 | 颜色 |
|------|------|------|
| 融合点 | `ExtractPointCloud` | `integrate_color` 时顶点色，否则假色橙 |
| 当前帧 | `BackProjectDepth` | 有 `frame.color` 时真彩，否则假色青 |
| 网格 | Surface Nets / Poisson | 体积色采样顶点色；无多视角贴图 |

### 10.2 方案档位（若排期）

| 档位 | 内容 | 工作量 | 说明 |
|------|------|--------|------|
| **A. 当前帧真彩** | 反投影时带上 `frame.color`；Viewer 按顶点色画青点云 | **低** | 不影响 TSDF；合成需 `GenerateFrame(shaded_color=true)` 或平坦色 |
| **B. 融合点云真彩** | 体积存 RGB 并加权融合；`ExtractPointCloud` 带出颜色 | **中** | 兑现 `integrate_color`；内存≈再加 3 通道；多视角颜色会糊 |
| **C. 仅投影上色（不存色）** | 抽融合预览时用**当前帧** RGB 投影到着色 | **中低** | 实现快，但换视角颜色跳变，不适合当「稳定贴图」 |
| **D. 扫完网格贴图** | UV / 多视角纹理 | **高** | 超出当前「几何-only」产品范围，不列入近期 |

建议落地顺序：**先 A（边扫就能看到彩色当前帧）→ 再视需求做 B**。  
与 §9 可并行：有色点云不依赖粗 mesh 预览。

### 10.3 不做的边界

- 不以「有色点云 = 最终带纹理 mesh」为目标。  
- 默认合成路径为省算力可不生成 shaded RGB；开真彩预览时再开着色或平坦 albedo。
