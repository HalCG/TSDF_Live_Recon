# 配置字段说明书

> **权威说明**：`configs/live_scan.json` 与 `include/tsdf_recon/config.hpp` 的对照手册。  
> 路径：磁盘 RGB-D → `playback_fps` → 位姿（默认真值）→ TSDF → 终稿无色 PLY。  
> 加载：`src/config.cpp`（支持 `//` 行注释）。概念：[tsdf-concepts-notes.md](tsdf-concepts-notes.md)。

---

## 0. 流水线与配置块

```text
JSON
  ├─ dataset_dir / pose_source / playback_fps / view_mode / window_*
  ├─ intrinsics          （可被数据集 meta 覆盖）
  ├─ fusion.*            （体积、预览点、边扫构网间隔）
  ├─ slam.*              （仅 pose_source=slam；估位姿方案另定）
  └─ post.*              （终稿构网与导出）
```

| 阶段 | 主要配置 | 代码 |
|------|----------|------|
| 读配置 | 全文 | `LoadConfigFromJsonFile` |
| 取帧 | `dataset_dir` | `Dataset` |
| 节拍 | `playback_fps` | `scan_app` worker `sleep_until` |
| 位姿 | `pose_source` | `FixedPoseProvider` / `SlamPoseProvider` |
| 融合 | `fusion`, 内参 | `TsdfFusion::Integrate` |
| 橙点预览 | `fusion.preview_every_n` | `ExtractPointCloud` |
| 边扫粗网（方案 A） | `fusion.preview_mesh_every_n` | live/bench 常用 `6`；`0` 关闭 |
| 终稿 | `post` | `ExtractTriangleMesh(1)` + `PostProcessMesh` |

**单位**：几何与位姿为**米**；米深 = 深度图原始值 / `fusion.depth_scale`（或 meta 覆盖值）。

**预设**：仅 `configs/live_scan.json`。

---

## 1. 顶层字段（`AppConfig`）

### `pose_source`（字符串，默认 `dataset`）

| 取值 | 含义 |
|------|------|
| `dataset` | 读 `poses.txt` 真值 `camera_to_world`（对照用） |
| `slam` | 帧间 ICP + 质量门控；仅合格帧融合并成为后续参考 |

### `dataset_dir`（字符串，必填）

RGB-D 序列根目录。缺省或空字符串 → 加载报错。

副作用：用数据集 `meta` / `intrinsics.json` **覆盖** `fusion.depth_scale`、`fusion.depth_trunc` 与内参。

`pose_source=dataset` 时 **必须**有覆盖全部深度帧的 `poses.txt`。

### `playback_fps`（数，默认 `10`）

模拟相机出帧率（Hz）。`>0`：worker 按周期 `sleep_until` 再取下一帧。`0`：尽快处理；可配合 `scan_frame_delay_sec`。

### `scan_frame_delay_sec`（数，默认 `0`）

仅 `playback_fps==0` 时：每帧处理完后再睡这么久。

### `view_mode`（字符串）

`follow` | `free` — Viewer 初始跟随相机或自由轨道。

### `window_title` / `window_width` / `window_height`

GLFW 窗口。

### `intrinsics`

启动默认内参；有数据集时被 `intrinsics.json` 覆盖。融合/反投影用**深度**内参。

### 已移除

| 旧字段 | 状态 |
|--------|------|
| `pose_mode` | 勿写 `synthetic`/`dataset`；写了非 `slam` 会报错；可省略 |
| `synthetic.*` | 已移除；合成深度不再编译进应用 |
| 真值位姿融合 | 不读 `poses.txt` 写入 TSDF |

---

## 2. `fusion`（`FusionConfig`）

| 键 | 默认 | 含义 |
|----|------|------|
| `voxel_length` | `0.01` | 体素边长（米） |
| `sdf_trunc` | `0.04` | 截断距离 μ（米） |
| `depth_scale` | `1000` | 常被 meta 覆盖 |
| `depth_trunc` | `3.5` | 融合/反投影最大深度（米） |
| `preview_every_n` | `5` | 橙点预览间隔 |
| `preview_mesh_every_n` | `0` | 粗 Surface Nets 间隔；`>0` 边扫上屏（`cell_stride=2`）；卡则加大 |
| `integrate_color` | `false` | 体积存 RGB；融合点云/网格可带顶点色 |
| `volume_min_*` / `volume_max_*` | 见默认 | 世界系轴对齐体积盒（米） |

边扫粗网：对当前体积做 `cell_stride=2` 抽稀后再 Surface Nets，降低预览成本；终稿仍用 stride=1。

---

## 3. `slam`（`SlamConfig`）

仅 `pose_source=slam` 时使用。

| 键 | 含义 |
|----|------|
| `backend` | `frame_to_frame_icp`（主路径） |
| `icp_mode` | `nn_point`（3D NN + 点到点 Kabsch，默认）\| `projective_plane`（关键帧深度投影对应 + 点到平面） |
| `nn_backend` | 仅 `nn_point`：`voxel_hash` \| `brute` |
| `icp_omp` | ICP 找对应内层 OpenMP |
| `max_corr_dist` | ICP 对应点最大距离（米）；投影模式兼作深度差门控 |
| `min_correspondences` / `min_inlier_ratio` / `max_rmse` | 质量门控（`projective_plane` 下 RMSE 为点到平面残差） |
| `max_step_trans` / `max_step_rot_deg` | 相对上一合格帧运动上限 |
| `backproject_stride` / `icp_iterations` / `max_icp_points` | 抽稀与迭代 |
| `global_ba.enabled` | `true`：扫完后相对当前 TSDF 批量 `TrackFrameToModel` 校正已接受位姿 |
| `global_ba.trigger` | 目前仅 `on_scan_end` |
| `global_ba.reintegrate_tsdf` | 校正后清空体积并按新位姿重融 |
| `global_ba.out_mesh_before` / `out_mesh_after` | 精炼前后网格路径（enabled 时强制导出） |
| `global_ba.out_perf` | 精炼性能与网格规模对照文件 |

---

## 4. `post`（`PostProcessConfig`）

| 键 | 含义 |
|----|------|
| `mesh_backend` | `marching_cubes`（Surface Nets）或 `poisson`（需 Face3D） |
| `out_mesh` / `out_preview_cloud` | 导出路径 |
| `remove_degenerate` / `compute_normals` / `simplify` | 后处理 |
| `poisson_*` | 仅 `mesh_backend=poisson` |

终稿**不写顶点色**。

---

## 5. 数据与标定预留

目录约定见 [README.md](../README.md)。`calib.json` 由 `scripts/convert_bundlefusion_to_dataset.py` 从 BundleFusion `info.txt` 写出：

- `depth_intrinsics` / `color_intrinsics`
- `depth_T_color`（4×4，点从深度相机变到彩色相机）

应用本版**不消费** `calib.json`；彩色仅进 `FramePacket.color`，不进融合/构网。

---

## 6. 调参顺序（本路径）

1. 确认 `dataset_dir` 有深度、内参、`depth_scale` 正确。  
2. 调 `volume_*` 包住场景；`depth_trunc` 去掉远飞点。  
3. `voxel_length` / `sdf_trunc`（μ≈4×voxel）。  
4. `playback_fps` 与 `preview_mesh_every_n`（预览太卡就加大间隔）。  
5. ICP 糊 → 知悉当前前端弱；勿先怪构网。

---

## 7. 字段 → 代码落点

| 配置 | 结构体 / 用法 |
|------|----------------|
| `dataset_dir` | `AppConfig` → `Dataset` |
| `playback_fps` | `scan_app.cpp` 节拍 |
| `fusion.preview_mesh_every_n` | `scan_app` → `ExtractTriangleMesh(2)` |
| `slam` | `SlamPoseProvider` |
| `post` | `PostProcessMesh` / 导出 |
