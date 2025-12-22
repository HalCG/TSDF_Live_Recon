# TSDF_Live_Recon

自研 **TSDF 边扫边建图**（C++）：**磁盘 RGB-D** 按 `playback_fps` 定时喂入 → **位姿**（帧间 ICP / 或 `poses.txt`）→ **TSDF 融合** → 扫完上屏或导出**无色**三角网。

默认构建不链接 Open3D（`third_party/Open3D` 仅可选对照）。

边扫粗构网默认关闭（易卡）。彩图与 RGB-D 外参仅预留，本版不上色。

---

## 1. 流水线

```text
Disk RGB-D + calib ──► playback_fps ──► ICP pose ──► TSDF Integrate
                                                         │
                              ┌── preview_mesh_every_n ──┤
                              ▼                          ▼
                     Coarse Surface Nets          Final mesh (end)
                              │                          │
                              └────── Viewer mesh ───────┘
```

| 阶段 | 说明 |
|------|------|
| 喂数 | `dataset_dir` 读 `depth/`（及可选 `color/`） |
| 位姿 | `pose_source=dataset` 真值；`slam` 为预留估位姿入口 |
| 边扫构网（方案 A） | `preview_mesh_every_n`，默认关 |
| 终稿 | Surface Nets（或可选 Poisson）+ 后处理 → PLY，无顶点色 |

### 明确不做（本版）

- 方案 B（射线投射预览面）
- 网格/体积真彩、`integrate_color` 存色
- 完整位姿图 BA（`global_ba` 为占位）
- 真机 SDK 直连（磁盘序列 + `playback_fps` 模拟相机）
- 合成深度相机 / 真值位姿回放入口

---

## 2. 数据约定

几何单位：**米**。深度图常用毫米 `uint16`，米深 = 原始值 / `depth_scale`。

```text
dataset/
  color/00000.jpg          # 可选；本版加载但不参与融合/构网
  depth/00000.png          # 必填
  intrinsics.json          # 深度内参（融合用）
  meta.json                # depth_scale, depth_trunc, …
  calib.json               # 预留：depth/color 内参 + depth_T_color
  poses.txt                # 可选对照；融合不读
```

`calib.json` 示例字段（由 BundleFusion 转换脚本写出）：

```json
{
  "depth_intrinsics": { "width": 640, "height": 480, "fx": …, "fy": …, "cx": …, "cy": … },
  "color_intrinsics": { "width": 640, "height": 480, "fx": …, "fy": …, "cx": …, "cy": … },
  "depth_T_color": [[…], […], […], […]],
  "consume_in_app": false
}
```

---

## 3. 推荐公开数据（结构光 + 彩图 + 标定）

| 数据集 | 说明 |
|--------|------|
| **[BundleFusion](https://graphics.stanford.edu/projects/bundlefusion/)** | Structure.io + iPad 彩相机；`info.txt` 含内外参；单序列约 0.5–1.1GB。**首选** |
| **[Skoltech3D](https://skoltech3d.appliedai.tech/)** | 工业 RGB + RangeVision 结构光深度 + 标定；本仓库用 `pink_guitar` 等。来源与 zip 清单见 [data/sk3d_raw/SOURCE.md](data/sk3d_raw/SOURCE.md) |
| TUM fr1_xyz | Kinect 类 RGB-D，**非**结构光；可作「真深度 + 定时喂 + SLAM」联调 |

### BundleFusion → 本仓库

下载并解压某序列（如 `office0`）后：

```powershell
& "C:\Users\lee\Downloads\pyvtk\python.exe" scripts\convert_bundlefusion_to_dataset.py `
  --bf-root path\to\office0 `
  --out data\bundlefusion\office0_clip `
  --max-frames 150 --stride 2
```

默认配置 `configs/live_scan.json` 的 `dataset_dir` 指向 `data/sk3d/pink_guitar`（由 SK3D 转换）。

### Skoltech3D → 本仓库

原始包下载与文件名见 [data/sk3d_raw/SOURCE.md](data/sk3d_raw/SOURCE.md)。放到 `data/sk3d_raw/` 后：

```powershell
& "C:\Users\lee\Downloads\pyvtk\python.exe" scripts\convert_sk3d_to_dataset.py `
  --raw-dir data\sk3d_raw `
  --sk3d-root data\sk3d_raw\extracted `
  --scene pink_guitar `
  --out data\sk3d\pink_guitar `
  --max-frames 100 --stride 1 --scale 0.25
```

### TUM 联调（可选）

```powershell
powershell -ExecutionPolicy Bypass -File scripts/fetch_tum_fr1_xyz.ps1
# 把 live_scan.json 里 dataset_dir 改成 data/tum/fr1_xyz 即可
```

---

## 4. 配置与运行

权威字段说明：[docs/config-reference.md](docs/config-reference.md)

主配置仅保留：

```text
configs/live_scan.json
```

关键字段：

| 字段 | 含义 |
|------|------|
| `dataset_dir` | 必填，RGB-D 根目录 |
| `pose_source` | `dataset`（真值，默认）或 `slam`（估位姿预留） |
| `playback_fps` | 模拟相机帧率（Hz）；`0` 则尽快处理 |
| `fusion.preview_every_n` | 橙点预览间隔 |
| `fusion.preview_mesh_every_n` | 方案 A；默认 `0` |
| `post.out_mesh` | 终稿 PLY 路径 |

### 构建（w64devkit）

```powershell
.\scripts\build.ps1
.\build-mingw\tsdf_scan_app.exe .\configs\live_scan.json
```

依赖：`third_party/eigen-3.4.0`、`glfw-3.4`、`stb`。可选 Face3D Poisson（`FACE3D_ROOT`）。

Viewer：橙=融合表面点，青=当前帧深度，三角网=边扫/终稿 mesh。`C` 跟随 / `F` 自由轨道。

---

## 5. 目录结构

```text
TSDF_Live_Recon/
  configs/live_scan.json
  docs/
    config-reference.md
    performance-optimization.md
    tuning-scene-params.md
    …
  scripts/
    convert_bundlefusion_to_dataset.py
    convert_sk3d_to_dataset.py
    convert_tum_to_dataset.py
    fetch_tum_fr1_xyz.ps1
  include/tsdf_recon/
  src/
  data/          # BundleFusion / SK3D / TUM 转换输出
  out/           # 重建 PLY / perf 对照
```

---

## 一句话

**磁盘结构光/RGB-D 按帧率边扫：ICP 位姿 + TSDF + 周期粗网格预览，结束导出无色 mesh。**
