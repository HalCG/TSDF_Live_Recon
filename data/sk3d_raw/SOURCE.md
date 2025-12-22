# Skoltech3D（SK3D）原始数据来源

本目录存放从 **Skoltech3D** 下载的 zip / 解压内容，供 `scripts/convert_sk3d_to_dataset.py` 转成本仓库 `data/sk3d/<scene>` 格式。大数据本身不入库，仅保留本说明便于复取。

## 官方入口

| 项 | 地址 |
|----|------|
| 数据集主页 | https://skoltech3d.appliedai.tech/ |
| 下载说明 / 文档 | 主页 → Getting started → download instructions |
| 数据与工具仓库 | https://github.com/Skoltech-3D/sk3d_data |
| 论文 PDF | https://skoltech3d.appliedai.tech/data/skoltech3d.pdf |
| 许可 | CC BY-NC 4.0（非商业） |

生成下载链接可用官方脚本 `sk3d_data` 中的 `make_links.py`（推荐服务器 `storage.yandexcloud.net`）。

## 镜像根路径

同一文件名可用任一前缀：

```text
https://storage.yandexcloud.net/skoltech3d/<filename>     # 推荐，通常更快
https://skoltech3d.appliedai.tech/data/<filename>
```

## 本仓库当前用到的部件

场景（已转换到 `data/sk3d/`）：

- `pink_guitar` — 默认联调 / 配置 `configs/live_scan.json`
- `white_fox_figurine` — 小物体对照

转换脚本期望的 zip（放到本目录后，脚本可按需解压到 `extracted/`）：

| 文件名 | 用途 | 约体积（云端） |
|--------|------|----------------|
| `dataset.all.calibration.zip` | 全场景标定（含 `tis_right` 内参等） | ~41 MB |
| `dataset.<scene>.tis_right.rgb.undistorted.zip` | 右工业相机去畸变 RGB + `images.txt` 位姿 | 单场景约 4–6 GB |
| `addons.all.proj_depth.stl.clean_rec@tis_right.undist.zip` | 结构光完整扫描投影到 `tis_right` 的深度图 | ~7 GB |
| `dataset.<scene>.stl.partial.aligned.zip` | （可选）局部结构光 mesh；`--depth-mode render` 时用 | 视场景而定 |

本机常用直链示例：

```text
https://storage.yandexcloud.net/skoltech3d/dataset.all.calibration.zip
https://storage.yandexcloud.net/skoltech3d/dataset.pink_guitar.tis_right.rgb.undistorted.zip
https://storage.yandexcloud.net/skoltech3d/dataset.white_fox_figurine.tis_right.rgb.undistorted.zip
https://storage.yandexcloud.net/skoltech3d/addons.all.proj_depth.stl.clean_rec@tis_right.undist.zip
```

PowerShell 示例（仓库根目录）：

```powershell
New-Item -ItemType Directory -Force -Path data\sk3d_raw | Out-Null
curl.exe -L --fail --retry 3 -o data\sk3d_raw\dataset.all.calibration.zip `
  https://storage.yandexcloud.net/skoltech3d/dataset.all.calibration.zip
# 其余 zip 同上替换文件名；单包数 GB，需较长时间
```

## 转成本仓库格式

```powershell
& "C:\Users\lee\Downloads\pyvtk\python.exe" scripts\convert_sk3d_to_dataset.py `
  --raw-dir data\sk3d_raw `
  --sk3d-root data\sk3d_raw\extracted `
  --scene pink_guitar `
  --out data\sk3d\pink_guitar `
  --max-frames 100 --stride 1 --scale 0.25
```

默认组合：`tis_right` 彩图（光照 `flash@best`）+ 官方投影结构光深度 + COLMAP `images.txt` 位姿；深度已在彩图像素系，`depth_T_color = I`。

## 本地目录约定

```text
data/sk3d_raw/
  SOURCE.md                          # 本文件（入库）
  dataset.*.zip / addons.*.zip       # 下载的原始包（不入库）
  extracted/                         # 解压后的 dataset/、addons/（不入库）
data/sk3d/<scene>/                   # 转换输出（不入库）
```
