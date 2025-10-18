#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 BundleFusion 序列转为本仓库 Dataset 目录格式。

BundleFusion 输入（解压后的序列根目录）通常含：
  frame-XXXXXX.color.jpg
  frame-XXXXXX.depth.png   # 深度毫米 uint16，无效为 0
  frame-XXXXXX.pose.txt    # camera-to-world（本路径融合可忽略）
  info.txt                 # 彩色/深度内参与外参

本仓库输出：
  <out>/
    color/00000.jpg
    depth/00000.png
    poses.txt              # 可选对照；边扫 SLAM 不读入融合
    intrinsics.json        # 深度相机内参（融合/反投影用）
    meta.json
    calib.json             # 预留：depth/color 内参 + depth_T_color（本版不上色）

数据来源：https://graphics.stanford.edu/projects/bundlefusion/

用法示例：
  C:\\Users\\lee\\Downloads\\pyvtk\\python.exe scripts/convert_bundlefusion_to_dataset.py ^
      --bf-root path/to/office0 ^
      --out data/bundlefusion/office0_clip ^
      --max-frames 150 --stride 2

运行：tsdf_scan_app configs/live_scan.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def parse_info_txt(path: Path) -> Dict[str, object]:
    """解析 BundleFusion / ScanNet 风格 info.txt。"""
    text = path.read_text(encoding="utf-8", errors="ignore")
    out: Dict[str, object] = {}

    def num(key: str, default: float = 0.0) -> float:
        m = re.search(rf"{re.escape(key)}\s*=\s*([^\n]+)", text)
        if not m:
            return default
        try:
            return float(m.group(1).strip().split()[0])
        except ValueError:
            return default

    def matrix16(key: str) -> Optional[List[float]]:
        m = re.search(rf"{re.escape(key)}\s*=\s*([^\n]+)", text)
        if not m:
            return None
        vals = [float(x) for x in m.group(1).strip().split()]
        if len(vals) < 16:
            return None
        return vals[:16]

    out["color_width"] = int(num("m_colorWidth", 640))
    out["color_height"] = int(num("m_colorHeight", 480))
    out["depth_width"] = int(num("m_depthWidth", 640))
    out["depth_height"] = int(num("m_depthHeight", 480))
    out["depth_shift"] = float(num("m_depthShift", 1000.0))
    out["color_intrinsic"] = matrix16("m_calibrationColorIntrinsic")
    out["color_extrinsic"] = matrix16("m_calibrationColorExtrinsic")
    out["depth_intrinsic"] = matrix16("m_calibrationDepthIntrinsic")
    out["depth_extrinsic"] = matrix16("m_calibrationDepthExtrinsic")
    return out


def mat16_to_fxfy_cxcy(m: Optional[List[float]], w: int, h: int) -> Dict[str, float]:
    if not m or len(m) < 16:
        return {"fx": 525.0, "fy": 525.0, "cx": (w - 1) * 0.5, "cy": (h - 1) * 0.5}
    # 行主序 4x4：fx= m0, fy=m5, cx=m2, cy=m6
    return {
        "fx": float(m[0]),
        "fy": float(m[5]),
        "cx": float(m[2]),
        "cy": float(m[6]),
    }


def mat16_to_nested(m: Optional[List[float]]) -> List[List[float]]:
    if not m or len(m) < 16:
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    return [
        [m[0], m[1], m[2], m[3]],
        [m[4], m[5], m[6], m[7]],
        [m[8], m[9], m[10], m[11]],
        [m[12], m[13], m[14], m[15]],
    ]


def list_frames(root: Path) -> List[Tuple[Path, Path, Optional[Path]]]:
    """返回 (color, depth, pose_or_None) 按帧号排序。"""
    colors = sorted(root.glob("frame-*.color.jpg")) + sorted(root.glob("frame-*.color.png"))
    frames: List[Tuple[Path, Path, Optional[Path]]] = []
    for c in colors:
        stem = c.name.split(".color.")[0]  # frame-XXXXXX
        d = root / f"{stem}.depth.png"
        if not d.is_file():
            continue
        p = root / f"{stem}.pose.txt"
        frames.append((c, d, p if p.is_file() else None))
    return frames


def read_pose_txt(path: Path) -> Optional[List[float]]:
    """读 4x4 行主序；含 -inf / nan 则视为无效。"""
    try:
        vals: List[float] = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            for tok in line.split():
                low = tok.lower()
                if "inf" in low or "nan" in low:
                    return None
                vals.append(float(tok))
        if len(vals) != 16:
            return None
        return vals
    except (OSError, ValueError):
        return None


def write_poses_file(path: Path, poses: List[List[float]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, m in enumerate(poses):
            f.write(f"# frame {i}\n")
            for r in range(4):
                row = m[r * 4 : (r + 1) * 4]
                f.write(" ".join(f"{v:.8f}" for v in row) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="BundleFusion → 本仓库 Dataset")
    ap.add_argument("--bf-root", type=Path, required=True, help="BundleFusion 序列根目录")
    ap.add_argument("--out", type=Path, required=True, help="输出目录")
    ap.add_argument("--max-frames", type=int, default=150, help="最多拷贝帧数（0=全部）")
    ap.add_argument("--stride", type=int, default=1, help="隔帧取样")
    ap.add_argument("--start", type=int, default=0, help="起始帧下标（筛选后）")
    ap.add_argument("--depth-trunc", type=float, default=3.5, help="写入 meta 的截断深度（米）")
    args = ap.parse_args()

    root: Path = args.bf_root
    if not root.is_dir():
        print(f"[err] bf-root not a directory: {root}", file=sys.stderr)
        return 1

    info_path = root / "info.txt"
    if not info_path.is_file():
        # 少数导出为 _info.txt
        alt = root / "_info.txt"
        info_path = alt if alt.is_file() else info_path
    if not info_path.is_file():
        print(f"[err] missing info.txt in {root}", file=sys.stderr)
        return 1

    info = parse_info_txt(info_path)
    frames = list_frames(root)
    if not frames:
        print(f"[err] no frame-*.color.* + depth.png under {root}", file=sys.stderr)
        return 1

    stride = max(1, int(args.stride))
    selected = frames[args.start :: stride]
    if args.max_frames > 0:
        selected = selected[: args.max_frames]

    out: Path = args.out
    color_dir = out / "color"
    depth_dir = out / "depth"
    color_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    poses: List[List[float]] = []
    identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    for i, (cpath, dpath, ppath) in enumerate(selected):
        dst_c = color_dir / f"{i:05d}{cpath.suffix.lower()}"
        dst_d = depth_dir / f"{i:05d}.png"
        shutil.copy2(cpath, dst_c)
        shutil.copy2(dpath, dst_d)
        pose = read_pose_txt(ppath) if ppath else None
        poses.append(pose if pose is not None else list(identity))
        if (i + 1) % 50 == 0 or i + 1 == len(selected):
            print(f"[copy] {i + 1}/{len(selected)}")

    dw = int(info["depth_width"])  # type: ignore[arg-type]
    dh = int(info["depth_height"])  # type: ignore[arg-type]
    cw = int(info["color_width"])  # type: ignore[arg-type]
    ch = int(info["color_height"])  # type: ignore[arg-type]
    depth_k = mat16_to_fxfy_cxcy(info.get("depth_intrinsic"), dw, dh)  # type: ignore[arg-type]
    color_k = mat16_to_fxfy_cxcy(info.get("color_intrinsic"), cw, ch)  # type: ignore[arg-type]
    depth_scale = float(info.get("depth_shift") or 1000.0)

    # 融合用深度内参
    intrinsics = {
        "width": dw,
        "height": dh,
        "fx": depth_k["fx"],
        "fy": depth_k["fy"],
        "cx": depth_k["cx"],
        "cy": depth_k["cy"],
    }
    (out / "intrinsics.json").write_text(
        json.dumps(intrinsics, indent=2) + "\n", encoding="utf-8"
    )

    meta = {
        "depth_scale": depth_scale,
        "depth_trunc": float(args.depth_trunc),
        "pose_convention": "camera_to_world",
        "source": "bundlefusion",
        "source_root": str(root.resolve()),
        "frame_count": len(selected),
        "stride": stride,
        "note": "poses.txt 仅对照；live_scan 融合用 ICP，不读文件位姿",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # 预留标定：本版构网/融合不上色，仅落盘供后续 RGB 贴色
    # depth_extrinsic 在 BundleFusion/ScanNet 约定里多为 depth→color
    depth_T_color = mat16_to_nested(info.get("depth_extrinsic"))  # type: ignore[arg-type]
    # 若文档写的是 depth→color，则 color_T_depth = inv；此处原样存 depth_T_color 字段名
    # 与计划命名：depth_T_color（或 color_T_depth）— 这里存 depth→color 为 depth_T_color
    calib = {
        "depth_intrinsics": {
            "width": dw,
            "height": dh,
            **depth_k,
        },
        "color_intrinsics": {
            "width": cw,
            "height": ch,
            **color_k,
        },
        "depth_T_color": depth_T_color,
        "color_extrinsic": mat16_to_nested(info.get("color_extrinsic")),  # type: ignore[arg-type]
        "convention": "depth_T_color maps a point in depth camera to color camera",
        "consume_in_app": False,
        "note": "reserved for future color mapping; live_scan ignores this file",
    }
    (out / "calib.json").write_text(json.dumps(calib, indent=2) + "\n", encoding="utf-8")

    write_poses_file(out / "poses.txt", poses)

    print(f"[ok] wrote {len(selected)} frames → {out}")
    print(f"     depth_scale={depth_scale}  intrinsics={intrinsics}")
    print(f"     calib.json reserved (color mapping disabled in app)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
