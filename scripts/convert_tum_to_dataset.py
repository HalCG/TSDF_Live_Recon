#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 TUM RGB-D 序列转为本仓库 Dataset 目录格式。

TUM 输入（解压后的序列根目录）通常含：
  rgb.txt / depth.txt / groundtruth.txt
  rgb/*.png  depth/*.png
可选：已有 associations 文件（三列或四列时间戳路径）。

本仓库输出：
  <out>/
    color/00000.jpg|png
    depth/00000.png
    poses.txt              # 每帧 4x4，行优先，camera_to_world（米）
    intrinsics.json
    meta.json

用法示例：
  # 推荐一键（会调本脚本；默认找 C:\\Users\\lee\\Downloads\\pyvtk\\python.exe）：
  #   powershell -ExecutionPolicy Bypass -File scripts/fetch_tum_fr1_xyz.ps1
  #
  # 或手动转换：
  #   C:\\Users\\lee\\Downloads\\pyvtk\\python.exe scripts/convert_tum_to_dataset.py ^
  #       --tum-root data/tum_raw/rgbd_dataset_freiburg1_xyz ^
  #       --out data/tum/fr1_xyz --preset freiburg1 --max-frames 200
  #
  # 运行：tsdf_scan_app configs/tum_dataset.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# TUM 常见相机内参（像素）；也可用 --fx 等覆盖
# ---------------------------------------------------------------------------
PRESETS: Dict[str, dict] = {
    "freiburg1": {
        "width": 640,
        "height": 480,
        "fx": 517.3,
        "fy": 516.5,
        "cx": 318.6,
        "cy": 255.3,
        "depth_scale": 5000.0,  # TUM depth：毫米×5，米 = raw/5000
        "depth_trunc": 4.0,
    },
    "freiburg2": {
        "width": 640,
        "height": 480,
        "fx": 520.9,
        "fy": 521.0,
        "cx": 325.1,
        "cy": 249.7,
        "depth_scale": 5000.0,
        "depth_trunc": 4.0,
    },
    "freiburg3": {
        "width": 640,
        "height": 480,
        "fx": 535.4,
        "fy": 539.2,
        "cx": 320.1,
        "cy": 247.6,
        "depth_scale": 5000.0,
        "depth_trunc": 4.0,
    },
}


def read_tum_list(path: Path) -> List[Tuple[float, str]]:
    """读 rgb.txt / depth.txt：timestamp relative_path"""
    rows: List[Tuple[float, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            rows.append((float(parts[0]), parts[1]))
    return rows


def read_groundtruth(path: Path) -> List[Tuple[float, Tuple[float, ...]]]:
    """
    groundtruth.txt：
      timestamp tx ty tz qx qy qz qw
    位姿为相机在世界系中的位姿 → 本仓库 camera_to_world。
    """
    rows: List[Tuple[float, Tuple[float, ...]]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            t = float(parts[0])
            pose = tuple(float(x) for x in parts[1:8])  # tx ty tz qx qy qz qw
            rows.append((t, pose))
    return rows


def associate(
    a: List[Tuple[float, object]],
    b: List[Tuple[float, object]],
    max_diff: float,
) -> List[Tuple[int, int]]:
    """按时间戳最近邻配对，每个索引最多用一次（TUM associate 风格）。"""
    potential: List[Tuple[float, int, int]] = []
    for i, (ta, _) in enumerate(a):
        for j, (tb, _) in enumerate(b):
            d = abs(ta - tb)
            if d < max_diff:
                potential.append((d, i, j))
    potential.sort(key=lambda x: x[0])
    used_a, used_b = set(), set()
    pairs: List[Tuple[int, int]] = []
    for _, i, j in potential:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j))
    pairs.sort(key=lambda ij: a[ij[0]][0])
    return pairs


def quat_trans_to_c2w(tx: float, ty: float, tz: float,
                      qx: float, qy: float, qz: float, qw: float) -> List[List[float]]:
    """四元数 (x,y,z,w) + 平移 → 4x4 camera_to_world（行主序嵌套列表）。"""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        raise ValueError("degenerate quaternion")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    R = [
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ]
    return [
        [R[0][0], R[0][1], R[0][2], tx],
        [R[1][0], R[1][1], R[1][2], ty],
        [R[2][0], R[2][1], R[2][2], tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def write_poses(path: Path, mats: List[List[List[float]]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for T in mats:
            for r in range(4):
                f.write(" ".join(f"{T[r][c]:.8f}" for c in range(4)) + "\n")


def copy_frame(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def resolve_path(tum_root: Path, rel: str) -> Path:
    p = tum_root / rel
    if p.is_file():
        return p
    # 有的打包把路径写成 ./rgb/xxx
    rel2 = rel.lstrip("./")
    p2 = tum_root / rel2
    if p2.is_file():
        return p2
    raise FileNotFoundError(f"missing image: {p}")


def convert(
    tum_root: Path,
    out_dir: Path,
    preset: dict,
    max_diff_rgb_depth: float,
    max_diff_pose: float,
    max_frames: Optional[int],
    skip: int,
) -> None:
    rgb_list = read_tum_list(tum_root / "rgb.txt")
    depth_list = read_tum_list(tum_root / "depth.txt")
    gt_list = read_groundtruth(tum_root / "groundtruth.txt")
    if not rgb_list or not depth_list or not gt_list:
        raise RuntimeError("rgb.txt / depth.txt / groundtruth.txt 为空或不存在")

    rd = associate(rgb_list, depth_list, max_diff_rgb_depth)
    # 再与 GT 配对：用 rgb 时间戳
    rgb_for_gt = [(rgb_list[i][0], i) for i, _ in rd]
    gt_pairs = associate(rgb_for_gt, gt_list, max_diff_pose)

    triples: List[Tuple[int, int, int]] = []  # rgb_idx, depth_idx, gt_idx
    depth_of_rgb = {ri: di for ri, di in rd}
    for rgb_slot, gt_idx in gt_pairs:
        rgb_idx = rgb_for_gt[rgb_slot][1]
        depth_idx = depth_of_rgb[rgb_idx]
        triples.append((rgb_idx, depth_idx, gt_idx))

    if skip > 0:
        triples = triples[skip:]
    if max_frames is not None:
        triples = triples[:max_frames]
    if not triples:
        raise RuntimeError("关联后无有效帧；可增大 --assoc-diff / --pose-diff")

    color_dir = out_dir / "color"
    depth_dir = out_dir / "depth"
    color_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    poses: List[List[List[float]]] = []
    for k, (ri, di, gi) in enumerate(triples):
        _, rgb_rel = rgb_list[ri]
        _, depth_rel = depth_list[di]
        _, (tx, ty, tz, qx, qy, qz, qw) = gt_list[gi]

        rgb_src = resolve_path(tum_root, rgb_rel)
        depth_src = resolve_path(tum_root, depth_rel)
        rgb_ext = rgb_src.suffix.lower() or ".png"
        copy_frame(rgb_src, color_dir / f"{k:05d}{rgb_ext}")
        copy_frame(depth_src, depth_dir / f"{k:05d}.png")
        poses.append(quat_trans_to_c2w(tx, ty, tz, qx, qy, qz, qw))

        if (k + 1) % 50 == 0 or k + 1 == len(triples):
            print(f"  copied {k + 1}/{len(triples)}")

    write_poses(out_dir / "poses.txt", poses)

    intr = {
        "width": int(preset["width"]),
        "height": int(preset["height"]),
        "fx": float(preset["fx"]),
        "fy": float(preset["fy"]),
        "cx": float(preset["cx"]),
        "cy": float(preset["cy"]),
    }
    meta = {
        "depth_scale": float(preset["depth_scale"]),
        "depth_trunc": float(preset["depth_trunc"]),
        "pose_convention": "camera_to_world",
        "source": "TUM RGB-D",
        "tum_root": str(tum_root.resolve()),
        "num_frames": len(poses),
    }
    (out_dir / "intrinsics.json").write_text(
        json.dumps(intr, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )

    # 粗算位姿包围盒，便于用户设 fusion.volume_*
    xs = [T[0][3] for T in poses]
    ys = [T[1][3] for T in poses]
    zs = [T[2][3] for T in poses]
    print(f"[OK] frames={len(poses)} -> {out_dir}")
    print(
        f"     camera translation AABB approx: "
        f"x[{min(xs):.3f},{max(xs):.3f}] "
        f"y[{min(ys):.3f},{max(ys):.3f}] "
        f"z[{min(zs):.3f},{max(zs):.3f}]"
    )
    print("     请按场景扩大 configs 里 fusion.volume_*（房间级远大于桌面合成）。")
    print(f"     depth_scale={meta['depth_scale']}（TUM 常见 5000）")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert TUM RGB-D sequence to TSDF_Live_Recon dataset layout"
    )
    p.add_argument("--tum-root", type=Path, required=True, help="TUM 序列根目录")
    p.add_argument("--out", type=Path, required=True, help="输出数据集目录")
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="freiburg1",
        help="内参/深度尺度预设",
    )
    p.add_argument("--fx", type=float, default=None)
    p.add_argument("--fy", type=float, default=None)
    p.add_argument("--cx", type=float, default=None)
    p.add_argument("--cy", type=float, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--depth-scale", type=float, default=None, help="米 = raw / scale")
    p.add_argument("--depth-trunc", type=float, default=None)
    p.add_argument(
        "--assoc-diff",
        type=float,
        default=0.02,
        help="rgb-depth 最大时间差（秒）",
    )
    p.add_argument(
        "--pose-diff",
        type=float,
        default=0.02,
        help="与 groundtruth 最大时间差（秒）",
    )
    p.add_argument("--max-frames", type=int, default=None, help="最多导出帧数")
    p.add_argument("--skip", type=int, default=0, help="跳过关联后的前 N 帧")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    tum_root = args.tum_root
    if not tum_root.is_dir():
        print(f"tum-root 不存在: {tum_root}", file=sys.stderr)
        return 1
    for name in ("rgb.txt", "depth.txt", "groundtruth.txt"):
        if not (tum_root / name).is_file():
            print(f"缺少 {name}", file=sys.stderr)
            return 1

    preset = dict(PRESETS[args.preset])
    if args.fx is not None:
        preset["fx"] = args.fx
    if args.fy is not None:
        preset["fy"] = args.fy
    if args.cx is not None:
        preset["cx"] = args.cx
    if args.cy is not None:
        preset["cy"] = args.cy
    if args.width is not None:
        preset["width"] = args.width
    if args.height is not None:
        preset["height"] = args.height
    if args.depth_scale is not None:
        preset["depth_scale"] = args.depth_scale
    if args.depth_trunc is not None:
        preset["depth_trunc"] = args.depth_trunc

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[TUM] {tum_root} -> {args.out}  preset={args.preset}")
    convert(
        tum_root=tum_root,
        out_dir=args.out,
        preset=preset,
        max_diff_rgb_depth=args.assoc_diff,
        max_diff_pose=args.pose_diff,
        max_frames=args.max_frames,
        skip=args.skip,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
