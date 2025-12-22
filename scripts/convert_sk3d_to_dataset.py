#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 Skoltech3D 单物体场景转为本仓库 Dataset 目录格式。

数据来源（下载地址、本仓库用到的 zip 列表）：
  data/sk3d_raw/SOURCE.md
  https://skoltech3d.appliedai.tech/
  https://github.com/Skoltech-3D/sk3d_data

默认组合（贴合「结构光深度 + 彩图 + 标定」）：
  - 彩色：tis_right RGB（选取一种光照）
  - 深度：RangeVision Spectrum 结构光扫描投影到 tis_right 的深度图
    （addons/.../proj_depth/stl.clean_rec@tis_right.undist）
  - 标定：tis_right 内参；深度已在彩图坐标系，depth_T_color = I
  - 位姿：COLMAP images.txt（camera_to_world）

用法示例：
  C:\\Users\\lee\\Downloads\\pyvtk\\python.exe scripts/convert_sk3d_to_dataset.py ^
      --sk3d-root data/sk3d_raw/extracted ^
      --scene white_fox_figurine ^
      --out data/sk3d/white_fox_figurine ^
      --max-frames 100 --stride 1 --scale 0.25
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def unpack_float32(ar8: np.ndarray) -> np.ndarray:
    """Skoltech3D：RGBA uint8 → float32（小端）。"""
    return ar8.ravel().view("<f4").reshape(ar8.shape[:-1])


def read_f32_depth(path: Path) -> np.ndarray:
    img = np.asarray(Image.open(path))
    if img.ndim != 3 or img.shape[2] < 4:
        raise ValueError(f"expected RGBA float depth: {path}")
    return unpack_float32(img[:, :, :4])


def parse_colmap_cameras(path: Path) -> Dict[int, dict]:
    cams: Dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model = parts[1]
        w, h = int(parts[2]), int(parts[3])
        params = [float(x) for x in parts[4:]]
        if model in ("PINHOLE", "OPENCV"):
            fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        elif model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif model == "SIMPLE_RADIAL":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        else:
            raise ValueError(f"unsupported COLMAP model {model} in {path}")
        cams[cam_id] = {
            "model": model,
            "width": w,
            "height": h,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }
    return cams


def qvec_r_c2w(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """COLMAP world-to-camera quaternion → R (3x3) world-to-camera."""
    return np.array(
        [
            [
                1 - 2 * qy * qy - 2 * qz * qz,
                2 * qx * qy - 2 * qz * qw,
                2 * qx * qz + 2 * qy * qw,
            ],
            [
                2 * qx * qy + 2 * qz * qw,
                1 - 2 * qx * qx - 2 * qz * qz,
                2 * qy * qz - 2 * qx * qw,
            ],
            [
                2 * qx * qz - 2 * qy * qw,
                2 * qy * qz + 2 * qx * qw,
                1 - 2 * qx * qx - 2 * qy * qy,
            ],
        ],
        dtype=np.float64,
    )


def parse_colmap_images(path: Path) -> List[dict]:
    """返回按 IMAGE_ID 排序的帧：name, c2w 4x4, camera_id。

    兼容两种 COLMAP 文本：标准「位姿行 + POINTS2D 行」，以及仅位姿行。
    """
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    frames: List[dict] = []
    i = 0
    while i < len(lines):
        parts = lines[i].split()
        # IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
        if len(parts) < 10:
            i += 1
            continue
        # POINTS2D 行通常字段很多且首字段为浮点坐标；位姿行第 0 字段为整数 IMAGE_ID
        try:
            int(parts[0])
            float(parts[1])
        except ValueError:
            i += 1
            continue
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        cam_id = int(parts[8])
        name = parts[9]
        R_w2c = qvec_r_c2w(qw, qx, qy, qz)
        t_w2c = np.array([tx, ty, tz], dtype=np.float64)
        R_c2w = R_w2c.T
        t_c2w = -R_c2w @ t_w2c
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = t_c2w
        frames.append({"name": name, "c2w": c2w, "camera_id": cam_id})
        i += 1
        # 若下一行是 POINTS2D（不以「整数 IMAGE_ID + 四元数」形态出现），跳过
        if i < len(lines):
            nxt = lines[i].split()
            is_pose = False
            if len(nxt) >= 10:
                try:
                    int(nxt[0])
                    float(nxt[1])
                    float(nxt[2])
                    # 位姿行 NAME 一般带扩展名
                    if "." in nxt[9]:
                        is_pose = True
                except ValueError:
                    is_pose = False
            if not is_pose:
                i += 1
    frames.sort(key=lambda f: f["name"])
    return frames


def write_poses_file(path: Path, poses: List[np.ndarray]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i, m in enumerate(poses):
            f.write(f"# frame {i}\n")
            for r in range(4):
                f.write(" ".join(f"{float(v):.8f}" for v in m[r]) + "\n")


def find_light_dir(rgb_root: Path, preferred: str) -> Path:
    if preferred and (rgb_root / preferred).is_dir():
        return rgb_root / preferred
    for cand in (
        "flash@best",
        "ambient@best",
        "soft_top@best",
        "soft_left@best",
    ):
        if (rgb_root / cand).is_dir():
            return rgb_root / cand
    subs = sorted([p for p in rgb_root.iterdir() if p.is_dir()])
    if not subs:
        raise FileNotFoundError(f"no lighting folder under {rgb_root}")
    return subs[0]


def scale_intrinsics(k: dict, scale: float) -> dict:
    return {
        "width": max(1, int(round(k["width"] * scale))),
        "height": max(1, int(round(k["height"] * scale))),
        "fx": float(k["fx"]) * scale,
        "fy": float(k["fy"]) * scale,
        "cx": float(k["cx"]) * scale,
        "cy": float(k["cy"]) * scale,
    }


def ensure_extracted(
    zip_path: Path,
    dest_root: Path,
    members_prefix: Optional[str] = None,
) -> None:
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    print(f"[unzip] {zip_path.name} → {dest_root}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if members_prefix:
            names = [n for n in names if n.replace("\\", "/").startswith(members_prefix)]
            if not names:
                # try loose match
                names = [
                    n
                    for n in zf.namelist()
                    if members_prefix.split("/")[-1] in n.replace("\\", "/")
                ]
        for i, name in enumerate(names):
            zf.extract(name, dest_root)
            if (i + 1) % 200 == 0:
                print(f"  extracted {i + 1}/{len(names)}")
    print(f"  done ({len(names)} entries)")


def merge_stl_vertices(stl_dir: Path, partial_stride: int = 1) -> np.ndarray:
    """只合并顶点（用于快速投影生成深度），避免千万三角面求交。"""
    import trimesh

    paths = sorted(stl_dir.glob("*.ply"))[:: max(1, partial_stride)]
    if not paths:
        raise FileNotFoundError(f"no PLY under {stl_dir}")
    verts: List[np.ndarray] = []
    for p in paths:
        m = trimesh.load(str(p), force="mesh")
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        if m is None or len(getattr(m, "vertices", [])) == 0:
            continue
        verts.append(np.asarray(m.vertices, dtype=np.float64))
    if not verts:
        raise RuntimeError(f"failed to load vertices from {stl_dir}")
    V = np.vstack(verts)
    # 体素栅格去重：过稀会导致深度洞太多、ICP 不稳
    pitch = 0.0007
    q = np.floor(V / pitch).astype(np.int64)
    uniq = np.unique(q, axis=0).astype(np.float64) * pitch + 0.5 * pitch
    print(f"[stl] partials={len(paths)}  raw_V={len(V)}  grid_V={len(uniq)}  pitch={pitch}")
    return uniq


def render_depth_points(
    vertices: np.ndarray,
    c2w: np.ndarray,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    z_far: float,
) -> np.ndarray:
    """顶点投影 + 近邻填充，得到到成像平面的 Z（米）。"""
    w2c = np.linalg.inv(c2w)
    ones = np.ones((vertices.shape[0], 1), dtype=np.float64)
    Vc = (w2c @ np.hstack([vertices, ones]).T).T[:, :3]
    z = Vc[:, 2]
    keep = (z > 1e-4) & (z <= z_far)
    if not np.any(keep):
        return np.full((height, width), np.nan, dtype=np.float32)
    Vc = Vc[keep]
    z = z[keep]
    u = fx * (Vc[:, 0] / z) + cx
    v = fy * (Vc[:, 1] / z) + cy
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui, vi, z = ui[inside], vi[inside], z[inside].astype(np.float32)

    depth = np.full((height, width), np.inf, dtype=np.float32)
    # 同一像素取更近
    flat = vi * width + ui
    order = np.argsort(z)
    flat_s = flat[order]
    z_s = z[order]
    _, first = np.unique(flat_s, return_index=True)
    depth.ravel()[flat_s[first]] = z_s[first]

    # 膨胀填缝，便于帧间 ICP
    valid = np.isfinite(depth) & (depth < np.inf)
    if np.any(valid):
        mask = valid.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask2 = cv2.dilate(mask, kernel, iterations=2)
        neg = np.zeros_like(depth)
        neg[valid] = -depth[valid]
        neg_d = cv2.dilate(neg, kernel, iterations=2)
        fill = -neg_d
        hole = (mask == 0) & (mask2 > 0) & (fill > 1e-4)
        depth[hole] = fill[hole]

    out = depth
    out[~np.isfinite(out) | (out >= np.inf / 2)] = np.nan
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Skoltech3D → 本仓库 Dataset")
    ap.add_argument(
        "--sk3d-root",
        type=Path,
        default=Path("data/sk3d_raw/extracted"),
        help="解压后的 Skoltech3D 根（含 dataset/、addons/）",
    )
    ap.add_argument("--scene", type=str, default="white_fox_figurine")
    ap.add_argument("--out", type=Path, default=Path("data/sk3d/white_fox_figurine"))
    ap.add_argument("--light", type=str, default="flash@best")
    ap.add_argument("--max-frames", type=int, default=100)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument(
        "--scale",
        type=float,
        default=0.25,
        help="分辨率缩放（TIS 原图约 2368x1952，0.25→约 592x488）",
    )
    ap.add_argument("--depth-trunc", type=float, default=1.5)
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/sk3d_raw"),
        help="若 sk3d-root 缺文件，从此目录自动解压 zip",
    )
    ap.add_argument(
        "--depth-mode",
        choices=("auto", "proj", "render"),
        default="auto",
        help="proj=官方投影深度；render=从结构光 partial mesh 渲染；auto=有则用 proj",
    )
    args = ap.parse_args()

    root: Path = args.sk3d_root
    scene = args.scene
    raw = args.raw_dir

    # 自动解压缺失部件
    calib_zip = raw / "dataset.all.calibration.zip"
    rgb_zip = raw / f"dataset.{scene}.tis_right.rgb.undistorted.zip"
    depth_zip = raw / "addons.all.proj_depth.stl.clean_rec@tis_right.undist.zip"
    stl_zip = raw / f"dataset.{scene}.stl.partial.aligned.zip"

    cam_txt = root / "dataset" / "calibration" / "tis_right" / "rgb" / "cameras.txt"
    if not cam_txt.is_file() and calib_zip.is_file():
        ensure_extracted(calib_zip, root)

    rgb_scene = root / "dataset" / scene / "tis_right" / "rgb" / "undistorted"
    if not rgb_scene.is_dir() and rgb_zip.is_file():
        # 仅解一种光照 + images.txt，加快解压
        print(f"[unzip-selective] {rgb_zip.name}")
        with zipfile.ZipFile(rgb_zip, "r") as zf:
            keep_light = args.light
            names = []
            for n in zf.namelist():
                nn = n.replace("\\", "/")
                if nn.endswith("images.txt") and f"/{scene}/" in nn and "tis_right" in nn:
                    names.append(n)
                elif f"/undistorted/{keep_light}/" in nn:
                    names.append(n)
            if not names:
                # 回退：全解
                zf.extractall(root)
            else:
                for i, name in enumerate(names):
                    zf.extract(name, root)
                    if (i + 1) % 50 == 0:
                        print(f"  extracted {i + 1}/{len(names)}")
                print(f"  selective done ({len(names)} entries)")

    depth_scene = (
        root
        / "addons"
        / scene
        / "proj_depth"
        / "stl.clean_rec@tis_right.undist"
    )
    if not depth_scene.is_dir() and depth_zip.is_file() and args.depth_mode in ("auto", "proj"):
        ensure_extracted(depth_zip, root, members_prefix=f"addons/{scene}/")

    stl_dir = root / "dataset" / scene / "stl" / "partial" / "aligned"
    if (not stl_dir.is_dir() or not any(stl_dir.glob("*.ply"))) and stl_zip.is_file():
        ensure_extracted(stl_zip, root)

    images_txt = root / "dataset" / scene / "tis_right" / "rgb" / "images.txt"
    if not images_txt.is_file():
        alt = list((root / "dataset" / scene / "tis_right" / "rgb").rglob("images.txt"))
        if alt:
            images_txt = alt[0]
    if not cam_txt.is_file() or not images_txt.is_file():
        print(f"[err] missing cameras/images: {cam_txt} / {images_txt}", file=sys.stderr)
        return 1
    if not rgb_scene.is_dir():
        print(f"[err] missing RGB: {rgb_scene}", file=sys.stderr)
        return 1

    use_proj = depth_scene.is_dir() and args.depth_mode in ("auto", "proj")
    use_render = (not use_proj) or args.depth_mode == "render"
    if args.depth_mode == "proj" and not use_proj:
        print(f"[err] missing SL proj depth: {depth_scene}", file=sys.stderr)
        return 1
    if use_render and not any(stl_dir.glob("*.ply")):
        print(f"[err] missing STL partials for render: {stl_dir}", file=sys.stderr)
        return 1

    cams = parse_colmap_cameras(cam_txt)
    frames = parse_colmap_images(images_txt)
    if not frames:
        print("[err] no frames in images.txt", file=sys.stderr)
        return 1
    cam0 = cams[frames[0]["camera_id"]]
    light_dir = find_light_dir(rgb_scene, args.light)
    print(
        f"[info] light={light_dir.name}  frames={len(frames)}  "
        f"cam={cam0['width']}x{cam0['height']}  depth={'proj' if use_proj and not use_render else 'render'}"
    )

    stride = max(1, int(args.stride))
    selected = frames[::stride]
    if args.max_frames > 0:
        selected = selected[: args.max_frames]

    scale = float(args.scale)
    if scale <= 0 or scale > 1:
        print("[err] --scale must be in (0,1]", file=sys.stderr)
        return 1
    k_full = {
        "width": int(cam0["width"]),
        "height": int(cam0["height"]),
        "fx": float(cam0["fx"]),
        "fy": float(cam0["fy"]),
        "cx": float(cam0["cx"]),
        "cy": float(cam0["cy"]),
    }
    k_out = scale_intrinsics(k_full, scale)

    stl_vertices = None
    if use_render or not use_proj:
        stl_vertices = merge_stl_vertices(stl_dir, partial_stride=1)
        use_proj = False

    out: Path = args.out
    color_dir = out / "color"
    depth_dir = out / "depth"
    color_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    poses: List[np.ndarray] = []
    depth_scale = 1000.0
    kept = 0
    for i, fr in enumerate(selected):
        stem = Path(fr["name"]).stem  # e.g. 0000
        cands = [
            light_dir / f"{stem}.png",
            light_dir / fr["name"],
            light_dir / f"{int(stem):04d}.png",
        ]
        cpath = next((p for p in cands if p.is_file()), None)
        if cpath is None:
            print(f"[warn] skip missing color stem={stem}")
            continue

        color = cv2.imread(str(cpath), cv2.IMREAD_COLOR)
        if color is None:
            print(f"[warn] bad color {cpath}")
            continue

        if use_proj:
            dpath = depth_scene / f"{stem}.png"
            if not dpath.is_file():
                dpath = depth_scene / f"{int(stem):04d}.png"
            if not dpath.is_file():
                print(f"[warn] skip missing depth stem={stem}")
                continue
            depth_m = read_f32_depth(dpath)
            if depth_m.shape[:2] != color.shape[:2]:
                depth_m = cv2.resize(
                    depth_m,
                    (color.shape[1], color.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            if scale != 1.0:
                nw, nh = k_out["width"], k_out["height"]
                color = cv2.resize(color, (nw, nh), interpolation=cv2.INTER_AREA)
                depth_m = cv2.resize(depth_m, (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            # 先在输出分辨率直接渲染，避免全分辨率求交
            if scale != 1.0:
                color = cv2.resize(
                    color,
                    (k_out["width"], k_out["height"]),
                    interpolation=cv2.INTER_AREA,
                )
            depth_m = render_depth_points(
                stl_vertices,
                fr["c2w"],
                k_out["width"],
                k_out["height"],
                k_out["fx"],
                k_out["fy"],
                k_out["cx"],
                k_out["cy"],
                float(args.depth_trunc),
            )

        invalid = ~np.isfinite(depth_m) | (depth_m <= 0) | (depth_m > args.depth_trunc)
        depth_mm = np.zeros(depth_m.shape, dtype=np.uint16)
        valid = ~invalid
        depth_mm[valid] = np.clip(depth_m[valid] * depth_scale, 0, 65535).astype(np.uint16)

        idx = kept
        cv2.imwrite(str(color_dir / f"{idx:05d}.jpg"), color, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        cv2.imwrite(str(depth_dir / f"{idx:05d}.png"), depth_mm)
        poses.append(fr["c2w"])
        kept += 1
        if kept % 10 == 0 or i + 1 == len(selected):
            print(f"[convert] {kept}/{len(selected)}")

    if kept == 0:
        print("[err] no frames written", file=sys.stderr)
        return 1

    intrinsics = dict(k_out)
    (out / "intrinsics.json").write_text(
        json.dumps(intrinsics, indent=2) + "\n", encoding="utf-8"
    )

    depth_src = (
        "stl.clean_rec@tis_right.undist"
        if use_proj
        else "stl.partial.aligned rendered to tis_right"
    )
    meta = {
        "depth_scale": depth_scale,
        "depth_trunc": float(args.depth_trunc),
        "pose_convention": "camera_to_world",
        "source": "skoltech3d",
        "scene": scene,
        "camera": "tis_right",
        "depth_source": depth_src,
        "light": light_dir.name,
        "scale": scale,
        "frame_count": kept,
        "stride": stride,
        "note": "深度来自 RangeVision Spectrum 结构光；位姿仅对照，slam 模式用 ICP",
    }
    (out / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    I = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    calib = {
        "depth_intrinsics": dict(k_out),
        "color_intrinsics": dict(k_out),
        "depth_T_color": I,
        "color_extrinsic": I,
        "convention": "depth_T_color maps a point in depth camera to color camera",
        "consume_in_app": False,
        "sensor_stack": {
            "color": "The Imaging Source DFK 33UX250 (tis_right)",
            "depth": "RangeVision Spectrum structured-light scan, in tis_right frame",
            "method": "industrial structured light (Gray-code / phase-shift class)",
        },
        "full_resolution_intrinsics": k_full,
        "note": "SL 深度已处于彩相机像素系；外参为单位阵。原内外参见 dataset/calibration/tis_right/rgb/",
    }
    (out / "calib.json").write_text(
        json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    write_poses_file(out / "poses.txt", poses)
    print(f"[ok] wrote {kept} frames → {out}")
    print(f"     intrinsics={intrinsics}  light={light_dir.name}  depth={depth_src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
