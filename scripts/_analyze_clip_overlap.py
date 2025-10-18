#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评估 office3_clip 相邻帧运动与几何重叠，判断是否适合实时帧间位姿。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None


def load_depth(path: Path) -> np.ndarray:
    if Image is not None:
        return np.array(Image.open(path), dtype=np.uint16)
    import imageio.v2 as imageio  # type: ignore

    return np.asarray(imageio.imread(path))


def main() -> None:
    root = Path("data/bundlefusion/office3_clip")
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    intr = json.loads((root / "intrinsics.json").read_text(encoding="utf-8"))
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    scale = float(meta["depth_scale"])
    stride_src = int(meta.get("stride", 1))
    print("meta", meta)
    print("intr", intr)

    nums: list[float] = []
    for line in (root / "poses.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        nums.extend(float(x) for x in line.split())
    poses = []
    for i in range(0, len(nums), 16):
        m = np.array(nums[i : i + 16], dtype=np.float64).reshape(4, 4)
        poses.append(m)
    n = len(poses)
    print("frames", n, "source_stride", stride_src)

    trans = []
    rotdeg = []
    for i in range(1, n):
        a, b = poses[i - 1], poses[i]
        rel = np.linalg.inv(a) @ b
        t = rel[:3, 3]
        r = rel[:3, :3]
        c = max(-1.0, min(1.0, (np.trace(r) - 1.0) * 0.5))
        ang = math.degrees(math.acos(c))
        trans.append(float(np.linalg.norm(t)))
        rotdeg.append(ang)
    trans_a = np.array(trans)
    rot_a = np.array(rotdeg)
    print("\n=== consecutive relative motion (GT) ===")
    print(
        f"|t| mm: mean={trans_a.mean()*1000:.1f}  p50={np.median(trans_a)*1000:.1f}  "
        f"p90={np.percentile(trans_a,90)*1000:.1f}  max={trans_a.max()*1000:.1f}"
    )
    print(
        f"rot deg: mean={rot_a.mean():.3f}  p50={np.median(rot_a):.3f}  "
        f"p90={np.percentile(rot_a,90):.3f}  max={rot_a.max():.3f}"
    )

    def overlap_pair(i: int, j: int, step: int = 8, dist_tol: float = 0.05):
        d0 = load_depth(root / "depth" / f"{i:05d}.png").astype(np.float32) / scale
        d1 = load_depth(root / "depth" / f"{j:05d}.png").astype(np.float32) / scale
        h, w = d0.shape
        t_c1_c0 = np.linalg.inv(poses[j]) @ poses[i]
        r = t_c1_c0[:3, :3]
        t = t_c1_c0[:3, 3]
        valid0 = proj = agree = 0
        for v in range(0, h, step):
            for u in range(0, w, step):
                z = float(d0[v, u])
                if z <= 0.05 or z > 4.0:
                    continue
                valid0 += 1
                x = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z], dtype=np.float64)
                y = r @ x + t
                if y[2] <= 0.05:
                    continue
                u2 = fx * y[0] / y[2] + cx
                v2 = fy * y[1] / y[2] + cy
                ui, vi = int(round(u2)), int(round(v2))
                if ui < 0 or vi < 0 or ui >= w or vi >= h:
                    continue
                proj += 1
                z1 = float(d1[vi, ui])
                if z1 <= 0.05:
                    continue
                if abs(z1 - y[2]) < dist_tol:
                    agree += 1
        if valid0 == 0:
            return 0.0, 0.0, 0
        return agree / valid0, proj / valid0, valid0

    idxs = list(range(0, n - 1, max(1, n // 12)))
    if (n - 2) not in idxs:
        idxs.append(n - 2)
    print("\n=== geometric overlap (GT warp i -> i+1) ===")
    print("pair   overlap_agree  in_fov_frac  samples")
    ovs = []
    for i in idxs:
        ov, fov, ns = overlap_pair(i, i + 1)
        ovs.append(ov)
        print(f"{i:03d}->{i+1:03d}   {ov*100:5.1f}%         {fov*100:5.1f}%      {ns}")
    ovs_a = np.array(ovs)
    print(f"overlap agree mean={ovs_a.mean()*100:.1f}%  min={ovs_a.min()*100:.1f}%")

    print("\n=== suitability ===")
    print(
        f"clip uses every {stride_src}-rd original frame "
        f"(~{stride_src}x larger motion than native rate)"
    )
    print("Structure.io typically ~30Hz; stride3 ≈ ~10Hz trajectory samples")
    mean_t = float(trans_a.mean())
    mean_ov = float(ovs_a.mean())
    motion_ok = mean_t < 0.05 and float(rot_a.mean()) < 3.0
    overlap_ok = mean_ov >= 0.35
    print(f"motion_ok_for_fast_icp={motion_ok} (prefer |t|<~5cm, rot<~3deg)")
    print(f"overlap_ok={overlap_ok} (prefer agreeing depth overlap >=~35%)")
    if overlap_ok and mean_t < 0.08:
        verdict = "USABLE_FOR_TEST — better with stride=1 or 2"
    else:
        verdict = "TOO_SPARSE — reconvert with smaller stride"
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
