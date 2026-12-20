# -*- coding: utf-8 -*-
"""MATLAB 统一界面调用入口：自动估计场景范围 / 运行 VLISEA 物理核心重建。
MATLAB GUI bridge entry: automatic scene bounds estimation / VLISEA physics-core reconstruction.

参考文献 / References:
  [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
      With Complex Motion by Single-Channel Synthetic Aperture Radar,"
      IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
      https://doi.org/10.1109/TGRS.2026.3691997
  引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。

用法:
  python gui_bridge.py input.mat output.mat --action bounds
  python gui_bridge.py input.mat output.mat --action reconstruct --octree_levels 1 ...
"""
import argparse
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from dvl.geometry import Camera, stack_cameras  # noqa: E402
from dvl.isea_core import auto_scene_bounds, physics_reconstruct, robust_preprocess  # noqa: E402


def _scalar(d, key, default=None):
    if key not in d:
        if default is None:
            raise KeyError(key)
        return default
    v = np.asarray(d[key]).reshape(-1)
    return float(v[0])


def load_input(mat_path):
    d = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    imgs = np.asarray(d["images_stack"], dtype=np.float32)
    if imgs.ndim == 2:
        imgs = imgs[None]
    elif imgs.ndim == 3:
        # MATLAB [Na,Nr,V] -> numpy [V,Na,Nr]
        imgs = np.transpose(imgs, (2, 0, 1))
    V = imgs.shape[0]

    def vec(key, default=None):
        if key not in d:
            if default is None:
                raise KeyError(key)
            return np.full(V, float(default), dtype=np.float64)
        arr = np.asarray(d[key], dtype=np.float64).reshape(-1)
        if arr.size == 1:
            arr = np.repeat(arr, V)
        return arr

    inc = vec("inc")
    trk = vec("trk")
    az = vec("az", 0.0)
    alt = vec("alt")
    rr = vec("rr")
    ar = vec("ar")
    na = vec("azimuth_samples")
    nr = vec("range_samples")

    cams = []
    for v in range(V):
        cams.append(Camera(
            incidence_angle=float(inc[v]),
            azimuth_angle=float(az[v]),
            track_angle=float(trk[v]),
            altitude=float(alt[v]),
            range_resolution=float(rr[v]),
            azimuth_resolution=float(ar[v]),
            range_samples=int(round(nr[v])),
            azimuth_samples=int(round(na[v])),
        ))
    return imgs, cams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_mat")
    p.add_argument("output_mat")
    p.add_argument("--action", choices=["bounds", "reconstruct"], required=True)
    p.add_argument("--threshold_ratio", type=float, default=0.05)
    p.add_argument("--stop_energy_ratio", type=float, default=0.05)
    p.add_argument("--energy_floor_ratio", type=float, default=0.10)
    p.add_argument("--min_voxel_size", type=float, default=0.0)
    p.add_argument("--max_points", type=int, default=6000)
    p.add_argument("--octree_levels", type=int, default=1)
    p.add_argument("--octree_min_gain", type=float, default=0.02)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    t0 = time.time()
    imgs, cams = load_input(args.input_mat)
    device = args.device if torch.cuda.is_available() else "cpu"
    im_np, mk_np, pre_info = robust_preprocess(
        imgs, threshold_ratio=args.threshold_ratio, return_info=True)
    it = torch.from_numpy(im_np[:, None]).unsqueeze(0).to(device)
    mt = torch.from_numpy(mk_np[:, None]).unsqueeze(0).to(device)
    cam_t = stack_cameras(cams, device=device)
    cams_b = {k: v.unsqueeze(0) for k, v in cam_t.items()}

    if args.action == "bounds":
        bounds, _, info = auto_scene_bounds(
            it, mt, cams_b, target_voxel=0.3, active_rel=0.15, margin_voxels=1.5)
        out = {
            "x_range": np.asarray(bounds[0], dtype=np.float64),
            "y_range": np.asarray(bounds[1], dtype=np.float64),
            "z_range": np.asarray(bounds[2], dtype=np.float64),
            "active_voxels": float(info.get("active_voxels", 0)),
            "elapsed_s": float(time.time() - t0),
        }
        sio.savemat(args.output_mat, out)
        return

    min_voxel = args.min_voxel_size if args.min_voxel_size and args.min_voxel_size > 0 else None
    res = physics_reconstruct(
        it, mt, cams_b, bounds=None, min_voxel_size=min_voxel,
        stop_energy_ratio=args.stop_energy_ratio,
        energy_floor_ratio=args.energy_floor_ratio,
        max_points=args.max_points,
        octree_levels=args.octree_levels,
        octree_min_gain=args.octree_min_gain,
        verbose=False,
    )
    pts = np.asarray(res["points"], dtype=np.float64).reshape(-1, 3)
    eng = np.asarray(res["energies"], dtype=np.float64).reshape(-1)
    # Python [V,Na,Nr] -> MATLAB [Na,Nr,V]
    res_mask = np.transpose(np.asarray(res["residual_mask"], dtype=np.uint8), (1, 2, 0))
    init_mask = np.transpose(np.asarray(res["initial_mask"], dtype=np.uint8), (1, 2, 0))
    out = {
        "pts": pts,
        "eng": eng,
        "residual_masks": res_mask,
        "initial_masks": init_mask,
        "initial_energy_per_view": np.asarray(res["initial_energy_per_view"], dtype=np.float64).reshape(-1),
        "residual_energy_per_view": np.asarray(res["residual_energy_per_view"], dtype=np.float64).reshape(-1),
        "residual_energy_ratio": float(res["residual_energy_ratio"]),
        "elapsed_s": float(time.time() - t0),
        "bounds_min": np.array([b[0] for b in res["bounds"]], dtype=np.float64),
        "bounds_max": np.array([b[1] for b in res["bounds"]], dtype=np.float64),
    }
    sio.savemat(args.output_mat, out)


if __name__ == "__main__":
    main()
