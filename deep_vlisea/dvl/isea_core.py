# -*- coding: utf-8 -*-
"""VLISEA training-free 物理核心 / VLISEA training-free physics core:
自适应预处理、自动场景范围、能量剥离与八叉树细化 /
adaptive preprocessing, automatic scene bounds, energy peeling, and octree refinement.

参考文献 / References:
  [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
      With Complex Motion by Single-Channel Synthetic Aperture Radar,"
      IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
      https://doi.org/10.1109/TGRS.2026.3691997
  [2] A. Li, Z. Lei, J. Wei, F. Xu, "SAR-GS: Gaussian Splatting based SAR Images
      Rendering and Target Reconstruction," arXiv:2506.21633, 2025.
      https://arxiv.org/abs/2506.21633
  引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。

仅依赖原生分辨率 SAR 图像、精确 SAR 投影几何和剩余能量剥离，
不需要训练数据、目标真值点云或神经网络。
"""

import math
import time as _time
from typing import Dict, Optional

import numpy as np
import torch

from .geometry import project_points_shared, sample_single_map


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _unbatch_cams(cams: Dict[str, torch.Tensor]):
    out = {}
    for k, v in cams.items():
        if k == "M" and v.dim() == 4 and v.shape[0] == 1:
            v = v[0]
        elif k in ("r_off", "c_off", "rho_r", "rho_a", "na", "nr", "view_mask") \
                and v.dim() == 2 and v.shape[0] == 1:
            v = v[0]
        out[k] = v
    return out


def snap_grid_size(bounds, target_voxel: float, max_voxels: int = 1_200_000,
                   max_dim: int = 192, min_size: int = 8):
    """按目标物理体素尺寸生成 3D 网格尺寸，并受体素预算约束。"""
    dims = []
    for lo, hi in bounds:
        span = float(hi) - float(lo)
        n = int(math.ceil(span / max(float(target_voxel), 1e-9) - 1e-9))
        n = max(int(min_size), n)
        n = int(math.ceil(n / 8.0) * 8)
        n = min(n, int(max_dim))
        n = max(int(min_size), int(math.floor(n / 8.0) * 8))
        dims.append(n)
    dims = [max(int(min_size), int(round(d / 8.0)) * 8) for d in dims]
    while dims[0] * dims[1] * dims[2] > int(max_voxels):
        i = int(np.argmax(dims))
        if dims[i] <= int(min_size):
            break
        dims[i] -= 8
    return tuple(int(d) for d in dims)


def make_grid_centers(bounds, grid_size):
    """返回体素中心 [Dx*Dy*Dz, 3] 和三个轴坐标，顺序与 [Dx,Dy,Dz] 展平一致。"""
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    size = np.array(grid_size, dtype=np.int64)
    axes = [lo[i] + (np.arange(size[i]) + 0.5) * (hi[i] - lo[i]) / size[i]
            for i in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    return pts.astype(np.float32), [a.astype(np.float32) for a in axes]


# ---------------------------------------------------------------------------
# 自适应预处理
# ---------------------------------------------------------------------------
def robust_preprocess(images: np.ndarray, threshold_ratio: float = 0.05,
                      return_info: bool = False):
    """域无关的 SAR 图像预处理：背景扣除 + 鲁棒归一化 + 自适应掩膜阈值。"""
    imgs = np.asarray(images, dtype=np.float32)
    if imgs.ndim == 2:
        imgs = imgs[None]
    V, Na, Nr = imgs.shape
    norms = np.zeros_like(imgs)
    masks = np.zeros_like(imgs)
    thresholds = []
    for v in range(V):
        img = imgs[v].astype(np.float64)
        bg = float(np.median(img))
        img = np.maximum(img - bg, 0.0)
        pos = img[img > 0]
        p999 = float(np.percentile(pos, 99.9)) if pos.size > 0 else 1.0
        scale = max(p999, 1e-8)
        norm = np.clip(img / scale, 0.0, 1.0)
        mad = float(np.median(np.abs(img - np.median(img))))
        sigma = 1.4826 * mad
        thr_abs = bg + max(3.0 * sigma, float(threshold_ratio) * scale)
        thr_norm = float(np.clip((thr_abs - bg) / scale, 0.01, 0.5))
        if thr_norm < 0.02:
            thr_norm = float(threshold_ratio)
        norms[v] = norm.astype(np.float32)
        masks[v] = (norm >= thr_norm).astype(np.float32)
        thresholds.append(thr_norm)
    if return_info:
        return norms, masks, {"thresholds": thresholds}
    return norms, masks


# ---------------------------------------------------------------------------
# 自动场景范围
# ---------------------------------------------------------------------------
def initial_bounds_from_cameras(cams):
    half_x = 0.5 * min(c.azimuth_samples * c.azimuth_resolution for c in cams)
    half_y = 0.5 * min(c.range_samples * c.range_resolution for c in cams)
    zmax = 0.5 * min(half_x, half_y)
    return ((-float(half_x), float(half_x)),
            (-float(half_y), float(half_y)),
            (0.0, float(max(zmax, 1.0))))


@torch.no_grad()
def energy_backproject_scores(points: torch.Tensor, images: torch.Tensor,
                              masks: torch.Tensor, cams: Dict[str, torch.Tensor]):
    device = images.device
    if images.dim() == 5:
        prod = (images[0, :, 0] * masks[0, :, 0])
    else:
        prod = images[:, 0] * masks[:, 0]
    V, Na, Nr = prod.shape
    cam_u = _unbatch_cams(cams)
    cam_b = {k: v.unsqueeze(0) for k, v in cam_u.items()}
    r, c = project_points_shared(points.to(device), cam_b)
    r = r[0]
    c = c[0]
    inside = (r >= 1.0) & (r <= Nr) & (c >= 1.0) & (c <= Na)
    vals = []
    for v in range(V):
        s = sample_single_map(prod[v][None], r[v], c[v])[0]
        s = s * inside[v].to(s.dtype)
        vals.append(s)
    vals = torch.stack(vals, dim=0)
    return vals.mean(dim=0), vals


@torch.no_grad()
def auto_scene_bounds(images: torch.Tensor, masks: torch.Tensor,
                      cams: Dict[str, torch.Tensor],
                      target_voxel: float = 0.25,
                      max_dim: int = 96, max_voxels: int = 300000,
                      margin_voxels: float = 2.0,
                      active_rel: float = 0.15):
    if images.dim() == 5:
        imgs_np = images[0, :, 0].detach().cpu().numpy()
        na_t = cams["na"]
        nr_t = cams["nr"]
        cams_list_na = int(na_t[0, 0].item()) if na_t.dim() >= 2 else int(na_t[0].item())
        cams_list_nr = int(nr_t[0, 0].item()) if nr_t.dim() >= 2 else int(nr_t[0].item())
        rho_a_t, rho_r_t = cams["rho_a"], cams["rho_r"]
        rho_a = float(rho_a_t[0].min().item()) if rho_a_t.dim() >= 2 else float(rho_a_t.min().item())
        rho_r = float(rho_r_t[0].min().item()) if rho_r_t.dim() >= 2 else float(rho_r_t.min().item())
    else:
        cams_list_na = int(cams["na"][0].item())
        cams_list_nr = int(cams["nr"][0].item())
        rho_a = float(cams["rho_a"].min().item())
        rho_r = float(cams["rho_r"].min().item())
    half_x = 0.5 * cams_list_na * rho_a
    half_y = 0.5 * cams_list_nr * rho_r
    zmax = max(1.0, 0.5 * min(half_x, half_y))
    init_bounds = ((-half_x, half_x), (-half_y, half_y), (0.0, zmax))

    grid = snap_grid_size(init_bounds, target_voxel, max_voxels=max_voxels,
                          max_dim=max_dim)
    pts_np, _ = make_grid_centers(init_bounds, grid)
    pts = torch.from_numpy(pts_np).to(images.device)
    scores, _ = energy_backproject_scores(pts, images, masks, cams)
    sc = scores.detach().cpu().numpy()
    smax = float(sc.max()) if sc.size else 0.0
    if smax <= 1e-8:
        return init_bounds, grid, {"active_voxels": 0, "max_score": 0.0}
    thr = max(0.01, float(active_rel) * smax)
    sel = sc > thr
    if int(sel.sum()) < 4:
        sel = sc >= np.sort(sc)[-min(8, sc.size)]
    p = pts_np[sel]
    lo = np.array([b[0] for b in init_bounds], dtype=np.float64)
    hi = np.array([b[1] for b in init_bounds], dtype=np.float64)
    vox = (hi - lo) / np.array(grid, dtype=np.float64)
    bmin = np.maximum(p.min(axis=0) - margin_voxels * vox, lo)
    bmax = np.minimum(p.max(axis=0) + margin_voxels * vox, hi)
    bmin[2] = lo[2]
    bounds = tuple((float(bmin[i]), float(bmax[i])) for i in range(3))
    info = {
        "init_bounds": init_bounds, "init_grid": grid,
        "max_score": smax, "active_voxels": int(sel.sum()),
        "threshold": float(thr),
    }
    return bounds, grid, info


# ---------------------------------------------------------------------------
# 通用候选集剥离（最近邻像素 + 增量 CSR 更新 + 立方体 footprint 擦除）
# ---------------------------------------------------------------------------
def _project_np(pts_np, cam_np):
    pts_np = np.asarray(pts_np, dtype=np.float64).reshape(-1, 3)
    M, rho_r, rho_a, r_off, c_off = cam_np
    V = M.shape[0]
    N = pts_np.shape[0]
    r_all = np.empty((V, N), dtype=np.float64)
    c_all = np.empty((V, N), dtype=np.float64)
    for v in range(V):
        pr = pts_np @ M[v, :, :3].T + M[v, :, 3][None, :]
        xr, yr, zr = pr[:, 0], pr[:, 1], pr[:, 2]
        rmin = np.sqrt(yr * yr + zr * zr + 1e-12)
        r_all[v] = rmin / rho_r[v] + r_off[v]
        c_all[v] = xr / rho_a[v] + c_off[v]
    return r_all, c_all


def _peel_candidates(cand_pts, img_np, mask, cam_np, cam_tensors, device,
                     footprint_size, stop_energy_ratio, energy_floor_ratio,
                     first_energy_ref=None, total_energy_ref=None,
                     max_points=6000, max_outer_loops=8000,
                     octree_levels=0, octree_cell=0.0,
                     octree_bounds=None, octree_min_gain=0.02,
                     verbose=False):
    """在给定候选点集上做最近邻像素能量 argmax + 增量掩膜剥离。

    mask 会被原地更新（bool [V,Na,Nr]）。返回本层选中的点、能量及更新后的状态。
    """
    t0 = _time.time()
    V, Na, Nr = img_np.shape
    cand_pts = np.asarray(cand_pts, dtype=np.float64).reshape(-1, 3)
    G = len(cand_pts)
    if total_energy_ref is None:
        total_energy_ref = float(sum((img_np[v] * mask[v]).sum() for v in range(V)))
    E = float(sum((img_np[v] * mask[v]).sum() for v in range(V)))
    if G == 0 or E <= 0:
        return {
            "points": np.zeros((0, 3), dtype=np.float64),
            "energies": np.zeros((0,), dtype=np.float64),
            "first_energy_ref": first_energy_ref,
            "remaining_energy": E,
            "history": [],
            "time_s": _time.time() - t0,
        }
    r_all, c_all = _project_np(cand_pts, cam_np)
    rho_r, rho_a, r_off, c_off = cam_np[1], cam_np[2], cam_np[3], cam_np[4]
    # 与 torch.round 对齐（round-half-to-even），保持与旧版物理核心一致
    ri = np.round(r_all).astype(np.int64)
    ci = np.round(c_all).astype(np.int64)
    inside = (r_all >= 0.5) & (r_all <= Nr + 0.5) & (c_all >= 0.5) & (c_all <= Na + 0.5)
    ri = np.clip(ri, 1, Nr) - 1
    ci = np.clip(ci, 1, Na) - 1
    pix_idx = ci * Nr + ri  # [V,G] 0-based

    orders, offsets, counts = [], [], []
    g_energy = np.zeros(G, dtype=np.float64)
    for v in range(V):
        valid = inside[v]
        pid = pix_idx[v]
        img_flat = img_np[v].reshape(-1)
        mask_flat = mask[v].reshape(-1)
        g_energy += img_flat[pid] * valid * mask_flat[pid]
        idx_valid = np.nonzero(valid)[0]
        pid_v = pid[idx_valid]
        ordv = np.argsort(pid_v, kind="stable")
        orders.append(idx_valid[ordv].astype(np.int32))
        cntv = np.bincount(pid_v, minlength=Na * Nr).astype(np.int32)
        counts.append(cntv)
        offsets.append(np.concatenate([[0], np.cumsum(cntv)]))

    mv = np.asarray(footprint_size, dtype=np.float64).reshape(-1)
    if mv.size == 1:
        mv = np.repeat(mv, 3)
    corner_off = np.array([[dx, dy, dz] for dx in (-0.5, 0.5)
                           for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)],
                          dtype=np.float64)
    pts_out, eng_out, hist = [], [], []
    # 当前掩膜下的最近邻像素能量（用于八叉树局部细化）
    def nearest_energy(pts):
        rr, cc = _project_np(pts, cam_np)
        rii = np.round(rr).astype(np.int64)
        cii = np.round(cc).astype(np.int64)
        ins = (rr >= 0.5) & (rr <= Nr + 0.5) & (cc >= 0.5) & (cc <= Na + 0.5)
        rii = np.clip(rii, 1, Nr) - 1
        cii = np.clip(cii, 1, Na) - 1
        pid = cii * Nr + rii
        tot = np.zeros(pts.shape[0], dtype=np.float64)
        for v in range(V):
            img_flat = img_np[v].reshape(-1)
            mask_flat = mask[v].reshape(-1)
            tot += img_flat[pid[v]] * ins[v] * mask_flat[pid[v]]
        return tot

    for outer in range(int(max_outer_loops)):
        if len(pts_out) >= int(max_points):
            break
        if E <= float(stop_energy_ratio) * total_energy_ref:
            break
        gi = int(np.argmax(g_energy))
        e_val = float(g_energy[gi])
        if e_val <= 0:
            break
        if first_energy_ref is None:
            first_energy_ref = e_val
        if energy_floor_ratio and energy_floor_ratio > 0 and e_val < float(energy_floor_ratio) * first_energy_ref:
            break
        p = cand_pts[gi]
        # 在线八叉树局部细化：在当前剩余掩膜上对选中粗体素区域做 N 轮 2×2×2 细分
        if int(octree_levels) > 0 and float(octree_cell) > 0:
            cur = p.copy()
            cell = float(octree_cell)
            cur_e = e_val
            for _lvl in range(int(octree_levels)):
                offs = np.array([[dx, dy, dz]
                                 for dx in (-cell / 4.0, cell / 4.0)
                                 for dy in (-cell / 4.0, cell / 4.0)
                                 for dz in (-cell / 4.0, cell / 4.0)],
                                dtype=np.float64)
                ch = cur[None, :] + offs
                if octree_bounds is not None:
                    lo_b = np.array([b[0] for b in octree_bounds], dtype=np.float64)
                    hi_b = np.array([b[1] for b in octree_bounds], dtype=np.float64)
                    ok = ((ch >= lo_b[None, :]) & (ch <= hi_b[None, :])).all(axis=1)
                    if ok.any():
                        ch = ch[ok]
                e_ch = nearest_energy(ch)
                j = int(np.argmax(e_ch))
                # 仅当子体素带来明显能量提升时才移动，避免在平台区抖动
                if float(e_ch[j]) > cur_e * (1.0 + float(octree_min_gain)) + 1e-9:
                    cur = ch[j]
                    cur_e = float(e_ch[j])
                cell *= 0.5
            p = cur
            e_val = cur_e
        pts_out.append(p)
        eng_out.append(e_val)
        hist.append((len(pts_out), E / max(total_energy_ref, 1e-12)))
        # 擦除立方体 footprint 的投影包围盒
        corners = p[None, :] + corner_off * mv[None, :]
        rc, cc = _project_np(corners, cam_np)
        for v in range(V):
            ri_v = np.floor(rc[v] + 0.5).astype(int)
            ci_v = np.floor(cc[v] + 0.5).astype(int)
            rmin = max(1, int(ri_v.min()))
            rmax = min(Nr, int(ri_v.max()))
            cmin = max(1, int(ci_v.min()))
            cmax = min(Na, int(ci_v.max()))
            if rmax < rmin or cmax < cmin:
                continue
            sub = mask[v][cmin - 1:cmax, rmin - 1:rmax]
            if not sub.any():
                continue
            cs, rs = np.nonzero(sub)
            cs = cs + (cmin - 1)
            rs = rs + (rmin - 1)
            pids = cs * Nr + rs
            img_flat = img_np[v].reshape(-1)
            E -= float(img_np[v][cs, rs].sum())
            mask[v][cs, rs] = False
            offv = offsets[v]
            cntv = counts[v]
            ordv = orders[v]
            for pid in pids:
                a = offv[pid]
                b = offv[pid + 1]
                if b > a:
                    g_energy[ordv[a:b]] -= img_flat[pid]
        if verbose and (outer + 1) % 500 == 0:
            print("[peel] N=%d E/E0=%.3f" % (len(pts_out), E / max(total_energy_ref, 1e-12)))
    return {
        "points": np.asarray(pts_out, dtype=np.float64).reshape(-1, 3),
        "energies": np.asarray(eng_out, dtype=np.float64),
        "first_energy_ref": first_energy_ref,
        "remaining_energy": E,
        "history": hist,
        "time_s": _time.time() - t0,
    }


def _cam_numpy(cams: Dict[str, torch.Tensor]):
    cu = _unbatch_cams(cams)
    M = cu["M"].detach().cpu().numpy().astype(np.float64)
    if M.ndim == 4:
        M = M[0]
    rho_r = cu["rho_r"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    rho_a = cu["rho_a"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    r_off = cu["r_off"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    c_off = cu["c_off"].detach().cpu().numpy().astype(np.float64).reshape(-1)
    return (M, rho_r, rho_a, r_off, c_off)


def _default_min_voxel_size(cams: Dict[str, torch.Tensor]) -> float:
    cu = _unbatch_cams(cams)
    rho_r = float(cu["rho_r"].min().item())
    rho_a = float(cu["rho_a"].min().item())
    pixel = 0.5 * (rho_r + rho_a)
    return float(min(0.05, max(0.02, 0.5 * pixel)))


def default_min_voxel_size(cams: Dict[str, torch.Tensor]) -> float:
    return _default_min_voxel_size(cams)


# ---------------------------------------------------------------------------
# 物理重建：粗网格 + 由粗到细活跃区域八叉树细化
# ---------------------------------------------------------------------------
def physics_reconstruct(images: torch.Tensor, masks: torch.Tensor,
                        cams: Dict[str, torch.Tensor],
                        bounds=None, min_voxel_size: Optional[float] = None,
                        stop_energy_ratio: float = 0.05,
                        energy_floor_ratio: float = 0.10,
                        max_points: int = 6000,
                        max_outer_loops: int = 8000,
                        octree_levels: int = 1,
                        octree_min_gain: float = 0.02,
                        coarse_stop_energy_ratio: Optional[float] = None,
                        fine_energy_floor_ratio: float = 0.02,
                        dedupe_radius_factor: float = 0.25,
                        verbose: bool = False):
    """Training-free 物理重建：自动边界 → 粗网格能量剥离 → 活跃区域八叉树细化。

    octree_levels=0 时为原始单层网格 argmax 版本；
    octree_levels=N 时，每选中一个粗网格点，就在其所在粗体素（边长 step）内
    在当前剩余掩膜上做 N 轮 2×2×2 八叉树局部细化（子体素边长 step/2^N），
    只有子体素能量相对当前点提升超过 octree_min_gain 才移动，避免在平台区抖动。
    """
    t0 = _time.time()
    if bounds is None:
        bounds, _, _ = auto_scene_bounds(images, masks, cams)
    if min_voxel_size is None:
        min_voxel_size = default_min_voxel_size(cams)
    mv = (float(min_voxel_size),) * 3

    img = images[0, :, 0] if images.dim() == 5 else images[:, 0]
    mk = masks[0, :, 0] if masks.dim() == 5 else masks[:, 0]
    img_np = img.detach().float().cpu().numpy().astype(np.float64)
    mask0 = mk.detach().cpu().numpy().astype(bool)
    mask = mask0.copy()
    V, Na, Nr = img_np.shape
    cam_np = _cam_numpy(cams)
    device = images.device
    cu = _unbatch_cams(cams)
    cam_tensors = {k: v.to(device) for k, v in cu.items()}

    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    span = hi - lo
    step = float(np.max(mv) * 3.0)
    step = min(step, float(span.max()) * 0.05)
    step = max(step, 1e-4)
    while True:
        n_est = np.prod(np.maximum(np.ceil(span / step), 1))
        if n_est <= 1_200_000:
            break
        step *= 1.25
    axes = [np.arange(lo[d], hi[d] + 1e-9, step) for d in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    grid_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    E0 = float(sum((img_np[v] * mask0[v]).sum() for v in range(V)))

    levels = int(max(0, octree_levels))

    # 全局粗网格剥离；当 octree_levels>0 时，每个选中粗点在其所在粗体素内
    # 立即在当前剩余掩膜上做 N 轮 2×2×2 八叉树局部细化（在线细化，等价于
    # 对每个候选体素区域在正确的残差状态下细化）。
    res0 = _peel_candidates(
        grid_pts, img_np, mask, cam_np, cam_tensors, device, mv,
        stop_energy_ratio=stop_energy_ratio,
        energy_floor_ratio=energy_floor_ratio,
        first_energy_ref=None, total_energy_ref=E0,
        max_points=max_points, max_outer_loops=max_outer_loops,
        octree_levels=levels, octree_cell=step, octree_bounds=bounds,
        octree_min_gain=octree_min_gain,
        verbose=verbose,
    )
    pts = res0["points"]
    engs = res0["energies"]
    E = res0["remaining_energy"]
    history = list(res0["history"])
    level_info = [{
        "level": 0, "candidates": int(len(grid_pts)),
        "selected": int(len(pts)), "footprint": float(np.mean(mv)),
        "cell": float(step), "octree_levels": int(levels),
        "residual_energy_ratio": E / max(E0, 1e-12),
        "time_s": res0["time_s"],
    }]

    # 可选去重：仅当存在八叉树细化时合并极近点
    if levels > 0 and len(pts) > 1 and dedupe_radius_factor > 0:
        from scipy.spatial import cKDTree
        fine_cell = step / (2 ** levels)
        radius = float(dedupe_radius_factor) * fine_cell
        tree = cKDTree(pts)
        keep = []
        removed = np.zeros(len(pts), dtype=bool)
        order = np.argsort(engs)[::-1]
        for i in order:
            if removed[i]:
                continue
            keep.append(i)
            for j in tree.query_ball_point(pts[i], r=radius):
                if j != i:
                    removed[j] = True
        keep = np.asarray(sorted(keep), dtype=np.int64)
        pts = pts[keep]
        engs = engs[keep]

    init_per_view = np.array([float((img_np[v] * mask0[v]).sum()) for v in range(V)],
                             dtype=np.float64)
    res_per_view = np.array([float((img_np[v] * mask[v]).sum()) for v in range(V)],
                            dtype=np.float64)
    return {
        "points": pts,
        "energies": engs,
        "residual_energy_ratio": E / max(E0, 1e-12),
        "initial_energy": E0,
        "remaining_energy": E,
        "initial_energy_per_view": init_per_view,
        "residual_energy_per_view": res_per_view,
        "initial_mask": mask0.copy(),
        "residual_mask": mask.copy(),
        "grid_points": int(len(grid_pts)),
        "step": float(step),
        "bounds": bounds,
        "min_voxel_size": tuple(float(x) for x in mv),
        "voxel_size": float(min_voxel_size),
        "octree_levels": int(levels),
        "levels": level_info,
        "history": history,
        "time_s": _time.time() - t0,
    }



