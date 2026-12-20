# -*- coding: utf-8 -*-
"""结果图与点云保存工具 / Result-plotting and point-cloud saving utilities."""

import os

import numpy as np
import scipy.io as sio


def set_equal_3d_axes(ax, point_sets, margin_ratio: float = 0.04):
    """让 3D 坐标轴的 X/Y/Z 单位长度视觉等比例（等价 axis equal）。

    point_sets: 参与绘图的所有点云数组列表，用于计算统一数据范围。
    通过显式设置三轴 limits，并按三轴数据跨度设置 box_aspect，
    配合正交投影保证 1m 在三个轴上显示长度一致。
    """
    arrays = []
    for p in point_sets:
        if p is None:
            continue
        a = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        if len(a) > 0:
            arrays.append(a)
    if not arrays:
        ax.set_box_aspect((1.0, 1.0, 1.0))
        return
    all_pts = np.concatenate(arrays, axis=0)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = float(margin_ratio) * span
    lo = lo - pad
    hi = hi + pad
    span = hi - lo
    ax.set_xlim(float(lo[0]), float(hi[0]))
    ax.set_ylim(float(lo[1]), float(hi[1]))
    ax.set_zlim(float(lo[2]), float(hi[2]))
    ax.set_box_aspect((float(span[0]), float(span[1]), float(span[2])))
    try:
        ax.set_proj_type("ortho")
    except Exception:
        pass


def save_pts_mat(path: str, pts, **extra):
    """保存点云 .mat，变量名固定为 pts（[N,3]）；可附带 scores 等字段。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    data = {"pts": pts}
    for k, v in extra.items():
        if v is None:
            continue
        if isinstance(v, str):
            data[k] = v
        else:
            data[k] = np.asarray(v)
    sio.savemat(path, data)
