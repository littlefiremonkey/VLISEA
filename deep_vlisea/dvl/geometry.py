# -*- coding: utf-8 -*-
"""SAR 成像几何与可微投影采样 / SAR imaging geometry and differentiable projection sampling.

参考文献 / References:
  [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
      With Complex Motion by Single-Channel Synthetic Aperture Radar,"
      IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
      https://doi.org/10.1109/TGRS.2026.3691997
  IPP 斜距投影模型实现参考 SAR-GS 渲染器的公开公式。
  引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。

与 MATLAB 版本 sar_world_to_pixel.m / pso_vlisea.m 完全一致：
    beta  = asin(sin(theta) * cos(phi))
    Rc    = H / cos(beta)
    P_rad = [H tan(beta) sin(alpha), -H tan(beta) cos(alpha), H]^T
    R     = [[ca, sa, 0],
             [cb*sa, -cb*ca, -sb],
             [-sb*sa, sb*ca, -cb]]
    M     = [R, -R P_rad]
    r     = sqrt(Yr^2 + Zr^2) / rho_r + Nr/2 - Rc/rho_r   (1-based, 距离向列)
    c     = Xr / rho_a + Na/2                              (1-based, 方位向行)

图像内部统一采用 MATLAB 约定：[Na(方位向行), Nr(距离向列)]，
因此 torch 图像张量形状为 [..., H=Na, W=Nr]，grid_sample 中
x 对应距离向 r，y 对应方位向 c。
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Camera:
    incidence_angle: float
    azimuth_angle: float
    track_angle: float
    altitude: float
    range_resolution: float
    azimuth_resolution: float
    range_samples: int      # Nr
    azimuth_samples: int    # Na
    name: str = ""

    def __post_init__(self):
        theta = math.radians(float(self.incidence_angle))
        phi = math.radians(float(self.azimuth_angle))
        alpha = math.radians(float(self.track_angle))
        sin_beta = math.sin(theta) * math.cos(phi)
        sin_beta = max(-1.0, min(1.0, sin_beta))
        self.beta = math.asin(sin_beta)
        self.Rc = float(self.altitude) / max(math.cos(self.beta), 1e-9)

        tan_beta = math.tan(self.beta)
        P_radar = np.array([
            self.altitude * tan_beta * math.sin(alpha),
            -self.altitude * tan_beta * math.cos(alpha),
            self.altitude,
        ], dtype=np.float64)
        ca, sa = math.cos(alpha), math.sin(alpha)
        cb, sb = math.cos(self.beta), math.sin(self.beta)
        R = np.array([
            [ca, sa, 0.0],
            [cb * sa, -cb * ca, -sb],
            [-sb * sa, sb * ca, -cb],
        ], dtype=np.float64)
        self.R = R
        self.P_radar = P_radar
        self.M = np.concatenate([R, (-R @ P_radar)[:, None]], axis=1)  # [3,4]
        self.r_off = self.range_samples / 2.0 - self.Rc / self.range_resolution
        self.c_off = self.azimuth_samples / 2.0

    @property
    def image_shape(self):
        return int(self.azimuth_samples), int(self.range_samples)

    def to_dict(self):
        return {
            "incidence_angle": float(self.incidence_angle),
            "azimuth_angle": float(self.azimuth_angle),
            "track_angle": float(self.track_angle),
            "altitude": float(self.altitude),
            "range_resolution": float(self.range_resolution),
            "azimuth_resolution": float(self.azimuth_resolution),
            "range_samples": int(self.range_samples),
            "azimuth_samples": int(self.azimuth_samples),
        }


def project_points_np(pts: np.ndarray, cam: Camera):
    """numpy 世界点投影，返回 1-based 的 (r, c)，与 MATLAB 完全一致。"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    pr = pts @ cam.M[:, :3].T + cam.M[:, 3]
    xr, yr, zr = pr[:, 0], pr[:, 1], pr[:, 2]
    rmin = np.sqrt(yr * yr + zr * zr + 1e-12)
    r = rmin / cam.range_resolution + cam.r_off
    c = xr / cam.azimuth_resolution + cam.c_off
    return r, c


def camera_tensors(cam: Camera, device="cpu"):
    """单个相机转为模型使用的张量字典（不含 batch 维）。"""
    return {
        "M": torch.tensor(cam.M, dtype=torch.float32, device=device),
        "r_off": torch.tensor(cam.r_off, dtype=torch.float32, device=device),
        "c_off": torch.tensor(cam.c_off, dtype=torch.float32, device=device),
        "rho_r": torch.tensor(cam.range_resolution, dtype=torch.float32, device=device),
        "rho_a": torch.tensor(cam.azimuth_resolution, dtype=torch.float32, device=device),
        "na": torch.tensor(cam.azimuth_samples, dtype=torch.float32, device=device),
        "nr": torch.tensor(cam.range_samples, dtype=torch.float32, device=device),
    }


def stack_cameras(cams: Sequence[Camera], device="cpu") -> Dict[str, torch.Tensor]:
    """一帧的多个视角相机 -> 堆叠张量（[V, ...]）。"""
    items = [camera_tensors(c, device=device) for c in cams]
    out = {}
    for k in items[0]:
        out[k] = torch.stack([it[k] for it in items], dim=0)
    out["view_mask"] = torch.ones(len(cams), dtype=torch.float32, device=device)
    return out


def project_points_shared(pts: torch.Tensor, cams: Dict[str, torch.Tensor]):
    """共享三维点 [N,3] 投影到一批相机 [B,V,...] -> r,c [B,V,N]（1-based）。"""
    M = cams["M"]  # [B,V,3,4]
    pr = torch.einsum("nj,bvkj->bvkn", pts, M[..., :3]) + M[..., 3].unsqueeze(-1)
    xr, yr, zr = pr[:, :, 0], pr[:, :, 1], pr[:, :, 2]
    rmin = torch.sqrt(yr * yr + zr * zr + 1e-12)
    r = rmin / cams["rho_r"][..., None] + cams["r_off"][..., None]
    c = xr / cams["rho_a"][..., None] + cams["c_off"][..., None]
    return r, c


def project_points_batch(pts: torch.Tensor, cams: Dict[str, torch.Tensor]):
    """逐样本三维点 [B,N,3] 投影到相机 [B,V,...] -> r,c [B,V,N]（1-based）。"""
    M = cams["M"]  # [B,V,3,4]
    pr = torch.einsum("bnj,bvkj->bvkn", pts, M[..., :3]) + M[..., 3].unsqueeze(-1)
    xr, yr, zr = pr[:, :, 0], pr[:, :, 1], pr[:, :, 2]
    rmin = torch.sqrt(yr * yr + zr * zr + 1e-12)
    r = rmin / cams["rho_r"][..., None] + cams["r_off"][..., None]
    c = xr / cams["rho_a"][..., None] + cams["c_off"][..., None]
    return r, c


def _normalize_coord(coord0: torch.Tensor, size: int, align_corners: bool):
    if size <= 1:
        return torch.zeros_like(coord0)
    if align_corners:
        return 2.0 * coord0 / (size - 1) - 1.0
    return 2.0 * (coord0 + 0.5) / size - 1.0


def sample_feature_maps(features: torch.Tensor, r: torch.Tensor, c: torch.Tensor,
                        clamp: bool = True, align_corners: bool = True):
    """在特征图上按 1-based (r,c) 双线性采样。

    features: [B,V,C,H,W]
    r, c:     [B,V,N]（1-based；r 对应 W 距离向，c 对应 H 方位向）
    返回:     [B,V,C,N]
    """
    B, V, C, H, W = features.shape
    outs = []
    for b in range(B):
        row_out = []
        for v in range(V):
            r0 = r[b, v] - 1.0
            c0 = c[b, v] - 1.0
            if clamp:
                r0 = r0.clamp(0.0, W - 1.0)
                c0 = c0.clamp(0.0, H - 1.0)
            gx = _normalize_coord(r0, W, align_corners)
            gy = _normalize_coord(c0, H, align_corners)
            grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
            padding = "border" if clamp else "zeros"
            samp = F.grid_sample(
                features[b:b + 1, v], grid, mode="bilinear",
                padding_mode=padding, align_corners=align_corners,
            )  # [1,C,N,1]
            row_out.append(samp[0, :, :, 0])
        outs.append(torch.stack(row_out, dim=0))  # [V,C,N]
    return torch.stack(outs, dim=0)


def sample_single_map(feature_map: torch.Tensor, r: torch.Tensor, c: torch.Tensor,
                      clamp: bool = True, align_corners: bool = True):
    """单视角特征图 [C,H,W] + 1-based r,c [N] -> [C,N]。"""
    C, H, W = feature_map.shape
    r0 = r - 1.0
    c0 = c - 1.0
    if clamp:
        r0 = r0.clamp(0.0, W - 1.0)
        c0 = c0.clamp(0.0, H - 1.0)
    gx = _normalize_coord(r0, W, align_corners)
    gy = _normalize_coord(c0, H, align_corners)
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    padding = "border" if clamp else "zeros"
    samp = F.grid_sample(
        feature_map[None], grid, mode="bilinear",
        padding_mode=padding, align_corners=align_corners,
    )
    return samp[0, :, :, 0]


def sample_single_map_strided(feature_map: torch.Tensor, r: torch.Tensor, c: torch.Tensor,
                              stride: int = 1, clamp: bool = True,
                              align_corners: bool = True):
    """在按 stride 面积池化得到的特征图上采样。

    特征图像素 j 对应原图 [j*stride, j*stride+stride-1] 的均值中心
    (j+0.5)*stride-0.5（0-based）。r,c 为原图 1-based 坐标。
    stride=1 时与 sample_single_map 完全等价。
    """
    C, H, W = feature_map.shape
    s = float(max(int(stride), 1))
    # 原图 0-based 坐标 r0=r-1 映射到特征图连续 0-based 坐标
    r0 = (r - 1.0 + 0.5) / s - 0.5
    c0 = (c - 1.0 + 0.5) / s - 0.5
    if clamp:
        r0 = r0.clamp(0.0, W - 1.0)
        c0 = c0.clamp(0.0, H - 1.0)
    gx = _normalize_coord(r0, W, align_corners)
    gy = _normalize_coord(c0, H, align_corners)
    grid = torch.stack([gx, gy], dim=-1).view(1, -1, 1, 2)
    padding = "border" if clamp else "zeros"
    samp = F.grid_sample(
        feature_map[None], grid, mode="bilinear",
        padding_mode=padding, align_corners=align_corners,
    )
    return samp[0, :, :, 0]
