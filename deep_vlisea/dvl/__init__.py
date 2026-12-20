# -*- coding: utf-8 -*-
"""VLISEA 多视角 SAR 三维重建核心包（几何投影、training-free 物理重建与评测工具）。

参考文献:
  [1] Y. Liu et al., "3-D Reconstruction of Ship Targets With Complex Motion by
      Single-Channel Synthetic Aperture Radar," IEEE TGRS, 2026.
      https://doi.org/10.1109/TGRS.2026.3691997
  完整引用格式见项目根目录 REFERENCES.md。
"""

from .geometry import Camera, project_points_np, camera_tensors

__all__ = ["Camera", "project_points_np", "camera_tensors"]
