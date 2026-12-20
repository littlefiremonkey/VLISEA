# -*- coding: utf-8 -*-
"""VLISEA: SAR 多视图三维重建核心包 / VLISEA: SAR multi-view 3D reconstruction core package.

中文：几何投影、training-free 物理重建与评测工具。
English: Geometry projection, training-free physics reconstruction, and evaluation tools.

参考文献 / References:
  [1] Y. Liu et al., "3-D Reconstruction of Ship Targets With Complex Motion by
      Single-Channel Synthetic Aperture Radar," IEEE TGRS, 2026.
      https://doi.org/10.1109/TGRS.2026.3691997
  完整引用格式见项目根目录 REFERENCES.md / See REFERENCES.md for full citation formats.
"""

from .geometry import Camera, project_points_np, camera_tensors

__all__ = ["Camera", "project_points_np", "camera_tensors"]
