# -*- coding: utf-8 -*-
"""真实 SAR-CAD renders / SAR-GS legacy 数据加载（与 MATLAB load_sar_images.m 对齐）。
Real SAR-CAD renders / SAR-GS legacy data loading (aligned with MATLAB load_sar_images.m).

参考文献 / References:
  [2] A. Li et al., "SAR-GS: Gaussian Splatting based SAR Images Rendering and
      Target Reconstruction," arXiv:2506.21633, 2025.
      https://arxiv.org/abs/2506.21633
  [3] T. D. Ross et al., "Standard SAR ATR Evaluation Experiments Using the
      MSTAR Public Release Data Set," Proc. SPIE, vol. 3370, pp. 566-573, 1998.
      https://doi.org/10.1117/12.321859
  引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。
"""

import os
import re
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from .geometry import Camera

_RENDER_RE = re.compile(
    r"_inc(?P<inc>n?[0-9.]+)_trk(?P<trk>n?[0-9.]+)_az(?P<az>n?[0-9.]+)_"
    r"(?P<w>\d+)x(?P<h>\d+)_(?P<res>[0-9.]+)m_cos(?P<att>[0-9.]+)\.png$",
    re.IGNORECASE,
)
_LEGACY_RE = re.compile(
    r"^inc_(?P<inc>n?[0-9.eE+-]+)-track_(?P<trk>n?[0-9.eE+-]+)-"
    r"height_(?P<height>[0-9.eE+-]+)-squint_(?P<az>n?[0-9.eE+-]+)-"
    r"rr_(?P<rr>[0-9.eE+-]+)-ar_(?P<ar>[0-9.eE+-]+)\.png$",
    re.IGNORECASE,
)


def _parse_signed(txt: str) -> float:
    txt = str(txt).strip()
    if txt.lower().startswith("n"):
        return -float(txt[1:])
    return float(txt)


def parse_render_filename(name: str) -> Optional[Dict]:
    m = _RENDER_RE.search(name)
    if m:
        d = m.groupdict()
        return {
            "source_format": "sar_cad_renders",
            "incidence": _parse_signed(d["inc"]),
            "track": _parse_signed(d["trk"]),
            "azimuth": _parse_signed(d["az"]),
            "width": int(d["w"]), "height": int(d["h"]),
            "range_res": float(d["res"]), "azimuth_res": float(d["res"]),
            "altitude": 10000.0,
            "att_power": float(d["att"]),
        }
    m = _LEGACY_RE.match(name)
    if m:
        d = m.groupdict()
        return {
            "source_format": "legacy",
            "incidence": _parse_signed(d["inc"]),
            "track": _parse_signed(d["trk"]),
            "azimuth": _parse_signed(d["az"]),
            "altitude": float(d["height"]),
            "range_res": float(d["rr"]), "azimuth_res": float(d["ar"]),
            "att_power": 2.0,
        }
    return None


def load_real_dataset(folder: str, default_altitude: float = 10000.0,
                      remove_background: bool = True,
                      normalize: bool = True) -> Dict:
    """加载目录内全部 SAR renders，返回 images [V,Na,Nr] 与 cameras。"""
    files = sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(".png") and parse_render_filename(f) is not None
    )
    if not files:
        raise FileNotFoundError("目录中未找到可解析的 SAR 图像: %s" % folder)

    images: List[np.ndarray] = []
    cams: List[Camera] = []
    names: List[str] = []
    metas: List[Dict] = []

    for fname in files:
        info = parse_render_filename(fname)
        path = os.path.join(folder, fname)
        img = np.asarray(Image.open(path).convert("L"), dtype=np.float32)

        if info["source_format"] == "sar_cad_renders":
            img = np.ascontiguousarray(img.T)  # [Nr,Na] -> [Na,Nr]

        if remove_background:
            if info["source_format"] == "sar_cad_renders":
                vals, counts = np.unique(img, return_counts=True)
                bg = float(vals[int(np.argmax(counts))])
            else:
                bg = float(np.median(img))
            if bg > 0:
                img = np.maximum(img - bg, 0.0)

        if normalize:
            mx = float(img.max())
            if mx > 0:
                img = img / mx

        na, nr = img.shape
        images.append(img)
        names.append(fname)
        metas.append(info)
        cams.append(Camera(
            incidence_angle=info["incidence"],
            azimuth_angle=info["azimuth"],
            track_angle=info["track"],
            altitude=float(info.get("altitude", default_altitude)),
            range_resolution=info["range_res"],
            azimuth_resolution=info["azimuth_res"],
            range_samples=int(nr),
            azimuth_samples=int(na),
            name=fname,
        ))

    shapes = set(im.shape for im in images)
    if len(shapes) > 1:
        raise ValueError("同一数据集中图像尺寸不一致: %s" % shapes)

    return {
        "images": np.stack(images, axis=0),
        "cameras": cams,
        "names": names,
        "metas": metas,
        "source_format": metas[0]["source_format"],
    }
