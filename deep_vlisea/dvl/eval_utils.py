# -*- coding: utf-8 -*-
"""数据集配置、参考点云加载与评测指标工具（供 VLISEA 评估使用）。
Dataset configuration, reference point-cloud loading, and evaluation metrics
(for VLISEA evaluation).
"""

import csv
import os
import sys

import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

THIS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISEA_DIR = os.path.dirname(THIS_DIR)
# 外部参考数据路径可通过环境变量覆盖，避免绑定到某一台机器
SARCAD_ROOT = os.environ.get("VLISEA_SARCAD_ROOT", r"C:\Users\刘\Desktop\SAR-CAD")
if SARCAD_ROOT not in sys.path:
    sys.path.insert(0, SARCAD_ROOT)

RENDERS_ROOT = os.path.join(SARCAD_ROOT, "renders")
RESULT_DIR = os.path.join(ISEA_DIR, "Result_Saved")
SARGS_DATA = os.environ.get(
    "VLISEA_SARGS_DATA",
    r"C:\Users\刘\Desktop\大论文相关\大论文code\第五章\sar_gs_261208\data")

SARCAD_DATASETS = {
    "lamborgini": {
        "folder": os.path.join(RENDERS_ROOT, "lamborgini"),
        "bounds": ((-1.6, 1.6), (-3.2, 2.9), (0.0, 1.6)),
        "cad_name": "lamborgini", "preprocess": True,
        "mat": "renders_lamborgini.mat",
    },
    "T72": {
        "folder": os.path.join(RENDERS_ROOT, "T72"),
        "bounds": ((-4.5, 3.0), (-1.6, 1.6), (0.0, 2.3)),
        "cad_name": "T72", "preprocess": False,
        "mat": "renders_T72.mat",
    },
    "Burke": {
        "folder": os.path.join(RENDERS_ROOT, "Burke"),
        "bounds": ((-1.0, 1.0), (-5.3, 5.1), (0.0, 2.5)),
        "cad_name": "Burke", "preprocess": False,
        "mat": "renders_Burke.mat",
    },
    "motorcycle": {
        "folder": os.path.join(RENDERS_ROOT, "摩托车"),
        "bounds": ((-0.8, 0.8), (-1.7, 1.6), (0.0, 1.8)),
        "cad_name": "motorcycle", "preprocess": True,
        "mat": "renders_motorcycle.mat",
    },
}

GROUPS = {
    "sargs": {
        "bounds": ((-3.0, 3.0), (-10.5, 10.5), (0.0, 5.0)),
        "datasets": {
            "boker": {
                "folder": os.path.join(SARGS_DATA, "DATA_boker"),
                "ref": os.path.join(SARGS_DATA, "参考真值几何点云结果",
                                    "Burke_4060_gaussian_positions.mat"),
                "eval_bounds": ((-2.5, 2.5), (-10.5, 10.5), (0.0, 5.0)),
                "isea_mat": "boke-0.1-1000.mat",
            },
            "T72": {
                "folder": os.path.join(SARGS_DATA, "DATA_RaySAR_T72"),
                "ref": os.path.join(SARGS_DATA, "参考真值几何点云结果",
                                    "T72_4060_gaussian_positions.mat"),
                "eval_bounds": ((-3.0, 3.0), (-5.5, 5.5), (0.0, 4.0)),
                "isea_mat": "T72-0.1.mat",
            },
            "ticon": {
                "folder": os.path.join(SARGS_DATA, "DATA_ticon_all"),
                "ref": os.path.join(SARGS_DATA, "参考真值几何点云结果",
                                    "Tikon_4060_gaussian_positions.mat"),
                "eval_bounds": ((-2.5, 2.5), (-10.5, 10.5), (0.0, 5.0)),
                "isea_mat": "tikon-0.1.mat",
            },
        },
    },
    "sarcad": {
        "bounds": ((-4.5, 3.0), (-5.3, 5.1), (0.0, 2.5)),
        "datasets": {k: dict(v) for k, v in SARCAD_DATASETS.items()},
    },
}


# ---------------------------------------------------------------------------
# 参考真值 / CAD 点云
# ---------------------------------------------------------------------------
def sample_surface(V, F, n=120000, seed=0):
    rng = np.random.default_rng(seed)
    tri = V[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    total = float(area.sum())
    if total <= 0:
        return V[:min(n, len(V))]
    cdf = np.cumsum(area) / total
    ids = np.searchsorted(cdf, rng.random(n), side="right").clip(0, len(F) - 1)
    u = rng.random(n)
    v = rng.random(n)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    w0 = 1.0 - u - v
    return (w0[:, None] * tri[ids, 0] + u[:, None] * tri[ids, 1]
            + v[:, None] * tri[ids, 2])


def load_cad(dataset, preprocess):
    from sarcad.core.io import read_stl
    from sarcad.sim.renderer import preprocess as preprocess_tris

    stl_name = {
        "lamborgini": "lamborgini_aventador.stl",
        "T72": "T72_renders.stl",
        "Burke": "Burke.stl",
        "motorcycle": "摩托车.stl",
    }[dataset]
    tris = read_stl(os.path.join(SARCAD_ROOT, "preprocessed", stl_name))
    if preprocess:
        tris, _, _, _ = preprocess_tris(tris.copy(), center_mode="centroid",
                                         normal_mode="auto")
    V = tris.reshape(-1, 3)
    F = np.arange(len(V), dtype=np.int64).reshape(-1, 3)
    return V, F


def load_ref_points(path):
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "gaussian_positions" in d:
        return np.asarray(d["gaussian_positions"], dtype=np.float64).reshape(-1, 3)
    for k in ("pts", "points", "xyz"):
        if k in d:
            return np.asarray(d[k], dtype=np.float64).reshape(-1, 3)
    raise KeyError("未找到参考点云: %s" % path)


def get_ref_points(group, name, cfg, cad_samples=120000):
    if group == "sargs":
        return load_ref_points(cfg["ref"])
    V, F = load_cad(cfg["cad_name"], cfg["preprocess"])
    return sample_surface(V, F, n=cad_samples, seed=42)


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------
def compute_metrics_sargs(pred, ref):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 3)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1, 3)
    if len(pred) == 0:
        return {"n_points": 0, "chamfer_l1": float("nan"),
                "recon2ref_mean_m": float("nan"), "ref2recon_mean_m": float("nan"),
                "precision_0.25": 0.0, "recall_0.25": 0.0, "f1_0.25": 0.0,
                "f1_0.1": 0.0, "f1_0.5": 0.0, "coverage_0.20": 0.0}
    d_p2r, _ = cKDTree(ref).query(pred)
    d_r2p, _ = cKDTree(pred).query(ref)
    out = {
        "n_points": int(len(pred)),
        "chamfer_l1": float(0.5 * (d_p2r.mean() + d_r2p.mean())),
        "chamfer_l2": float(0.5 * ((d_p2r ** 2).mean() + (d_r2p ** 2).mean())),
        "recon2ref_mean_m": float(d_p2r.mean()),
        "ref2recon_mean_m": float(d_r2p.mean()),
        "coverage_0.20": float((d_r2p <= 0.20).mean()),
    }
    for th in (0.1, 0.25, 0.5):
        p = float((d_p2r <= th).mean())
        r = float((d_r2p <= th).mean())
        out["precision_%.2f" % th] = p
        out["recall_%.2f" % th] = r
        out["f1_%.2f" % th] = 2.0 * p * r / max(p + r, 1e-12)
    return out


def bbox_iou(a_min, a_max, b_min, b_max):
    lo = np.maximum(a_min, b_min)
    hi = np.minimum(a_max, b_max)
    inter = np.prod(np.clip(hi - lo, 0.0, None))
    va = np.prod(np.clip(a_max - a_min, 0.0, None))
    vb = np.prod(np.clip(b_max - b_min, 0.0, None))
    return float(inter / max(va + vb - inter, 1e-12))


def evaluate_prediction(pred, cad_pts, cad_min, cad_max):
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 3)
    if len(pred) == 0:
        return {
            "n_points": 0, "recon2cad_mean_m": float("nan"),
            "recon2cad_median_m": float("nan"), "recon2cad_p90_m": float("nan"),
            "recon_inlier_0.10m": 0.0, "recon_inlier_0.20m": 0.0,
            "cad2recon_mean_m": float("nan"), "cad_coverage_0.10m": 0.0,
            "cad_coverage_0.20m": 0.0, "cad_coverage_0.50m": 0.0,
            "chamfer_sym_mean_m": float("nan"), "bbox_iou": 0.0,
        }
    tree_cad = cKDTree(cad_pts)
    d_p2c, _ = tree_cad.query(pred, k=1)
    tree_pred = cKDTree(pred)
    d_c2p, _ = tree_pred.query(cad_pts, k=1)
    pmin, pmax = pred.min(0), pred.max(0)
    return {
        "n_points": int(len(pred)),
        "recon2cad_mean_m": float(d_p2c.mean()),
        "recon2cad_median_m": float(np.median(d_p2c)),
        "recon2cad_p90_m": float(np.percentile(d_p2c, 90)),
        "recon_inlier_0.10m": float((d_p2c <= 0.10).mean()),
        "recon_inlier_0.20m": float((d_p2c <= 0.20).mean()),
        "cad2recon_mean_m": float(d_c2p.mean()),
        "cad_coverage_0.10m": float((d_c2p <= 0.10).mean()),
        "cad_coverage_0.20m": float((d_c2p <= 0.20).mean()),
        "cad_coverage_0.50m": float((d_c2p <= 0.50).mean()),
        "chamfer_sym_mean_m": float(d_p2c.mean() + d_c2p.mean()),
        "bbox_iou": bbox_iou(pmin, pmax, cad_min, cad_max),
    }


def filter_bounds(pts, bounds):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    return pts[((pts >= lo[None, :]) & (pts <= hi[None, :])).all(axis=1)]


def unify_metrics(group, m):
    if group == "sargs":
        return {
            "n_points": int(m.get("n_points", 0)),
            "chamfer": float(m.get("chamfer_l1", float("nan"))),
            "coverage@0.20": float(m.get("coverage_0.20", float("nan"))),
            "quality": float(m.get("f1_0.25", float("nan"))),
            "time_s": m.get("time_s", m.get("elapsed_s", float("nan"))),
            "residual_energy_ratio": m.get("residual_energy_ratio", float("nan")),
        }
    return {
        "n_points": int(m.get("n_points", 0)),
        "chamfer": float(m.get("chamfer_sym_mean_m", float("nan"))),
        "coverage@0.20": float(m.get("cad_coverage_0.20m", float("nan"))),
        "quality": float(m.get("recon_inlier_0.10m", float("nan"))),
        "recon2cad": float(m.get("recon2cad_mean_m", float("nan"))),
        "time_s": m.get("time_s", m.get("elapsed_s", float("nan"))),
        "residual_energy_ratio": m.get("residual_energy_ratio", float("nan")),
    }


# ---------------------------------------------------------------------------
# ISEA（原始对比方法）结果加载 / Load ISEA (original baseline) results
# ---------------------------------------------------------------------------
def load_isea_points_sarcad(mat_name):
    path = os.path.join(RESULT_DIR, mat_name)
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    return np.asarray(d["pts"], dtype=np.float64).reshape(-1, 3)


def load_isea_points_sargs(mat_name):
    path = os.path.join(SARGS_DATA, "ISEA-Result_Saved", mat_name)
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    return np.asarray(d["pts"], dtype=np.float64).reshape(-1, 3)


def load_isea_metrics_sarcad():
    path = os.path.join(RESULT_DIR, "renders_experiment_summary.csv")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            out[row["dataset"]] = {
                k: float(row[k]) for k in [
                    "n_points", "elapsed_s", "recon2cad_mean_m", "recon2cad_median_m",
                    "recon_inlier_0.10m", "recon_inlier_0.20m", "cad_coverage_0.10m",
                    "cad_coverage_0.20m", "cad_coverage_0.50m",
                    "chamfer_sym_mean_m", "bbox_iou",
                ]
            }
    return out
