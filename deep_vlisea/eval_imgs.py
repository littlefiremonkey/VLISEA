# -*- coding: utf-8 -*-
"""在本地 ``imgs/renders`` 全部数据集上运行 VLISEA 物理核心并生成结果。
Run the VLISEA physics core on all local ``imgs/renders`` datasets and generate results.

参考文献 / References:
  [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
      With Complex Motion by Single-Channel Synthetic Aperture Radar,"
      IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
      https://doi.org/10.1109/TGRS.2026.3691997
  [2] A. Li et al., "SAR-GS: Gaussian Splatting based SAR Images Rendering and
      Target Reconstruction," arXiv:2506.21633, 2025.
      https://arxiv.org/abs/2506.21633
  [3] T. D. Ross et al., "Standard SAR ATR Evaluation Experiments Using the
      MSTAR Public Release Data Set," Proc. SPIE, vol. 3370, 1998.
      https://doi.org/10.1117/12.321859
  引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。

对每个数据文件夹执行：
  1) 自适应预处理（robust_preprocess）
  2) 自动场景范围估计（auto_scene_bounds）
  3) 粗网格能量剥离 + 在线八叉树细化（physics_reconstruct）
  4) 若存在参考几何（CAD 表面采样点云 / SAR-GS 高斯真值点云），计算评测指标
  5) 保存点云 .mat、三维重建图、指标 CSV/JSON 与对比柱状图

用法:
    python eval_imgs.py [--out_dir results] [--octree_levels 1] [--device cuda]
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# 中英双语标题字体 / Bilingual figure font (Chinese + English)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ISEA_DIR = os.path.dirname(THIS_DIR)
for p in (THIS_DIR, ISEA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from dvl.eval_utils import (  # noqa: E402
    SARGS_DATA, compute_metrics_sargs, evaluate_prediction,
    load_cad, load_ref_points, sample_surface,
)
from dvl.geometry import stack_cameras  # noqa: E402
from dvl.isea_core import (  # noqa: E402
    auto_scene_bounds, physics_reconstruct, robust_preprocess,
)
from dvl.plot_utils import save_pts_mat, set_equal_3d_axes  # noqa: E402
from dvl.real_data import load_real_dataset  # noqa: E402

RENDERS_ROOT = os.path.join(ISEA_DIR, "imgs", "renders")

# kind:
#   cad   -> 参考为 CAD 模型表面采样点云（evaluate_prediction 指标）
#   sargs -> 参考为 SAR-GS 高斯真值点云（compute_metrics_sargs 指标）
#   none  -> 无三维参考，仅报告重建自身统计量
DATASETS = [
    {
        "key": "sarcad_lamborghini", "folder": "SAR-CAD_lamborgini",
        "display": "SAR-CAD Lamborghini", "kind": "cad",
        "cad_name": "lamborgini", "preprocess": True,
        "eval_bounds": ((-1.6, 1.6), (-3.2, 2.9), (0.0, 1.6)),
    },
    {
        "key": "sarcad_t72", "folder": "SAR-CAD_T72",
        "display": "SAR-CAD T72", "kind": "cad",
        "cad_name": "T72", "preprocess": False,
        "eval_bounds": ((-4.5, 3.0), (-1.6, 1.6), (0.0, 2.3)),
    },
    {
        "key": "sarcad_burke", "folder": "SAR-CAD_Burke",
        "display": "SAR-CAD Burke", "kind": "cad",
        "cad_name": "Burke", "preprocess": False,
        "eval_bounds": ((-1.0, 1.0), (-5.3, 5.1), (0.0, 2.5)),
    },
    {
        "key": "sarcad_motorcycle", "folder": "SAR-CAD_摩托车",
        "display": "SAR-CAD Motorcycle", "kind": "cad",
        "cad_name": "motorcycle", "preprocess": True,
        "eval_bounds": ((-0.8, 0.8), (-1.7, 1.6), (0.0, 1.8)),
    },
    {
        "key": "feko_burke", "folder": "FEKO_Burke",
        "display": "FEKO Burke", "kind": "sargs",
        "ref_file": "Burke_4060_gaussian_positions.mat",
        "eval_bounds": ((-2.5, 2.5), (-10.5, 10.5), (0.0, 5.0)),
    },
    {
        "key": "feko_ticon", "folder": "FEKO_Ticon",
        "display": "FEKO Ticon", "kind": "sargs",
        "ref_file": "Tikon_4060_gaussian_positions.mat",
        "eval_bounds": ((-2.5, 2.5), (-10.5, 10.5), (0.0, 5.0)),
    },
    {
        "key": "raysar_t72", "folder": "RaySAR_T72",
        "display": "RaySAR T72", "kind": "sargs",
        "ref_file": "T72_4060_gaussian_positions.mat",
        "eval_bounds": ((-3.0, 3.0), (-5.5, 5.5), (0.0, 4.0)),
    },
    {
        "key": "mstar_t72", "folder": "Mstar_T72",
        "display": "MSTAR T72 (real)", "kind": "none",
    },
]


def parse_args():
    p = argparse.ArgumentParser(description="本地 imgs/renders 全数据集评估")
    p.add_argument("--out_dir", default=os.path.join(THIS_DIR, "results"))
    p.add_argument("--stop_energy_ratio", type=float, default=0.05)
    p.add_argument("--energy_floor_ratio", type=float, default=0.10)
    p.add_argument("--max_points", type=int, default=6000)
    p.add_argument("--octree_levels", type=int, default=1)
    p.add_argument("--octree_min_gain", type=float, default=0.02)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_reference(cfg):
    """返回参考点云 [N,3]；无参考时返回 None。"""
    kind = cfg["kind"]
    if kind == "cad":
        V, F = load_cad(cfg["cad_name"], cfg["preprocess"])
        return sample_surface(V, F, n=160000, seed=42)
    if kind == "sargs":
        path = os.path.join(SARGS_DATA, "参考真值几何点云结果", cfg["ref_file"])
        return load_ref_points(path)
    return None


def evaluate_points(cfg, pred, ref):
    """按数据类型计算指标，返回 (metrics, 过滤后点云, 保留索引)。"""
    kind = cfg["kind"]
    if kind == "none":
        return {"n_points": int(len(pred))}, pred, np.arange(len(pred))
    bounds = cfg["eval_bounds"]
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    if len(pred) > 0:
        keep = ((pred >= lo[None, :]) & (pred <= hi[None, :])).all(axis=1)
    else:
        keep = np.zeros(0, dtype=bool)
    p = pred[keep]
    idx = np.nonzero(keep)[0]
    if kind == "cad":
        metrics = evaluate_prediction(p, ref, ref.min(0), ref.max(0))
    else:
        metrics = compute_metrics_sargs(p, ref)
    return metrics, p, idx


def _setup_3d(ax, title):
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=24, azim=-55)


def _plot_dataset(cfg, pred, eng, ref, data, metrics, out_path):
    fig = plt.figure(figsize=(14.5, 4.6), dpi=130)
    color = "#2b6cb0"

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    if len(pred) > 0:
        sc = ax1.scatter(pred[:, 0], pred[:, 1], pred[:, 2], s=3.0,
                         c=eng if len(eng) == len(pred) else color,
                         cmap="jet", alpha=0.7, depthshade=False)
        fig.colorbar(sc, ax=ax1, shrink=0.55, pad=0.08, label="能量 Energy")
    _setup_3d(ax1, "%s 重建 Reconstruction (N=%d)" % (cfg["display"], len(pred)))
    set_equal_3d_axes(ax1, [pred])

    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    if ref is not None:
        rshow = ref[::max(1, len(ref) // 12000)]
        ax2.scatter(rshow[:, 0], rshow[:, 1], rshow[:, 2], s=0.6,
                    c="#b8bcc4", alpha=0.22, depthshade=False)
    if len(pred) > 0:
        ax2.scatter(pred[:, 0], pred[:, 1], pred[:, 2], s=2.5, c=color,
                    alpha=0.65, depthshade=False)
    if ref is not None:
        _setup_3d(ax2, "参考 Reference (灰 gray) vs 重建 Reconstruction (蓝 blue)")
        set_equal_3d_axes(ax2, [ref, pred])
    else:
        _setup_3d(ax2, "无三维参考 / No 3D reference")
        set_equal_3d_axes(ax2, [pred])

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(data["images"][0], cmap="gray")
    ax3.set_title("输入视角 Input view 1 (共 %d 视角 / views)" % len(data["cameras"]),
                  fontsize=9)
    ax3.set_xticks([])
    ax3.set_yticks([])

    subtitle = _metric_subtitle(cfg["kind"], metrics)
    fig.suptitle("%s | %s" % (cfg["display"], subtitle), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _metric_subtitle(kind, m):
    if kind == "cad":
        return "Chamfer 倒角=%.3f m, Coverage 覆盖率@0.2=%.2f, Inlier 内点@0.1=%.2f" % (
            m.get("chamfer_sym_mean_m", np.nan), m.get("cad_coverage_0.20m", np.nan),
            m.get("recon_inlier_0.10m", np.nan))
    if kind == "sargs":
        return "Chamfer 倒角=%.3f m, Coverage 覆盖率@0.2=%.2f, F1@0.25=%.2f" % (
            m.get("chamfer_l1", np.nan), m.get("coverage_0.20", np.nan),
            m.get("f1_0.25", np.nan))
    return "N=%d, 残余能量 residual=%.1f%%" % (
        m.get("n_points", 0), 100.0 * m.get("residual_energy_ratio", np.nan))


def _plot_overview(results, out_path):
    n = len(results)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(4.2 * cols, 4.2 * rows), dpi=120)
    for i, item in enumerate(results):
        cfg = item["cfg"]
        pred = item["pred"]
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        if len(pred) > 0:
            ax.scatter(pred[:, 0], pred[:, 1], pred[:, 2], s=2.0, c="#2b6cb0",
                       alpha=0.65, depthshade=False)
        _setup_3d(ax, "%s (N=%d)" % (cfg["display"], len(pred)))
        set_equal_3d_axes(ax, [pred])
    fig.suptitle("VLISEA 训练无关物理核心（八叉树细化）/ Training-free physics core (octree refinement): all imgs datasets",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_bars(results, kind, out_path):
    items = [r for r in results if r["cfg"]["kind"] == kind]
    if not items:
        return
    names = [r["cfg"]["display"] for r in items]
    x = np.arange(len(names))
    if kind == "cad":
        fields = [
            ("chamfer_sym_mean_m", "Chamfer 倒角 (m) ↓"),
            ("cad_coverage_0.20m", "Coverage 覆盖率@0.20 ↑"),
            ("recon_inlier_0.10m", "Inlier 内点@0.10 ↑"),
        ]
    else:
        fields = [
            ("chamfer_l1", "Chamfer 倒角 (m) ↓"),
            ("coverage_0.20", "Coverage 覆盖率@0.20 ↑"),
            ("f1_0.25", "F1@0.25 ↑"),
        ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)
    for ax, (field, title) in zip(axes, fields):
        vals = [float(r["metrics"].get(field, np.nan)) for r in items]
        ax.bar(x, vals, 0.55, color="#2b6cb0", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9, rotation=15)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("%s: 重建质量对比 / Reconstruction quality vs reference" % kind.upper(),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"

    results = []
    for cfg in DATASETS:
        folder = os.path.join(RENDERS_ROOT, cfg["folder"])
        if not os.path.isdir(folder):
            print("[skip] 目录不存在 / folder not found: %s" % folder)
            continue
        print("\n=== %s (%s) ===" % (cfg["display"], cfg["folder"]), flush=True)
        t_start = time.time()
        data = load_real_dataset(folder)
        im_np, mk_np, pre_info = robust_preprocess(data["images"], return_info=True)
        it = torch.from_numpy(im_np[:, None]).unsqueeze(0).to(device)
        mt = torch.from_numpy(mk_np[:, None]).unsqueeze(0).to(device)
        cams = stack_cameras(data["cameras"], device=device)
        cams = {k: v.unsqueeze(0) for k, v in cams.items()}

        t0 = time.time()
        bounds, _, binfo = auto_scene_bounds(
            it, mt, cams, target_voxel=0.3, active_rel=0.15, margin_voxels=1.5)
        t_bounds = time.time() - t0

        t0 = time.time()
        phys = physics_reconstruct(
            it, mt, cams, bounds=bounds, min_voxel_size=None,
            stop_energy_ratio=args.stop_energy_ratio,
            energy_floor_ratio=args.energy_floor_ratio,
            max_points=args.max_points,
            octree_levels=args.octree_levels,
            octree_min_gain=args.octree_min_gain,
            verbose=False,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        t_phys = time.time() - t0
        elapsed = time.time() - t_start

        pred_raw = np.asarray(phys["points"], dtype=np.float64).reshape(-1, 3)
        eng_raw = np.asarray(phys["energies"], dtype=np.float64).reshape(-1)
        ref = load_reference(cfg)
        metrics, pred, keep_idx = evaluate_points(cfg, pred_raw, ref)
        eng = eng_raw[keep_idx]

        metrics.update({
            "n_views": int(len(data["cameras"])),
            "image_shape": list(map(int, data["images"].shape[1:])),
            "resolution_m": float(data["cameras"][0].range_resolution),
            "source_format": data["source_format"],
            "time_s": float(t_phys + t_bounds),
            "total_elapsed_s": float(elapsed),
            "residual_energy_ratio": float(phys["residual_energy_ratio"]),
            "grid_step": float(phys["step"]),
            "min_voxel_size": float(phys["voxel_size"]),
            "octree_levels": int(args.octree_levels),
            "bounds": [[float(b[0]), float(b[1])] for b in bounds],
            "raw_n_points": int(len(pred_raw)),
            "threshold": float(pre_info["thresholds"][0]),
        })

        print("  N=%d (raw=%d) t=%.1fs residual=%.3f" % (
            len(pred), len(pred_raw), metrics["time_s"],
            metrics["residual_energy_ratio"]), flush=True)
        if cfg["kind"] == "cad":
            print("  chamfer=%.4f cov@0.2=%.3f inlier@0.1=%.3f bbox_iou=%.3f" % (
                metrics.get("chamfer_sym_mean_m", np.nan),
                metrics.get("cad_coverage_0.20m", np.nan),
                metrics.get("recon_inlier_0.10m", np.nan),
                metrics.get("bbox_iou", np.nan)), flush=True)
        elif cfg["kind"] == "sargs":
            print("  chamfer=%.4f cov@0.2=%.3f f1@0.25=%.3f" % (
                metrics.get("chamfer_l1", np.nan),
                metrics.get("coverage_0.20", np.nan),
                metrics.get("f1_0.25", np.nan)), flush=True)

        save_pts_mat(os.path.join(args.out_dir, "pts_%s.mat" % cfg["key"]),
                     pred, eng=eng, method="physics_training_free")
        _plot_dataset(cfg, pred, eng, ref, data, metrics,
                      os.path.join(args.out_dir, "recon_%s.png" % cfg["key"]))
        results.append({"cfg": cfg, "pred": pred, "eng": eng,
                        "ref": ref, "metrics": metrics})

    if not results:
        print("未找到任何可用数据集")
        return

    _plot_overview(results, os.path.join(args.out_dir, "overview_all.png"))
    _plot_bars(results, "cad", os.path.join(args.out_dir, "bars_cad.png"))
    _plot_bars(results, "sargs", os.path.join(args.out_dir, "bars_sargs.png"))

    all_metrics = {r["cfg"]["key"]: r["metrics"] for r in results}
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "metrics": all_metrics}, f,
                  ensure_ascii=False, indent=2, default=_json_default)

    rows = []
    for r in results:
        m = r["metrics"]
        kind = r["cfg"]["kind"]
        if kind == "cad":
            chamfer = m.get("chamfer_sym_mean_m", np.nan)
            coverage = m.get("cad_coverage_0.20m", np.nan)
            quality = m.get("recon_inlier_0.10m", np.nan)
        elif kind == "sargs":
            chamfer = m.get("chamfer_l1", np.nan)
            coverage = m.get("coverage_0.20", np.nan)
            quality = m.get("f1_0.25", np.nan)
        else:
            chamfer = coverage = quality = np.nan
        rows.append({
            "dataset": r["cfg"]["key"],
            "display": r["cfg"]["display"],
            "source": kind,
            "n_views": m["n_views"],
            "image_shape": "x".join(str(x) for x in m["image_shape"]),
            "resolution_m": m["resolution_m"],
            "n_points": m["n_points"],
            "raw_n_points": m["raw_n_points"],
            "time_s": round(m["time_s"], 3),
            "residual_energy_ratio": round(m["residual_energy_ratio"], 4),
            "chamfer": chamfer,
            "coverage@0.20": coverage,
            "quality": quality,
            "bbox_iou": m.get("bbox_iou", np.nan),
        })
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n[saved] %s" % args.out_dir)


if __name__ == "__main__":
    main()
