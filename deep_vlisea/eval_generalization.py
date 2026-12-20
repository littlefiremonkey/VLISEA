# -*- coding: utf-8 -*-
"""VLISEA（training-free 物理核心 + 八叉树细化）跨来源评估 / Cross-source evaluation of VLISEA.

不使用目标参考点云/CAD 做任何训练或微调；参考点云仅用于评测。
No training or fine-tuning on target reference point clouds/CAD is used; references
are for evaluation only.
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

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ISEA_DIR = os.path.dirname(THIS_DIR)
for p in (THIS_DIR, ISEA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from dvl.eval_utils import (  # noqa: E402
    GROUPS, compute_metrics_sargs, evaluate_prediction, filter_bounds,
    get_ref_points, load_isea_metrics_sarcad, load_isea_points_sarcad,
    load_isea_points_sargs, unify_metrics,
)
from dvl.geometry import stack_cameras  # noqa: E402
from dvl.isea_core import (  # noqa: E402
    auto_scene_bounds, physics_reconstruct, robust_preprocess,
)
from dvl.plot_utils import save_pts_mat, set_equal_3d_axes  # noqa: E402
from dvl.real_data import load_real_dataset  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="跨来源 training-free 物理核心评估")
    p.add_argument("--out_dir", default="results/eval_latest")
    p.add_argument("--stop_energy_ratio", type=float, default=0.05)
    p.add_argument("--energy_floor_ratio", type=float, default=0.10)
    p.add_argument("--max_points", type=int, default=6000)
    p.add_argument("--octree_levels", type=int, default=1,
                   help="粗网格点在线八叉树细化轮数（0=原版，1/2/3=细化）")
    p.add_argument("--octree_min_gain", type=float, default=0.02,
                   help="八叉树子体素能量相对提升门限")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"

    isea_metrics_sarcad = load_isea_metrics_sarcad()
    all_metrics = {}
    plot_data = {}

    for group in ("sargs", "sarcad"):
        group_cfg = GROUPS[group]
        for name, cfg in group_cfg["datasets"].items():
            print("\n=== %s / %s ===" % (group, name))
            data = load_real_dataset(cfg["folder"])  # 原生分辨率，无重采样
            im_np, mk_np, pre_info = robust_preprocess(data["images"], return_info=True)
            it = torch.from_numpy(im_np[:, None]).unsqueeze(0).to(device)
            mt = torch.from_numpy(mk_np[:, None]).unsqueeze(0).to(device)
            cams = stack_cameras(data["cameras"], device=device)
            cams = {k: v.unsqueeze(0) for k, v in cams.items()}
            print("[pre] image=%s thr=%.3f mask_frac=%.4f" % (
                im_np.shape[1:], pre_info["thresholds"][0], float(mk_np.mean())))

            ref = get_ref_points(group, name, cfg, cad_samples=160000)
            if group == "sarcad":
                ref_min, ref_max = ref.min(0), ref.max(0)
                eval_bounds = tuple(tuple(float(x) for x in b)
                                    for b in group_cfg["bounds"])

                def eval_pts(pts):
                    p = filter_bounds(pts, eval_bounds)
                    return evaluate_prediction(p, ref, ref_min, ref_max), p
            else:
                eval_bounds = tuple(tuple(float(x) for x in b)
                                    for b in cfg["eval_bounds"])

                def eval_pts(pts):
                    p = filter_bounds(pts, eval_bounds)
                    return compute_metrics_sargs(p, ref), p

            # 1) VLISEA（主方法 / main method）：training-free 物理核心 + 八叉树细化
            t0 = time.time()
            bounds, _, binfo = auto_scene_bounds(
                it, mt, cams, target_voxel=0.3, active_rel=0.15, margin_voxels=1.5)
            t_bounds = time.time() - t0
            print("[bounds] %s active_vox=%d" % (
                tuple(tuple(round(x, 2) for x in b) for b in bounds),
                binfo.get("active_voxels", 0)))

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
            m_phys, p_phys = eval_pts(phys["points"])
            m_phys["time_s"] = t_phys + t_bounds
            m_phys["residual_energy_ratio"] = phys["residual_energy_ratio"]
            m_phys["bounds"] = bounds
            m_phys["min_voxel_size"] = phys["voxel_size"]
            m_phys["grid_step"] = phys["step"]

            # 2) ISEA（原始对比方法 / original baseline）
            try:
                if group == "sargs":
                    isea_pts = load_isea_points_sargs(cfg["isea_mat"])
                else:
                    isea_pts = load_isea_points_sarcad(cfg["mat"])
                m_isea, p_isea = eval_pts(isea_pts)
                if group == "sarcad" and name in isea_metrics_sarcad:
                    m_isea["elapsed_s"] = isea_metrics_sarcad[name]["elapsed_s"]
            except Exception as exc:  # 基线文件缺失时不影响主结果
                print("[warn] ISEA baseline unavailable: %s" % exc)
                p_isea = None
                m_isea = None

            def _print(tag, m):
                if m is None:
                    return
                if group == "sargs":
                    print("  [%s] N=%d cham=%.4f cov@0.2=%.3f f1@0.25=%.3f t=%.2fs" % (
                        tag, m["n_points"], m["chamfer_l1"], m["coverage_0.20"],
                        m["f1_0.25"], m.get("time_s", m.get("elapsed_s", 0))))
                else:
                    print("  [%s] N=%d cham=%.4f cov@0.2=%.3f inl@0.1=%.3f r2c=%.4f t=%.2fs" % (
                        tag, m["n_points"], m["chamfer_sym_mean_m"],
                        m["cad_coverage_0.20m"], m["recon_inlier_0.10m"],
                        m["recon2cad_mean_m"], m.get("time_s", m.get("elapsed_s", 0))))

            _print("ISEA", m_isea)
            _print("VLISEA", m_phys)

            all_metrics.setdefault(group, {})[name] = {
                "physics": m_phys,
                "ISEA": m_isea,
            }
            plot_data[(group, name)] = {
                "ref": ref[::max(1, len(ref) // 8000)],
                "physics": p_phys,
                "ISEA": p_isea,
            }
            save_pts_mat(os.path.join(args.out_dir, "pts_%s.mat" % name),
                         p_phys, method="physics_training_free")

    def _json_default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "metrics": all_metrics}, f,
                  ensure_ascii=False, indent=2, default=_json_default)

    rows = []
    for group, d in all_metrics.items():
        for name, entry in d.items():
            for method in ("ISEA", "physics"):
                m = entry.get(method)
                if not m:
                    continue
                u = unify_metrics(group, m)
                rows.append({
                    "group": group, "dataset": name, "method": method,
                    "n_points": u["n_points"],
                    "chamfer": u["chamfer"],
                    "coverage@0.20": u["coverage@0.20"],
                    "quality": u["quality"],
                    "recon2cad_mean_m": m.get("recon2cad_mean_m", float("nan")),
                    "time_s": u["time_s"],
                    "residual_energy_ratio": u["residual_energy_ratio"],
                })
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for group in ("sargs", "sarcad"):
        names = list(all_metrics[group].keys())
        _plot_compare(plot_data, all_metrics, group, names, args.out_dir)
        _plot_bars(all_metrics, group, names, args.out_dir)
    print("\n[saved]", args.out_dir)


def _setup_3d(ax, title):
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=24, azim=-55)


def _plot_compare(plot_data, all_metrics, group, names, out_dir):
    methods = [("ISEA", "ISEA"), ("physics", "VLISEA")]
    fig = plt.figure(figsize=(4.4 * len(names), 8.0), dpi=110)
    for r, (key, label) in enumerate(methods):
        for c, name in enumerate(names):
            d = plot_data.get((group, name))
            if d is None:
                continue
            ax = fig.add_subplot(len(methods), len(names), r * len(names) + c + 1,
                                 projection="3d")
            ref = d["ref"]
            ax.scatter(ref[:, 0], ref[:, 1], ref[:, 2], s=0.5, c="#c0c4ca",
                       alpha=0.18, depthshade=False)
            pts = d.get(key)
            if pts is not None and len(pts) > 0:
                color = {"ISEA": "#2f855a", "physics": "#2b6cb0"}[key]
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=2.0, c=color,
                           alpha=0.55, depthshade=False)
            entry = all_metrics[group][name]
            m = entry.get(key) or {}
            if m:
                if group == "sargs":
                    title = "%s\n%s | cham=%.3f cov=%.2f" % (
                        name, label, m.get("chamfer_l1", np.nan),
                        m.get("coverage_0.20", np.nan))
                else:
                    title = "%s\n%s | cham=%.3f cov=%.2f" % (
                        name, label, m.get("chamfer_sym_mean_m", np.nan),
                        m.get("cad_coverage_0.20m", np.nan))
            else:
                title = "%s | %s" % (name, label)
            _setup_3d(ax, title)
            set_equal_3d_axes(ax, [ref, pts])
    fig.suptitle("%s: VLISEA vs ISEA (no target GT / no fine-tune)"
                 % group, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "compare_%s.png" % group), bbox_inches="tight")
    plt.close(fig)


def _plot_bars(all_metrics, group, names, out_dir):
    methods = [("ISEA", "ISEA", "#2f855a"),
               ("physics", "VLISEA", "#2b6cb0")]
    q_label = "F1@0.25" if group == "sargs" else "Inlier@0.10"
    fields = [("chamfer", "Chamfer (m) ↓"),
              ("coverage@0.20", "Coverage@0.20 ↑"),
              ("quality", q_label + " ↑")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)
    x = np.arange(len(names))
    width = 0.32
    for ax, (field, title) in zip(axes, fields):
        for j, (key, label, color) in enumerate(methods):
            vals = []
            for n in names:
                m = all_metrics[group][n].get(key)
                if m:
                    u = unify_metrics(group, m)
                    vals.append(u.get(field, np.nan))
                else:
                    vals.append(np.nan)
            ax.bar(x + (j - 0.5) * width, vals, width, label=label,
                   color=color, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("%s: VLISEA vs ISEA" % group, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out_dir, "bars_%s.png" % group), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
