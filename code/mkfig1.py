#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fig.1 两库并排 + 算子数-精度曲线（可直接进论文的矢量图）
========================================================
主口径：CL，euclid 距离（预设规则：三写法结论一致取最简）。
输出：
  figs/fig1_two_library.pdf / .png
  figs/opsize_cl.csv
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import matplotlib as mpl
mpl.use("Agg")          # 无头渲染：集群/容器里没有 DISPLAY 也能出图
import matplotlib.pyplot as plt

from eval_variants import d_cl, tau_vs_subj
from nrid_cl import boot_ci, PAIR

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figs")
KIND = "euclid"
OPS5 = ["MO", "SCL", "SC", "SM", "WARP"]


def load():
    rm = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    nr = np.load(os.path.join(HERE, "out", "feat_nrid.npz"), allow_pickle=True)
    import scipy.io as sio
    s = sio.loadmat(os.path.join(DD, "retargetme", "subjData-ref_37.mat"),
                    squeeze_me=True, struct_as_record=False)
    Wr = s[[k for k in s if not k.startswith("__")][0]].data.astype(float)
    rm_ops = [str(o) for o in rm["ops"]]
    sel = [rm_ops.index(PAIR[o]) for o in OPS5]
    D8 = d_cl(rm["cl"], KIND)
    ok = nr["ok"].astype(bool)
    return dict(D8=D8, Wr=Wr, sel=sel, rm_ops=rm_ops,
                Dn=d_cl(nr["cl"], KIND)[ok], Wn=nr["votes"][ok])


def strip(ax, data_list, labels, title):
    """带抖动的逐图散点 + 均值与 95% CI（均值竖线、CI 横线）。"""
    rng = np.random.default_rng(0)
    for i, taus in enumerate(data_list):
        y = i + rng.uniform(-0.12, 0.12, len(taus))
        ax.scatter(taus, y, s=8, alpha=0.5, linewidths=0, color="0.35", zorder=2)
        m = taus.mean(); lo, hi = boot_ci(taus)
        ax.plot([m, m], [i - 0.22, i + 0.22], color="black", lw=1.5, zorder=3)
        ax.plot([lo, hi], [i, i], color="black", lw=1.0, zorder=3)
        ax.text(-1.02, i + 0.30, f"$\\bar{{\\tau}}$={m:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                fontsize=6.2, ha="left", va="center")
    ax.axvline(0, color="0.4", lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("per-image Kendall $\\tau$ (metric vs. subjective)", fontsize=6.8)
    ax.set_title(title, fontsize=7.4, pad=3)
    ax.tick_params(axis="x", labelsize=6.2, length=2)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def opsize_curve(d):
    """RetargetMe 上所有 k 个算子的子集：平均逐图 tau 与平均 CI 宽度。"""
    rows = []
    for k in range(3, 9):                    # 与 Fig.1(b) 同一枚举口径（k>=3，共 219 个子集）
        subs = list(itertools.combinations(range(8), k))
        means, widths = [], []
        for s in subs:
            t = tau_vs_subj(d["Wr"][:, list(s)], d["D8"][:, list(s)])
            t = t[~np.isnan(t)]                      # 并列会产生 NaN
            if len(t) < 5:
                continue
            lo, hi = boot_ci(t, n_boot=2000, seed=1)
            means.append(t.mean()); widths.append(hi - lo)
        rows.append((k, len(subs), float(np.mean(means)),
                     float(np.mean(widths)), float(np.std(means))))
        print(f"  k={k}  subsets {len(subs):3d}  mean tau {np.mean(means):+.3f} "
              f"(between-subset sd {np.std(means):.3f})  mean CI width {np.mean(widths):.3f}")
    return rows


def main():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    os.makedirs(FIG, exist_ok=True)
    d = load()

    t8 = tau_vs_subj(d["Wr"], d["D8"])
    t5 = tau_vs_subj(d["Wr"][:, d["sel"]], d["D8"][:, d["sel"]])
    tn = tau_vs_subj(d["Wn"], d["Dn"])

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.95),
                             gridspec_kw=dict(width_ratios=[1.05, 1]))
    strip(axes[0], [t8, t5],
          ["RetargetMe\n8 op, 37 img", "RetargetMe\n5 op, 37 img"], "(a) RetargetMe")
    strip(axes[1], [tn], ["NRID\n5 op, 35 img"], "(b) NRID")
    fig.subplots_adjust(wspace=0.42)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig1_two_library.{ext}"),
                    dpi=300 if ext == "png" else None,
                    # 不写时间戳：否则同一份数据两次出图字节不同
                    metadata={"CreationDate": None})
    print("saved figs/fig1_two_library.{pdf,png}")

    print("\nOperator count vs. accuracy (RetargetMe, k>=3, all subsets enumerated):")
    rows = opsize_curve(d)
    with open(os.path.join(FIG, "opsize_cl.csv"), "w", encoding="utf-8",
              newline="") as f:
        f.write("k,n_subsets,mean_tau,mean_ci_width,sd_across_subsets\n")
        for r in rows:
            f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + "\n")
    print("saved figs/opsize_cl.csv")

    np.savez(os.path.join(HERE, "out", "fig1_data.npz"), rm8=t8, rm5=t5, nrid=tn)


if __name__ == "__main__":
    main()
