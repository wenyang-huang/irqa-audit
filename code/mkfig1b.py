#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig.1(b)  算子数 n -> 标准化效应量 z（8 个已发表指标 + 自实现 CL 对照）

为什么画 z 而不是 CI 宽度
------------------------
逐图 tau 的零分布标准差 sd_null(n) = sqrt(2(2n+5)/(9n(n-1))) 随 n 减小而增大
（n=8 为 0.289，n=5 为 0.408，比值恒为 1.41）。因此"n 小则 CI 宽"是算术后果，
不需要实验；直接画 CI 宽度只是零分布标准差的算术结果。z = tau_mean / (sd_null(n)/sqrt(N))
把这一项除掉了，问的是实质问题：**在这个算子数下，该指标还能不能与随机排序区分**。
界取 z = 1.96（95% 零分布上界）。早期用 1.645，会把 BDS_PM（n=8 时 z=1.88）判成"过线"，
与 Tab.3 里 Bonferroni 校正后不显著的判决冲突；1.96 下过线者恰为 EMD 与 SIFTflow，与
Tab.3 以及 Fig.1(a) 的填充编码三者一致。

两个 CL 的来源必须分清
----------------------
- 8 条实线：原文 objData_37.mat 的**已发表距离矩阵**，即领域自己报的数（E1）。
  其中 CL 在 n=8 的 z = -1.34。
- 虚线：**本文自实现的** MPEG-7 CLD，在 n=8 的 z = -2.00（tau = -0.095）。
  两者不同不是错误，是 §Results 要讲的那件事：同一指标换实现，显著性跟着变。

输入  code/out/opsize_summary.json（由 opsize_curve.py 生成，子集全枚举）
输出  figs/fig1b_opsize_z.pdf / .png
      figs/opsize_z_all.csv
"""
import argparse
import itertools
import json
import os

import numpy as np
import matplotlib as mpl
mpl.use("Agg")          # 无头渲染：集群/容器里没有 DISPLAY 也能出图
import matplotlib.pyplot as plt
import scipy.io as sio

from eval_variants import d_cl, tau_vs_subj

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figs")
SUM = os.path.join(HERE, "out", "opsize_summary.json")
Z_CRIT = 1.96                      # 95% 零分布上界（与 Fig.1(a) 同一口径）
N_ALL = 8

# 右侧直接标注的微调量（避免 BDS / BDS_PM 重叠）
LABEL_DY = {"BDS": -0.22, "BDS_PM": 0.22}

STYLE = {
    "EMD":      dict(color="#a93226", lw=1.3, zorder=5),
    "SIFTflow": dict(color="#1f618d", lw=1.3, zorder=5),
    "CL":       dict(color="#b9770e", lw=1.5, zorder=6),
    "RAND":     dict(color="0.35", lw=0.9, ls=(0, (1, 1.4)), zorder=2),
}
GREY = dict(color="0.62", lw=0.75, zorder=1)


def sd_null(n):
    return float(np.sqrt(2.0 * (2 * n + 5) / (9.0 * n * (n - 1))))


def our_cl_curve():
    """本文自实现 CL 在全部算子子集上的 (n, z)，tau 对子集恒定。"""
    rm = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    s = sio.loadmat(os.path.join(HERE, "..", "data", "retargetme", "subjData-ref_37.mat"),
                    squeeze_me=True, struct_as_record=False)
    W = s[[k for k in s if not k.startswith("__")][0]].data.astype(float)
    D = d_cl(rm["cl"], "euclid")
    N = W.shape[0]
    out = []
    for k in range(3, N_ALL + 1):
        means = []
        for sub in itertools.combinations(range(N_ALL), k):
            t = tau_vs_subj(W[:, list(sub)], D[:, list(sub)])
            t = t[~np.isnan(t)]
            means.append(float(t.mean()))
        m = float(np.mean(means))
        out.append((k, m / (sd_null(k) / np.sqrt(N)), m))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ours", action="store_true",
                    help="plot only the 8 published metrics; omit the dashed line for our CL implementation")
    a = ap.parse_args()

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    os.makedirs(FIG, exist_ok=True)

    d = json.load(open(SUM, encoding="utf-8-sig"))
    per = d["per_metric"]
    champs = d["champions"]
    ks = list(range(3, N_ALL + 1))

    fig, ax = plt.subplots(figsize=(3.35, 2.0))

    # 碰运气区：只填下侧。负 z 一律落在带内——负 z 不能读作"显著"
    ax.axhspan(-2.78, Z_CRIT, color="0.93", zorder=0, lw=0)
    ax.axhline(Z_CRIT, color="0.55", lw=0.6, ls=(0, (4, 2)), zorder=1)

    # ---- 8 条已发表指标 ----
    for m in sorted(per):
        zs = [per[m][str(k)] for k in ks]
        st = dict(STYLE.get(m, GREY))
        ax.plot(ks, zs, marker="o", ms=2.2, mfc="white", mew=0.7, **st)

    # ---- 自实现 CL（虚线，仅作对照）----
    ours = our_cl_curve()
    if not a.no_ours:
        ax.plot([r[0] for r in ours], [r[1] for r in ours],
                color="#b9770e", lw=1.1, ls=(0, (3, 2)), marker="D", ms=2.0,
                mfc="white", mew=0.8, zorder=6)

    # ---- 右侧直接标注 ----
    xr = N_ALL + 0.12
    for m in sorted(per):
        y = per[m][str(N_ALL)] + LABEL_DY.get(m, 0.0)
        col = STYLE.get(m, {}).get("color", "0.45")
        fw = "bold" if m in STYLE else "normal"
        ax.text(xr, y, m, fontsize=5.6, va="center", ha="left",
                color=col, fontweight=fw)
    yo = ours[-1][1]
    if not a.no_ours:
        ax.text(xr, yo - 0.42, "CL (ours)", fontsize=5.6, va="center", ha="left",
                color="#b9770e", style="italic")

    # ---- n=5 处的冠军翻转率（单行、贴底，避免与曲线争空间）----
    tot5 = sum(champs["5"].values())
    flip5 = (tot5 - champs["5"].get("EMD", 0)) / tot5
    ax.text(3.0, -2.58,
            "at $n$=5, %d%% of subsets change the winner" % round(100 * flip5),
            fontsize=5.2, color="0.25", ha="left", va="bottom")

    ax.set_xticks(ks)
    ax.set_xlabel("operator count $n$", fontsize=6.8)
    ax.set_ylabel("standardised effect size $z$", fontsize=6.8)
    ax.set_xlim(2.7, 9.15)
    ax.set_ylim(-2.78, 5.7)
    ax.tick_params(labelsize=6.0, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig1b_opsize_z.%s" % ext),
                    dpi=400 if ext == "png" else None,
                    metadata={"CreationDate": None})
    print("saved figs/fig1b_opsize_z.{pdf,png}")

    # ---- 数据表 ----
    with open(os.path.join(FIG, "opsize_z_all.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("n,metric,source,z\n")
        for k in ks:
            for m in sorted(per):
                f.write("%d,%s,published,%.4f\n" % (k, m, per[m][str(k)]))
            f.write("%d,CL,ours,%.4f\n" % (k, dict((r[0], r[1]) for r in ours)[k]))
    print("saved figs/opsize_z_all.csv")

    print("\n  n   champion-flip rate vs n=8 winner")
    for k in ks:
        tot = sum(champs[str(k)].values())
        fl = (tot - champs[str(k)].get("EMD", 0)) / tot
        print("  %d   %4.1f%%   (%d/%d subsets)" % (k, 100 * fl,
                                                    tot - champs[str(k)].get("EMD", 0), tot))


if __name__ == "__main__":
    main()
