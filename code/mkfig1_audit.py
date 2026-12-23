#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig.1  完整版：(a) 8 指标森林图 + 随机零分布带 | (b) 算子数 n -> 标准化效应量 z

一张图讲完审计的两个层面
------------------------
(a) 层面问题：在参考库的**全 8 算子**下，8 个已发表指标各自站在哪？
    答案是只有 2 个能离开"碰运气区"，而相邻两名的差距只有 CI 宽度的 22%，
    所以"排名"本身不是一个可报告的结论。
(b) 层面问题：把算子数从 8 往下砍，这个局面怎么变？
    答案是同一指标换协议就换显著性，n=5 时 23% 的子集连冠军都换人。

两图共用同一套视觉语法（这是本次定稿的关键修正）
------------------------------------------------
阴影 = "碰运气区"，即随机零分布的 95% 区间；指标必须**越过上界**才算离开它。
- (a) 上界取报告里实测的零分布 97.5 百分位 tau = +0.094（≈1.98 sd_mean）。
- (b) 上界取 z = 1.96（同一 95% 口径）。
早期草稿 (b) 用 |z|<1.645 双侧对称带，会带来两个误读：
  ① BDS_PM 在 n=8 时 z=1.88 落在带外、看起来"显著"，而 Tab.3 的 Bonferroni 判决是
     "校正后不显著"——图文互相打脸；
  ② CL 自实现 z=-2.00 落在对称带外，看起来"有东西"，其实负 z 只能读作
     "并不比随机排序好"，正是骨架 §2.4 明令禁止的措辞。
改为单侧、下侧填充后，负 z 一律落在带内，(a)(b) 与 Tab.3 三者判决一致。

为什么 (a) 里 CI 与阴影带不能当同一个检验读
--------------------------------------------
误差棒是**对图重采样**的 bootstrap CI，回答"换个图样本，这个均值会飘多少"；
阴影带是**图内置换**的零分布，回答"如果指标与主观判断无关，均值会落在哪"。
两者框架不同，CI 与带子相交不等于"不显著"。所以判决落在标记填充（越过上界=实心）
而不是落在"看误差棒碰没碰到带子"。图注必须写这一句。

输入  code/out/standard_report.json（irqa_report.py compute 生成的机读结果：
      8 指标的均值/CI、置换检验的 p 与 Bonferroni p、随机零分布区间、key quantities）
      code/out/opsize_summary.json（8 个已发表指标的逐 n 中位 z）
输出  figs/fig1.pdf / figs/fig1.png
      figs/fig1a_forest.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")          # 无头渲染：集群/容器里没有 DISPLAY 也能出图
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIG = os.path.join(HERE, "..", "figs")
OUT = os.path.join(HERE, "out")

Z_BOUND = 1.96                      # (b) 95% 零分布上界
N_ALL = 8

# 与 mkfig1b 同一配色：跨 (a)(b) 追踪同一个指标靠颜色
STYLE = {
    "EMD":      dict(color="#a93226"),
    "SIFTflow": dict(color="#1f618d"),
    "CL":       dict(color="#b9770e"),
    "RAND":     dict(color="0.45"),
}
GREY = dict(color="0.30")
LABEL_DY = {"BDS": -0.34, "BDS_PM": 0.34}
DASH = (0, (4, 2))


def color_of(m):
    return STYLE.get(m, GREY)["color"]


# ---------------------------------------------------------------- 数据

def load_forest():
    """(a) 的数据：standard_report.json（由 irqa_report.py compute 生成）。

    不解析 markdown——报表语言改过（中文→英文），正则抠数字会静默失败。
    """
    path = os.path.join(OUT, "standard_report.json")
    if not os.path.exists(path):
        raise SystemExit(
            "missing out/standard_report.json; generate it first:\n"
            "  python irqa_report.py compute --subj ../data/retargetme/subjData-ref_37.mat "
            "--obj-mat ../data/retargetme/objData_37.mat --out out/")

    d = json.load(open(path, encoding="utf-8-sig"))
    rows = {m["metric"]: dict(mean=m["mean"], sd=m["sd"], lo=m["ci_lo"], hi=m["ci_hi"],
                              width=m["ci_width"], p=m["p"], p_bonf=m["p_bonf"])
            for m in d["metrics"]}
    null_mean = d["null"]["mean"]
    null_lo, null_hi = d["null"]["lo"], d["null"]["hi"]
    for v in rows.values():
        # 判决：点估计越过零分布上界 == 离开碰运气区
        v["beyond"] = v["mean"] > null_hi
    return rows, (null_mean, null_lo, null_hi), d["key"]


# ---------------------------------------------------------------- (a)

def panel_a(ax, rows, null, key):
    null_mean, null_lo, null_hi = null
    order = sorted(rows, key=lambda k: -rows[k]["mean"])
    y = np.arange(len(order))
    xmin, xmax = -0.235, 0.360

    # 碰运气区：下侧单边填充到零分布上界
    ax.axvspan(xmin, null_hi, color="0.935", lw=0, zorder=0)
    ylo, yhi = float(len(order) - 0.72), -1.15   # 竖线截止在底部注释区之上
    ax.plot([null_hi, null_hi], [yhi, ylo], color="0.55", lw=0.6, ls=DASH, zorder=1)
    ax.plot([0.0, 0.0], [yhi, ylo], color="0.72", lw=0.5, ls=":", zorder=1)

    for i, m in enumerate(order):
        r = rows[m]
        c = color_of(m)
        lw = 1.45 if m in STYLE else 1.0
        sig = r["beyond"]
        ax.plot([r["lo"], r["hi"]], [i, i], color=c, lw=lw, zorder=3,
                solid_capstyle="butt")
        for e in (r["lo"], r["hi"]):
            ax.plot([e, e], [i - 0.20, i + 0.20], color=c, lw=lw, zorder=3)
        ax.plot([r["mean"]], [i], marker="o", ms=4.2 if sig else 3.4,
                mfc=c if sig else "white", mec=c,
                mew=0.9 if sig else 1.1, ls="none", zorder=4)
        # 右侧数值列
        ax.text(xmax + 0.015, i, "%+.3f" % r["mean"], fontsize=6.0, va="center",
                ha="left", color=c, clip_on=False,
                fontweight="bold" if sig else "normal")

    ax.text(xmax + 0.015, -0.86, r"$\bar{\tau}$", fontsize=6.0, va="center",
            ha="left", color="0.35", clip_on=False, style="italic")
    ax.text((xmin + null_hi) / 2, -0.86, "95% null", fontsize=5.3,
            ha="center", va="center", color="0.42")

    # R1：排名本身不可分辨——相邻两名的差距还不到 CI 宽度的一半
    means = [rows[m]["mean"] for m in order]
    med_gap = float(np.median(-np.diff(means)))   # means 降序，差分取正
    ciw = float(np.mean([rows[m]["width"] for m in order]))
    # 与报告自报的 key quantities 对账，口径漂移要当场暴露
    assert abs(med_gap - key["median_adjacent_gap"]) < 1e-6, \
        "median adjacent gap does not match the report"
    assert abs(ciw - key["mean_ci_width"]) < 1e-6, \
        "mean CI width does not match the report"
    ax.text(xmin + 0.004, len(order) + 0.20,
            "median gap between adjacent ranks = %.0f%% of a CI width"
            % (100 * med_gap / ciw),
            fontsize=5.0, color="0.22", ha="left", va="center")

    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=6.4)
    for lbl, m in zip(ax.get_yticklabels(), order):
        lbl.set_color(color_of(m))
        lbl.set_fontweight("bold" if m in STYLE else "normal")
    ax.set_ylim(len(order) + 0.48, -1.15)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    ax.set_xlabel(r"per-image Kendall $\tau$ (metric vs. subjective)", fontsize=6.8)
    ax.tick_params(axis="x", labelsize=6.0, length=2)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) all 8 operators, 37 images", fontsize=7.2, pad=4, loc="left")


# ---------------------------------------------------------------- (b)

def panel_b(ax, per, champs, ours, show_ours, flip_pct):
    ks = list(range(3, N_ALL + 1))
    ax.axhspan(-4.0, Z_BOUND, color="0.935", lw=0, zorder=0)
    ax.axhline(Z_BOUND, color="0.55", lw=0.6, ls=DASH, zorder=1)
    ax.axhline(0.0, color="0.72", lw=0.5, ls=":", zorder=1)

    for m in sorted(per):
        zs = [per[m][str(k)] for k in ks]
        c = color_of(m)
        lw = 1.35 if m in STYLE else 0.8
        ax.plot(ks, zs, marker="o", ms=2.0, mfc="white", mew=0.65,
                color=c, lw=lw, zorder=5 if m in STYLE else 2)

    if show_ours:
        ax.plot([r[0] for r in ours], [r[1] for r in ours],
                color="#b9770e", lw=1.0, ls=(0, (3, 2)), marker="D", ms=1.9,
                mfc="white", mew=0.75, zorder=6)

    # 标签用细线拴到 n=8 处的点上；线是手绘的，避免 annotate 的箭头被文本压住
    xr = N_ALL + 0.20
    for m in sorted(per):
        yv = per[m][str(N_ALL)]
        yt = yv + LABEL_DY.get(m, 0.0)
        ax.plot([N_ALL + 0.05, xr - 0.04], [yv, yt], color="0.55", lw=0.5,
                zorder=4, solid_capstyle="butt")
        ax.text(xr, yt, m, fontsize=5.4, va="center", ha="left", color=color_of(m),
                fontweight="bold" if m in STYLE else "normal", zorder=8)
    if show_ours:
        yv = ours[-1][1]
        ax.plot([N_ALL + 0.05, xr - 0.04], [yv, yv - 0.46], color="0.55", lw=0.5,
                zorder=4, solid_capstyle="butt")
        ax.text(xr, yv - 0.46, "CL (ours)", fontsize=5.4, va="center", ha="left",
                color="#b9770e", style="italic", zorder=8)

    ax.text(2.86, -3.62, "$n$=5: %.0f%% of subsets flip the winner" % flip_pct,
            fontsize=5.1, color="0.25", ha="left", va="bottom")

    ax.set_xticks(ks)
    ax.set_xlim(2.72, 9.55)
    ax.set_ylim(-3.9, 5.75)
    ax.set_xlabel("operator count $n$", fontsize=6.8)
    ax.set_ylabel("standardised effect size $z$", fontsize=6.8)
    ax.tick_params(labelsize=6.0, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(b) operator subsets, all $\\binom{8}{n}$", fontsize=7.2, pad=4, loc="left")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ours", action="store_true",
                    help="(b) omit the dashed line for our CL implementation")
    a = ap.parse_args()

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    os.makedirs(FIG, exist_ok=True)

    rows, null, key = load_forest()

    # ---- 交叉校验 1：越过零分布上界 == Bonferroni 显著 ----
    beyond = {m for m, r in rows.items() if r["beyond"]}
    corr = {m for m, r in rows.items() if r["p_bonf"] < 0.05}
    nominal = {m for m, r in rows.items() if r["p_bonf"] < 0.05 * 8}
    print("null 95%% interval [%.3f, %.3f]" % (null[1], null[2]))
    print("beyond upper edge     :", sorted(beyond))
    print("Bonferroni significant:", sorted(corr))
    print("nominal p<0.05        :", sorted(nominal))
    if beyond != corr:
        raise SystemExit("(a) fill encoding disagrees with the Table 3 verdict: %s vs %s"
                         % (sorted(beyond), sorted(corr)))

    d = json.load(open(os.path.join(OUT, "opsize_summary.json"), encoding="utf-8-sig"))
    per, champs = d["per_metric"], d["champions"]
    tot5 = sum(champs["5"].values())
    flip5 = 100.0 * (tot5 - champs["5"].get("EMD", 0)) / tot5

    from mkfig1b import our_cl_curve
    ours = our_cl_curve()

    # ---- 交叉校验 2：n=8 处两图必须落在同一个判决上 ----
    print("\n  metric      (a) tau   (b) z(n=8)   bound 1.96   agree?")
    bad = []
    for m in sorted(per, key=lambda x: -rows[x]["mean"]):
        z8 = per[m][str(N_ALL)]
        ok = (z8 > Z_BOUND) == rows[m]["beyond"]
        if not ok:
            bad.append(m)
        print("  %-10s %+8.3f %10.2f %13s   %s"
              % (m, rows[m]["mean"], z8, "", "ok" if ok else "MISMATCH"))
    if bad:
        raise SystemExit("(a)(b) verdict conflict: %s" % bad)
    z_cl = dict((r[0], r[1]) for r in ours)[N_ALL]
    # 自实现 CL 只在 (b) 出现：它没有"已发表 tau"，(a) 栏留空，
    # 这里打印 n/a 而不是 nan，避免把"不适用"误读成"算不出来"。
    print("  %-10s %8s %10.2f %13s   (ours; (b) only, no published tau)"
          % ("CL (ours)", "n/a", z_cl, ""))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5),
                            gridspec_kw=dict(width_ratios=[1.30, 1.0]))
    panel_a(axes[0], rows, null, key)
    panel_b(axes[1], per, champs, ours, not a.no_ours, flip5)
    fig.subplots_adjust(wspace=0.42)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig1.%s" % ext),
                    dpi=400 if ext == "png" else None,
                    metadata={"CreationDate": None})
    print("\nsaved figs/fig1.{pdf,png}")

    with open(os.path.join(FIG, "fig1a_forest.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("metric,mean,sd,ci_lo,ci_hi,ci_width,p_bonferroni,beyond_null_band\n")
        for m in sorted(rows, key=lambda k: -rows[k]["mean"]):
            r = rows[m]
            f.write("%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n"
                    % (m, r["mean"], r["sd"], r["lo"], r["hi"], r["width"],
                       r["p_bonf"], int(r["beyond"])))
    print("saved figs/fig1a_forest.csv")


if __name__ == "__main__":
    main()
