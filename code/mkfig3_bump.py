#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fig.3  Ranking bump chart: rank of the eight rows under the four aggregation schemes.

Input
  code/out/standard_report.json   (same source as standard_report.md Table 2)
Output
  figs/fig3_bump.pdf / figs/fig3_bump.png
  figs/fig3_ranks.csv

Ranking convention: largest value = rank 1.  Ties break by the order in ORDER
(the stable row order used by irqa_report.py when it printed Table 2), which is
why SIFTflow (0.2432) and BDW (0.2432) at top-1 agreement come out as #3 and #2.
"""
import csv
import json
import os
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "..", "figs")

SCHEMES = [("mean", "S1", "mean per-image $\\tau$"),
           ("pooled", "S2", "pooled $\\tau$"),
           ("pairwise", "S3", "pairwise agreement"),
           ("top1", "S4", "top-1 agreement")]

# stable row order of standard_report.md Table 2 (only matters for the S4 tie)
ORDER = ["BDS", "BDW", "SIFTflow", "BDS_PM", "EMD", "EH", "CL", "RAND"]

# expected ranks, transcribed from code/out/standard_report.md Table 2
EXPECT = {
    "EMD":      [1, 4, 1, 1],
    "SIFTflow": [2, 1, 2, 3],
    "BDS_PM":   [3, 2, 3, 6],
    "BDS":      [4, 3, 4, 5],
    "BDW":      [5, 5, 5, 2],
    "EH":       [6, 6, 6, 4],
    "RAND":     [7, 7, 7, 7],
    "CL":       [8, 8, 8, 8],
}

COLOR = {"EMD": "#a93226", "SIFTflow": "#1f618d", "CL": "#b9770e", "RAND": "0.45"}
GREY = "0.58"


def rank_by(rows, key):
    pos = {m: i for i, m in enumerate(ORDER)}
    s = sorted(rows, key=lambda r: (-r[key], pos[r["metric"]]))
    return {r["metric"]: i + 1 for i, r in enumerate(s)}


def main():
    with open(os.path.join(OUT, "standard_report.json"), encoding="utf-8-sig") as f:
        d = json.load(f)
    rows = d["metrics"]
    names = [r["metric"] for r in rows]

    R = {k: rank_by(rows, k) for k, _, _ in SCHEMES}
    for nm in names:
        got = [R[k][nm] for k, _, _ in SCHEMES]
        if got != EXPECT[nm]:
            raise SystemExit("rank mismatch for %s: got %s expected %s"
                             % (nm, got, EXPECT[nm]))
    print("ranks verified against standard_report.md Table 2")

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    xs = [0, 1, 2, 3]

    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.90", lw=0.4)

    for nm in names:
        if nm in COLOR:
            continue
        ys = [R[k][nm] for k, _, _ in SCHEMES]
        ax.plot(xs, ys, color=GREY, lw=0.85, marker="o", ms=2.1, mec="white",
                mew=0.3, zorder=2)

    for nm in ("RAND", "CL", "SIFTflow", "EMD"):
        ys = [R[k][nm] for k, _, _ in SCHEMES]
        ax.plot(xs, ys, color=COLOR[nm], lw=1.5, marker="o", ms=3.0, mec="white",
                mew=0.4, zorder=4)

    # direct labels at the right end (rank at S4 is unique for every row)
    for nm in names:
        y = R["top1"][nm]
        c = COLOR.get(nm, "0.30")
        ax.text(3.07, y, nm, va="center", ha="left", fontsize=6.0, color=c,
                clip_on=False, fontweight=("bold" if nm in ("EMD", "SIFTflow") else "normal"))

    ax.set_xlim(-0.22, 3.42)
    ax.set_ylim(8.55, 0.55)
    ax.set_xticks(xs)
    ax.set_xticklabels(["%s\n%s" % (s, "per-image $\\tau$" if k == "mean" else
                                     ("pooled $\\tau$" if k == "pooled" else
                                      ("pairwise" if k == "pairwise" else "top-1")))
                        for k, s, _ in SCHEMES], fontsize=6.0)
    ax.set_yticks(range(1, 9))
    ax.set_yticklabels(["#%d" % i for i in range(1, 9)], fontsize=6.0)
    ax.set_ylabel("rank", fontsize=6.5)
    ax.tick_params(axis="both", length=2.0, width=0.5, pad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, "fig3_bump.%s" % ext),
                    dpi=(400 if ext == "png" else None),
                    metadata={"CreationDate": None})
    print("saved figs/fig3_bump.{pdf,png}")

    with open(os.path.join(FIG, "fig3_ranks.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["metric", "S1_mean_per_image_tau", "S2_pooled_tau",
                    "S3_pairwise_agreement", "S4_top1_agreement"])
        for nm in names:
            w.writerow([nm] + [R[k][nm] for k, _, _ in SCHEMES])
    print("saved figs/fig3_ranks.csv")


if __name__ == "__main__":
    main()
