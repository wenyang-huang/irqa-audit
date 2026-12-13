# -*- coding: utf-8 -*-
"""票量敏感性：官方分析集(252 票/图) vs 完整用户库(约 561 票/图)

问题
----
已发表的所有 IRQA 相关性数字都基于 RetargetMe 分析集的 37x8 矩阵，
该矩阵每行恒为 252 = 28 对 x 9 人（"fully completed questionnaires only"）。
但官方同时公开了完整用户库（survey-20100824.sql），同一批 37 张图
约有 561 票/图，是分析集的 2.2 倍。

要判定的是：
  逐图 tau 在 37 张图之间的离散（sd_obs），有多少来自"票太少"，
  有多少来自"指标对不同图确实表现不同"。

方法
----
同一批图、同一批指标、同一套聚合口径，只把主观票从 252 换成约 561，
比较 mean / sd_obs / bootstrap CI 宽度 / 排名 / 置换检验结论。
sd_obs 若明显收窄，说明原分析集的高方差含相当比例的测量误差。

输出
----
out/ntickets_compare.csv   两套票下的逐指标统计量
"""
import collections
import csv
import os
import re

import numpy as np
from scipy.io import loadmat
from scipy.stats import kendalltau

OPS = ["cr", "sv", "multiop", "sc", "scl", "sm", "sns", "warp"]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "retargetme")
OUT = os.path.join(HERE, "out")
B = 5000


def db_votes():
    v = collections.defaultdict(lambda: collections.defaultdict(int))
    for r in csv.DictReader(open(os.path.join(OUT, "rm_full_votes.csv"), encoding="utf-8")):
        v[(r["image"], round(float(r["ratio"]), 2))][r["operator"]] += int(r["wins"])
    return v


def build():
    sp = loadmat(os.path.join(DATA, "subjData-ref_37.mat"),
                 squeeze_me=True, struct_as_record=False)["subjData"]
    W = sp.data.astype(float)
    names = [str(x) for x in sp.datasetNames]
    v = db_votes()
    M = np.zeros_like(W)
    for i, nm in enumerate(names):
        m = re.match(r"(.+)_([0-9.]+)$", nm)
        ops = v[(m.group(1), round(float(m.group(2)), 2))]
        M[i] = [ops.get(o, 0) for o in OPS]
    raw = loadmat(os.path.join(DATA, "objData_37.mat"),
                  squeeze_me=True, struct_as_record=False)
    objs = {k.replace("objData_", ""): raw[k].data.astype(float)
            for k in raw if not k.startswith("__")}
    return W, M, objs, names


def stats(W, D, rng):
    n = W.shape[0]
    t = np.array([kendalltau(W[i], -D[i])[0] for i in range(n)])
    bs = np.array([rng.choice(t, n, replace=True).mean() for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": float(t.mean()), "sd": float(t.std(ddof=1)),
            "ci_lo": float(lo), "ci_hi": float(hi),
            "ci_w": float(hi - lo), "per_img": t}


def main():
    os.makedirs(OUT, exist_ok=True)
    W, M, objs, names = build()
    rng = np.random.default_rng(11)

    print("votes: constant %.0f per image in the analysis set; %.0f-%.0f per image in the full library (mean %.0f)"
          % (W.sum(1)[0], M.sum(1).min(), M.sum(1).max(), M.sum(1).mean()))
    print("median per-image Spearman between the two vote sets: %.3f\n"
          % np.median([kendalltau(W[i], M[i])[0] for i in range(W.shape[0])]))

    rows = []
    print("%-9s | %7s %7s %7s | %7s %7s %7s | %8s"
          % ("metric", "m252", "sd252", "ciW252", "m561", "sd561", "ciW561", "Δsd"))
    print("-" * 88)
    for k in sorted(objs):
        a = stats(W, objs[k], rng)
        b = stats(M, objs[k], rng)
        rows.append({"metric": k,
                     "mean_252": a["mean"], "sd_252": a["sd"], "ciw_252": a["ci_w"],
                     "mean_561": b["mean"], "sd_561": b["sd"], "ciw_561": b["ci_w"],
                     "d_sd": b["sd"] - a["sd"], "d_mean": b["mean"] - a["mean"]})
        print("%-9s | %7.3f %7.3f %7.3f | %7.3f %7.3f %7.3f | %+8.3f"
              % (k, a["mean"], a["sd"], a["ci_w"], b["mean"], b["sd"], b["ci_w"],
                 b["sd"] - a["sd"]))

    sd_a = np.array([r["sd_252"] for r in rows])
    sd_b = np.array([r["sd_561"] for r in rows])
    print("\nmean sd: 252 votes %.3f -> 561 votes %.3f  (change %+.1f%%)"
          % (sd_a.mean(), sd_b.mean(), 100 * (sd_b.mean() / sd_a.mean() - 1)))
    print("mean CI width: 252 votes %.3f -> 561 votes %.3f"
          % (np.mean([r["ciw_252"] for r in rows]), np.mean([r["ciw_561"] for r in rows])))

    ra = [r["metric"] for r in sorted(rows, key=lambda r: -r["mean_252"])]
    rb = [r["metric"] for r in sorted(rows, key=lambda r: -r["mean_561"])]
    print("\nranking (252 votes):", ra)
    print("ranking (561 votes):", rb)
    print("ranking identical" if ra == rb else "ranking differs")

    with open(os.path.join(OUT, "ntickets_compare.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwritten %s/ntickets_compare.csv" % OUT)


if __name__ == "__main__":
    main()
