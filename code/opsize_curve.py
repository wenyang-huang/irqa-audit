# -*- coding: utf-8 -*-
"""算子集大小 n -> 指标可分辨性（标准化效应量）

背景
----
若直接比较不同 n 下的 tau 置信区间宽度，得到的是零分布的算术后果：
tau 的零分布标准差 = sqrt(2(2n+5)/(9n(n-1)))，n=5 为 0.408、n=8 为 0.289，
前者恒为后者的 1.41 倍。因此"n 小则 CI 宽"不需要实验，是必然结果。

可检验的问题只有一个：**标准化后的效应量是否随 n 下降**。

关键：被检验的统计量是 **N 张图 tau 的均值**，不是单图 tau。
因此零分布标准差必须除以 sqrt(N)：
        sd_mean(n) = sd_null(n) / sqrt(N)
定义    z = tau_mean / sd_mean(n)
若误用 sd_null（不除 sqrt(N)），z 会被低估 sqrt(37)≈6 倍，
把原本极显著的指标误判为"与随机不可区分"。这是本脚本第一版的错误。

95% 单侧界：z > 1.645 视为显著优于随机。

数据
----
RetargetMe 官方分析集：37 张图 x 8 算子，主观为 2AFC 胜场矩阵，
客观为 8 个指标的距离矩阵（objData_37.mat）。
子采样：固定图与票，只把算子集从 8 缩到 n，枚举 C(8,n) 个组合。
这与换一个库相比更干净——库一换，图、票、指标实现都会同时变。

用法
----
    python opsize_curve.py --dir ../data/retargetme
"""
import argparse
import itertools
import json
import os

import numpy as np
from scipy.io import loadmat
from scipy.stats import kendalltau


def load_all(dd):
    subj = loadmat(os.path.join(dd, "subjData-ref_37.mat"),
                   squeeze_me=True, struct_as_record=False)["subjData"]
    W = subj.data.astype(float)
    raw = loadmat(os.path.join(dd, "objData_37.mat"),
                  squeeze_me=True, struct_as_record=False)
    objs = {}
    for k in raw:
        if k.startswith("__"):
            continue
        objs[k.replace("objData_", "")] = raw[k].data.astype(float)
    return W, objs


def sd_null(n):
    """单图 tau 在完全随机排序下的理论标准差（无并列）。"""
    return float(np.sqrt(2.0 * (2 * n + 5) / (9.0 * n * (n - 1)))) if n > 1 else np.nan


def sd_mean(n, N):
    """N 张图 tau 均值的零分布标准差。"""
    return sd_null(n) / float(np.sqrt(N))


def tau_vec(W, D, idx):
    """给定算子子集 idx，返回每张图的 tau（票多者为好，距离小者为好）。"""
    w = W[:, idx]
    d = -D[:, idx]
    return np.array([kendalltau(w[i], d[i])[0] for i in range(W.shape[0])])


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--dir", default=os.path.join(here, "..", "data", "retargetme"))
    ap.add_argument("--out", default=os.path.join(here, "out"))
    ap.add_argument("--B", type=int, default=400,
                    help="how many operator subsets to sample per n (None = enumerate all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    W, objs = load_all(a.dir)
    n_img, n_all = W.shape
    metrics = sorted(objs)
    rng = np.random.default_rng(7)

    print("data: %d images x %d operators; %d metrics" % (n_img, n_all, len(metrics)))

    rows = []          # 每个 (n, 子集, 指标) 一行
    for n in range(3, n_all + 1):
        subs = [tuple(c) for c in itertools.combinations(range(n_all), n)]
        if a.B and len(subs) > a.B:
            pick = rng.choice(len(subs), a.B, replace=False)
            subs = [subs[i] for i in pick]
        for idx in subs:
            for m in metrics:
                t = tau_vec(W, objs[m], list(idx))
                mu = float(t.mean())
                rows.append({"n": n, "metric": m, "sub": idx,
                             "tau_mean": mu, "sd_null": sd_null(n),
                             "sd_mean": sd_mean(n, n_img),
                             "z": mu / sd_mean(n, n_img),
                             "sd_obs": float(t.std(ddof=1))})
        print("  n=%d  %3d subsets done" % (n, len(subs)))

    # ---- 汇总 1：各 n 下效应量的中位数（跨子集与指标） ----
    print("\nTable 1  operator count n -> standardised effect size z = tau_mean / sd_mean(n)\n")
    print("%3s %10s %10s %10s %10s %10s" %
          ("n", "sd_mean", "z med", "z max", "frac z>1.645", "tau med"))
    summary = []
    for n in range(3, n_all + 1):
        sel = [r for r in rows if r["n"] == n]
        z = np.array([r["z"] for r in sel])
        tm = np.array([r["tau_mean"] for r in sel])
        s = {"n": n, "sd_null": sd_null(n),
             "sd_mean": sd_mean(n, n_img), "z_median": float(np.median(z)),
             "z_max": float(z.max()),
             "frac_sig": float(np.mean(z > 1.645)),
             "tau_median": float(np.median(tm))}
        summary.append(s)
        print("%3d %10.4f %10.3f %10.3f %10.1f%% %10.3f" %
              (n, s["sd_mean"], s["z_median"], s["z_max"],
               100 * s["frac_sig"], s["tau_median"]))

    # ---- 汇总 2：逐指标的 z 随 n 变化 ----
    print("\nTable 2  median z per metric as a function of n (-- = that n is not constructible)\n")
    hdr = "%9s" % "metric" + "".join("%9s" % ("n=%d" % n) for n in range(3, n_all + 1))
    print(hdr)
    per_metric = {}
    for m in metrics:
        line = "%9s" % m
        per_metric[m] = {}
        for n in range(3, n_all + 1):
            sel = [r["z"] for r in rows if r["n"] == n and r["metric"] == m]
            v = float(np.median(sel)) if sel else np.nan
            per_metric[m][n] = v
            line += "%9.3f" % v if sel else "%9s" % "--"
        print(line)

    # ---- 汇总 3：排名稳定性（同一 n 内，不同子集给出的冠军是否一致） ----
    print("\nTable 3  distribution of the winning metric across operator subsets at fixed n\n")
    champ_tbl = {}
    for n in range(3, n_all + 1):
        champs = {}
        by_sub = {}
        for r in rows:
            if r["n"] != n:
                continue
            by_sub.setdefault(r["sub"], {})[r["metric"]] = r["tau_mean"]
        for sub, dd in by_sub.items():
            best = max(dd, key=dd.get)
            champs[best] = champs.get(best, 0) + 1
        champ_tbl[n] = champs
        tot = sum(champs.values())
        s = ", ".join("%s %d/%d" % (k, v, tot) for k, v in
                      sorted(champs.items(), key=lambda x: -x[1]))
        n_distinct = len(champs)
        print("  n=%d  %d distinct winners: %s" % (n, n_distinct, s))

    with open(os.path.join(a.out, "opsize_summary.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump({"summary": summary, "per_metric": per_metric,
                   "champions": {str(k): v for k, v in champ_tbl.items()}},
                  f, ensure_ascii=False, indent=2)
    print("\nwritten %s/opsize_summary.json" % a.out)


if __name__ == "__main__":
    main()
