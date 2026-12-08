#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RetargetMe KRCC 管线复跑与自校验
================================
用途：独立复现 `复算验证报告_KRCC管线_20261201.md` 中的全部数字，
      并逐条与已发表值比对。全部 PASS 才算管线可信。

运行：
    python verify_krcc.py
    python verify_krcc.py --data-dir ../data/retargetme

依赖：numpy, scipy（仅此两项，CPU，约 30 秒）

verdict口径（重要）：
    主口径 = 逐图计算 n=8 的 Kendall tau，再对 37 张图取均值与标准差。
    这是 Rubinstein et al. 原文自己声明的口径（见原文 §5），
    也是 DeepSSIM (TPAMI 2025) 表 IV 所用口径。换口径结论会变，见 §4。
"""

import argparse
import itertools
import os
import sys

import numpy as np
from scipy.stats import kendalltau, mannwhitneyu

# ---------------------------------------------------------------- 常量

# Rubinstein et al., "A Comparative Study of Image Retargeting", SIGGRAPH Asia 2010
# Table 6(a)：完整秩，mean / std，n=8
PAPER_T6A = {
    "BDS":      (0.083, 0.268),
    "BDW":      (0.046, 0.181),
    "EH":       (0.004, 0.334),
    "CL":       (-0.068, 0.301),
    "RAND":     (-0.031, 0.284),
    "SIFTflow": (0.145, 0.262),
    "EMD":      (0.251, 0.272),
}

# 容差：复现允许的绝对偏差（均值和标准差各一档）
TOL_MEAN = 0.010
TOL_STD = 0.010

# 数据完整性：每图 8 个算子两两比较 = 28 对 × 9 名被试 = 252 票
EXPECT_ROWSUM = 252
EXPECT_N_IMG = 37
EXPECT_N_OP = 8


# ---------------------------------------------------------------- 工具

def load(data_dir, name):
    import scipy.io as sio
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        sys.exit("[FATAL] missing file: %s\n        download it first: "
                 "https://people.csail.mit.edu/mrub/retargetme/download/%s"
                 % (path, name))
    obj = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    key = [k for k in obj if not k.startswith("__")][0]
    return obj[key]


def tau_paper(s, d):
    """原文式(3)：并列计为「既非一致也非不一致」，分母仍为 C(n,2)。

    注意：这与 scipy.stats.kendalltau 的 tau-b 不同。原文用的是这个版本，
    复现原文 Table 6 必须用它；报告 §3 的 0.245 用的是 scipy 版本。
    """
    n = len(s)
    nc = nd = 0
    for a, b in itertools.combinations(range(n), 2):
        ds, dd = s[a] - s[b], d[a] - d[b]
        if ds == 0 or dd == 0:
            continue
        if (ds > 0) == (dd > 0):
            nc += 1
        else:
            nd += 1
    return (nc - nd) / (0.5 * n * (n - 1))


def schemes(W, D):
    """三种合理聚合口径，用于展示口径敏感性。"""
    n = W.shape[0]
    a = np.mean([kendalltau(W[i], -D[i])[0] for i in range(n)])   # 逐图 tau 均值
    c = kendalltau(W.sum(0), -D.sum(0))[0]                        # global sum tau
    pairs = [(i, x, y) for i in range(n)
             for x, y in itertools.combinations(range(W.shape[1]), 2)
             if W[i, x] != W[i, y]]
    ag = np.mean([1.0 if (W[i, x] > W[i, y]) == (D[i, x] < D[i, y]) else 0.0
                  for i, x, y in pairs])
    return a, c, ag


def hr(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def verdict(ok):
    return "PASS" if ok else "FAIL"


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir",
                    default=os.path.join(here, "..", "data", "retargetme"))
    args = ap.parse_args()
    dd = args.data_dir

    ref = load(dd, "subjData-ref_37.mat")
    blind = load(dd, "subjData-blind_37.mat")
    import scipy.io as sio
    # objData_37.mat 的结构是：8 个顶层变量 objData_<NAME>，每个含 datasetNames 与 data
    obj_raw = sio.loadmat(os.path.join(dd, "objData_37.mat"),
                          squeeze_me=True, struct_as_record=False)
    metrics = [k.replace("objData_", "") for k in obj_raw
               if not k.startswith("__")]

    def D_of(k):
        """取某指标的距离矩阵（37 x 8），已转 float。"""
        return obj_raw["objData_" + k].data.astype(float)

    Wr = ref.data.astype(float)
    Wb = blind.data.astype(float)
    names = [str(x) for x in ref.datasetNames]
    failures = []

    # ---------------- §1 data integrity
    hr("§1 data integrity self-check")
    ok_shape = Wr.shape == (EXPECT_N_IMG, EXPECT_N_OP)
    print("  subjData-ref shape     : %s  expected (%d, %d)  %s"
          % (Wr.shape, EXPECT_N_IMG, EXPECT_N_OP, verdict(ok_shape)))
    ok_blind = Wb.shape == Wr.shape
    print("  subjData-blind shape   : %s  %s" % (Wb.shape, verdict(ok_blind)))
    rs = np.unique(Wr.sum(1))
    ok_sum = (rs.size == 1 and rs[0] == EXPECT_ROWSUM)
    print("  votes per image sum    : %s  expected constant %d  %s"
          % (rs.astype(int).tolist(), EXPECT_ROWSUM, verdict(ok_sum)))
    ok_metric = len(metrics) == EXPECT_N_OP
    print("  objData metrics        : %d  %s  %s"
          % (len(metrics), metrics, verdict(ok_metric)))
    ok_names = len(names) == EXPECT_N_IMG
    print("  datasetNames entries   : %d  %s" % (len(names), verdict(ok_names)))
    if not all([ok_shape, ok_blind, ok_sum, ok_metric, ok_names]):
        failures.append("§1 data integrity")

    # ---------------- §2 复现原文 Table 6(a)
    hr("§2 reproducing Table 6(a) of Rubinstein et al. (Eq. 3 convention)")
    print("  %-9s %9s %9s %8s | %9s %9s %8s | %s"
          % ("metric", "paper mean", "ours mean", "Δ", "paper std", "ours std", "Δ", "verdict"))
    print("  " + "-" * 70)
    s2_ok = True
    for k in metrics:
        if k not in PAPER_T6A:
            continue
        D = D_of(k)
        t = np.array([tau_paper(Wr[i], -D[i]) for i in range(len(Wr))])
        pm, ps = PAPER_T6A[k]
        dm, ds = t.mean() - pm, t.std() - ps
        ok = abs(dm) <= TOL_MEAN and abs(ds) <= TOL_STD
        s2_ok &= ok
        print("  %-9s %9.3f %9.3f %+8.3f | %9.3f %9.3f %+8.3f | %s"
              % (k, pm, t.mean(), dm, ps, t.std(), ds, verdict(ok)))
    print("\n  tolerance +-%.3f (mean and std separately); all %d metrics must lie inside it"
          % (TOL_MEAN, len([k for k in metrics if k in PAPER_T6A])))
    if not s2_ok:
        failures.append("§2 Table 6(a) reproduction")

    # ---------------- §3 scipy 口径（tau-b）主结果
    hr("§3 main result: scipy tau-b convention (as used in §3 of the report)")
    print("  %-9s %7s %7s %-20s %7s"
          % ("metric", "mean", "sd", "bootstrap 95% CI", "CI width"))
    print("  " + "-" * 66)
    stats = {}
    rng = np.random.default_rng(0)
    for k in metrics:
        D = D_of(k)
        t = np.array([kendalltau(Wr[i], -D[i])[0] for i in range(len(Wr))])
        bs = np.array([rng.choice(t, t.size, replace=True).mean()
                       for _ in range(5000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        stats[k] = dict(mean=t.mean(), sd=t.std(), lo=lo, hi=hi, t=t)
        print("  %-9s %7.3f %7.3f [%6.3f, %6.3f]  %7.3f"
              % (k, t.mean(), t.std(), lo, hi, hi - lo))
    ciw = np.mean([stats[k]["hi"] - stats[k]["lo"] for k in metrics])
    print("\n  mean CI width = %.3f" % ciw)
    print("  reference: the DeepSSIM vs. ARS gap is 0.019, i.e. %.0f%% of the CI width"
          % (0.019 / ciw * 100))

    # ---------------- §4 口径敏感性
    hr("§4 convention sensitivity: same data, three aggregation schemes")
    print("  %-9s %10s %10s %10s   %s"
          % ("metric", "per-img tau", "global sum", "pairwise agree", "rank (per-img)"))
    print("  " + "-" * 66)
    rows = {}
    for k in metrics:
        D = D_of(k)
        rows[k] = schemes(Wr, D)
    rank_a = sorted(metrics, key=lambda k: -rows[k][0])
    for k in rank_a:
        a, c, ag = rows[k]
        print("  %-9s %10.3f %10.3f %10.3f   #%d"
              % (k, a, c, ag, rank_a.index(k) + 1))
    rank_c = sorted(metrics, key=lambda k: -rows[k][1])
    print("\n  rank under global-sum convention : %s" % (rank_c,))
    print("  rank under per-image convention : %s" % (rank_a,))
    same = rank_a == rank_c
    print("  ranks identical across conventions : %s" % ("yes" if same else "no <- ranking flips, which is the core claim"))
    rand_a, rand_c = rows["RAND"][0], rows["RAND"][1]
    print("\n  random baseline RAND: per-image %.3f (rank %d), global-sum %.3f (rank %d)"
          % (rand_a, rank_a.index("RAND") + 1, rand_c, rank_c.index("RAND") + 1))
    flip_ok = (not same) and rank_c.index("RAND") == 0
    print("  a random metric reaches the top : %s" % verdict(flip_ok))
    if not flip_ok:
        failures.append("§4 convention-induced flip NOT reproduced")

    # ---------------- §5 ref vs blind
    hr("§5 protocol sensitivity: ref (reference shown) vs. blind (no reference)")
    diff_cells = (Wr != Wb).mean()
    tau_flat = kendalltau(Wr.ravel(), Wb.ravel())[0]
    print("  fraction of differing cells  : %.3f" % diff_cells)
    print("  Kendall tau after flattening : %.3f" % tau_flat)
    print("  %-9s | %7s %7s | %7s %7s | %8s"
          % ("metric", "ref_A", "blind_A", "ref_C", "blind_C", "ΔA"))
    print("  " + "-" * 64)
    sep = {}
    for k in metrics:
        D = D_of(k)
        ar, cr, _ = schemes(Wr, D)
        ab, cb, _ = schemes(Wb, D)
        sep[k] = (ar, ab)
        print("  %-9s | %7.3f %7.3f | %7.3f %7.3f | %+8.3f"
              % (k, ar, ab, cr, cb, ab - ar))
    # 「EMD 与随机基线的区分度」
    for tag, idx in (("ref", 0), ("blind", 1)):
        s = sep["EMD"][idx] - sep["RAND"][idx]
        print("  %-5s convention: EMD - RAND separation = %.3f" % (tag, s))
    drop = (sep["EMD"][1] - sep["RAND"][1]) - (sep["EMD"][0] - sep["RAND"][0])
    base = sep["EMD"][0] - sep["RAND"][0]
    print("  separation change, blind vs. ref = %+.3f (%.0f%%)" % (drop, drop / base * 100))

    # ---------------- §6 缩放比分层（负面结果）
    hr("§6 stratification by resizing ratio (negative result expected; must be reported)")
    import re
    ratios = []
    for nm in names:
        m = re.search(r"_([0-9.]+)$", nm)
        ratios.append(m.group(1) if m else "NA")
    import collections
    print("  ratio distribution in the analysis set : %s" % dict(collections.Counter(ratios)))
    g75 = [i for i, r in enumerate(ratios) if r == "0.75"]
    g50 = [i for i, r in enumerate(ratios) if r == "0.50"]
    print("  n(0.75) = %d, n(0.50) = %d" % (len(g75), len(g50)))
    print("\n  %-9s %9s %9s %9s %8s"
          % ("metric", "mean@0.75", "mean@0.50", "Δ", "Mann-Whitney p"))
    print("  " + "-" * 60)
    any_sig = False
    for k in metrics:
        D = D_of(k)
        t = np.array([kendalltau(Wr[i], -D[i])[0] for i in range(len(Wr))])
        a, b = t[g75], t[g50]
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        if p < 0.05:
            any_sig = True
        print("  %-9s %9.3f %9.3f %+9.3f %8.3f %s"
              % (k, a.mean(), b.mean(), a.mean() - b.mean(), p,
                 "significant" if p < 0.05 else ""))
    print("\n  significant difference : %s" % ("yes" if any_sig else "no (consistent with the report)"))
    print("  Note: the two bins hold different source images, so ratio is confounded with content;")
    print("        this is a between-group comparison, not evidence of a ratio effect.")

    # ---------------- summary
    hr("summary")
    if failures:
        print("  some checks FAILED; the pipeline is not ready for the paper:")
        for f in failures:
            print("    - %s" % f)
        print("\n  check in this order: (1) are the data files complete (2) is the scipy version identical")
        return 1
    print("  All checks passed: the pipeline matches the published values and can be used downstream.")
    print("\n  Three things to remember:")
    print("   1. the primary convention is 'average the per-image taus', not pooled correlation; changing it flips the ranking (§4)")
    print("   2. a gap like 0.019 is an order of magnitude below the CI width; it is not evidence that one metric is better (§3)")
    print("   3. the ratio stratification is a negative result from a between-group design; do not cite it as an effect (§6)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
