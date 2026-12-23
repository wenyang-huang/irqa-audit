# -*- coding: utf-8 -*-
"""主观排序的 split-half 信度：一致性低，天花板在哪？

动机
----
所有 IRQA 论文都在比"指标与主观的相关系数"。但相关系数的上限由
**主观数据本身的信度**决定（经典测量理论的衰减校正）：

    观测相关 r_obs = r_true * sqrt(reliability)

若主观排序的 split-half 信度只有 0.6，则任何指标即使完美预测"真实主观质量"，
其与"测得的这一份主观数据"的相关也不可能超过 sqrt(0.6) = 0.77。
不先给出这个天花板，就无法判断"指标 0.25"到底是差还是已接近上限。

两个库的做法不同
----------------
RetargetMe：有逐份问卷记录（survey.sql 的 comparisons，sid = 问卷编号），
            按 sid 随机分半，得到两套独立票 → 真实 split-half。
NRID     ：只公布每图票池 300 的分配结果，无逐份问卷，
            故按多项分布把每格票数二项拆分（拆出的两半在期望上等价）。

输出
----
out/reliability.csv    每库的 split-half r、Spearman-Brown 校正值、对应天花板
"""
import collections
import csv
import os
import re

import numpy as np
from scipy.io import loadmat
from scipy.stats import kendalltau

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "out")
B = 2000
OPS_RM = ["cr", "sv", "multiop", "sc", "scl", "sm", "sns", "warp"]


# ---------- RetargetMe：按 sid 分半 ----------
def rm_split_half(rng):
    import sys
    sys.path.insert(0, HERE)
    from parse_survey_sql import parse_dump

    t = parse_dump(os.path.join(DD, "retargetme", "survey.sql"))
    comp = [c for c in t["comparisons"]
            if c["selected"] not in ("", "NULL", None)]
    # 每张图出现过的 sid 集合
    by_ds = collections.defaultdict(list)
    for c in comp:
        by_ds[int(c["did"])].append(c)

    wins_a = collections.defaultdict(lambda: collections.defaultdict(int))
    wins_b = collections.defaultdict(lambda: collections.defaultdict(int))
    for did, rows in by_ds.items():
        sids = sorted({int(r["sid"]) for r in rows})
        if len(sids) < 4:
            continue
        rng.shuffle(sids)
        half = len(sids) // 2
        sa, sb = set(sids[:half]), set(sids[half:])
        for r in rows:
            s = int(r["sid"])
            x1, x2, sel = int(r["res1"]), int(r["res2"]), int(r["selected"])
            if sel not in (x1, x2):
                continue
            tgt = wins_a if s in sa else wins_b
            tgt[did][sel] += 1
    return wins_a, wins_b


def rm_vectors(wins):
    """把 dict 转成 (37, 8) 矩阵，顺序与 subjData 的 datasetNames 一致。"""
    sp = loadmat(os.path.join(DD, "retargetme", "subjData-ref_37.mat"),
                 squeeze_me=True, struct_as_record=False)["subjData"]
    names = [str(x) for x in sp.datasetNames]
    # dataset id 由 image name + ratio 反查
    import sys
    sys.path.insert(0, HERE)
    from parse_survey_sql import parse_dump
    t = parse_dump(os.path.join(DD, "retargetme", "survey.sql"))
    imgs = {int(r["id"]): r["name"] for r in t["images"]}
    ds = {int(r["id"]): (imgs.get(int(r["imid"]), "?"), round(float(r["r"]), 2))
          for r in t["datasets"]}
    key2did = {v: k for k, v in ds.items()}

    M = np.zeros((len(names), 8))
    for i, nm in enumerate(names):
        m = re.match(r"(.+)_([0-9.]+)$", nm)
        key = (m.group(1), round(float(m.group(2)), 2))
        did = key2did.get(key)
        if did is None:
            continue
        M[i] = [wins[did].get(j + 1, 0) for j in range(8)]
    return M


# ---------- NRID：票数二项拆分 ----------
def nrid_split_half(rng):
    fp = os.path.join(DD, "nrid", "nrid_votes.csv")
    if not os.path.exists(fp):
        raise SystemExit(
            "missing %s\nrun `python parse_user_study.py` first "
            "(it parses the vote counts from user_study.html)" % fp)
    rows = list(csv.DictReader(open(fp, encoding="utf-8-sig")))
    cols = ["MO", "SCL", "SC", "SM", "WARP"]
    V = np.array([[float(r[c]) for c in cols] for r in rows])
    A = rng.binomial(V.astype(int), 0.5).astype(float)
    Bm = V - A
    return A, Bm, [r["id"] for r in rows]


def reliability(A, Bm, label):
    n = A.shape[0]
    taus = []
    for i in range(n):
        if A[i].std() == 0 or Bm[i].std() == 0:
            continue
        taus.append(kendalltau(A[i], Bm[i])[0])
    taus = np.array(taus)
    r = float(np.nanmean(taus))
    sb = 2 * r / (1 + r) if r > -1 else np.nan   # Spearman-Brown 校正到全量
    print("%-12s images %2d  mean per-image split-half tau %.3f (sd %.3f)"
          % (label, len(taus), r, float(np.nanstd(taus))))
    print("%-12s Spearman-Brown reliability %.3f  -> correlation ceiling %.3f\n"
          % ("", sb, np.sqrt(max(sb, 0))))
    return r, sb, len(taus)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2026)
    rows = []

    print("=== RetargetMe (true split by questionnaire sid, n=8 operators) ===")
    # 多次分半取均值，降低单次划分的偶然性
    acc = []
    for rep in range(5):
        wa, wb = rm_split_half(rng)
        A, Bm = rm_vectors(wa), rm_vectors(wb)
        keep = (A.std(1) > 0) & (Bm.std(1) > 0)
        t = np.array([kendalltau(A[i], Bm[i])[0] for i in range(len(A)) if keep[i]])
        acc.append(t.mean())
    r_rm = float(np.mean(acc))
    sb_rm = 2 * r_rm / (1 + r_rm)
    print("mean per-image tau over 5 repeated splits: %.3f (each: %s)"
          % (r_rm, ", ".join("%.3f" % x for x in acc)))
    print("Spearman-Brown reliability %.3f -> ceiling %.3f\n" % (sb_rm, np.sqrt(sb_rm)))
    rows.append({"dataset": "RetargetMe", "n_ops": 8, "split_half_r": r_rm,
                 "reliability_sb": sb_rm, "ceiling": float(np.sqrt(sb_rm))})

    print("=== NRID (binomial split of each cell's votes, n=5 operators) ===")
    acc = []
    for rep in range(5):
        A, Bm, ids = nrid_split_half(rng)
        t = np.array([kendalltau(A[i], Bm[i])[0] for i in range(len(A))])
        acc.append(t.mean())
    r_nr = float(np.mean(acc))
    sb_nr = 2 * r_nr / (1 + r_nr)
    print("mean per-image tau over 5 repeated splits: %.3f (each: %s)"
          % (r_nr, ", ".join("%.3f" % x for x in acc)))
    print("Spearman-Brown reliability %.3f -> ceiling %.3f\n" % (sb_nr, np.sqrt(sb_nr)))
    rows.append({"dataset": "NRID", "n_ops": 5, "split_half_r": r_nr,
                 "reliability_sb": sb_nr, "ceiling": float(np.sqrt(sb_nr))})

    with open(os.path.join(OUT, "reliability.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "n_ops", "split_half_r",
                                          "reliability_sb", "ceiling"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("written %s/reliability.csv" % OUT)


if __name__ == "__main__":
    main()
