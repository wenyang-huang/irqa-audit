#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IRQA 报告规范检查器 / 标准报表生成器
====================================
两件事：
  1. compute  从「主观矩阵 + 客观距离矩阵」自动生成规范要求的报表
              （逐图 tau 均值 + bootstrap CI + 四种聚合口径 + 随机基线对照）
  2. audit    读一份作者填好的报告卡片，检查 R1–R8 是否齐备

为什么要有这个工具：
  现有 IRQA 文献普遍只报一个点估计，不报口径、不报不确定度、不报随机基线。
  本工具把「应报什么」变成机器可检查的形式，使规范可执行而非口号。

用法：
    # 生成标准报表（题目数据为 RetargetMe 格式）
    python irqa_report.py compute --subj ../data/retargetme/subjData-ref_37.mat \
        --obj-mat ../data/retargetme/objData_37.mat --out out/

    # 检查一份报告卡片
    python irqa_report.py audit --card out/report_card.json

依赖：numpy, scipy。CPU，秒级到分钟级。
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

SCHEMES = ["per_image", "pooled", "pairwise", "top1"]
SCHEME_CN = {
    "per_image": "mean per-image tau",
    "pooled": "pooled tau",
    "pairwise": "pairwise agreement",
    "top1": "top-1 agreement",
}
B_BOOT = 5000
B_RAND = 5000
SEED = 0


# ------------------------------------------------------------------ 载入

def _mat_first_struct(path):
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in m if not k.startswith("__")]
    if len(keys) == 1 and hasattr(m[keys[0]], "data"):
        return m[keys[0]].data.astype(float)
    raise ValueError("unrecognised .mat structure: %s" % path)


def load_subj(path):
    """主观矩阵 n 图 x m 算子。支持 .mat 结构 / .csv / .npy。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".mat":
        W = _mat_first_struct(path)
    elif ext == ".npy":
        W = np.load(path).astype(float)
    elif ext == ".csv":
        W = np.loadtxt(path, delimiter=",").astype(float)
    else:
        raise ValueError("unsupported subjective data format: %s" % ext)
    if W.ndim != 2:
        raise ValueError("subjective matrix must be 2-D, got %s" % (W.shape,))
    if np.isnan(W).any():
        raise ValueError("subjective matrix contains NaN; handle missing values first")
    return W


def load_obj_dir(path):
    """载入一组客观距离矩阵。返回 {metric_name: (n x m) array}。

    两种输入：
      - 单个 .mat，内含多个人 objData_<NAME> 变量（RetargetMe 官方格式）
      - 目录，内含 <NAME>.csv / <NAME>.npy
    """
    out = {}
    if os.path.isfile(path) and path.lower().endswith(".mat"):
        import scipy.io as sio
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        for k in m:
            if k.startswith("__"):
                continue
            name = k.replace("objData_", "")
            v = m[k]
            out[name] = (v.data if hasattr(v, "data") else v).astype(float)
    elif os.path.isdir(path):
        for fn in sorted(os.listdir(path)):
            base, ext = os.path.splitext(fn)
            p = os.path.join(path, fn)
            if ext.lower() == ".csv":
                out[base] = np.loadtxt(p, delimiter=",").astype(float)
            elif ext.lower() == ".npy":
                out[base] = np.load(p).astype(float)
    else:
        raise ValueError("unrecognised objective data source: %s" % path)
    if not out:
        raise ValueError("no objective metric matrix found: %s" % path)
    return out


# ------------------------------------------------------------------ 计算

def scheme_value(W, D, scheme):
    """某口径下「该指标与主观的一致性」。D 为距离（越小越好），故取负。"""
    n = W.shape[0]
    if scheme == "per_image":
        return float(np.mean([kendalltau(W[i], -D[i])[0] for i in range(n)]))
    if scheme == "pooled":
        return float(kendalltau(W.ravel(), -D.ravel())[0])
    if scheme == "pairwise":
        agree = []
        for i in range(n):
            for a, b in itertools.combinations(range(W.shape[1]), 2):
                if W[i, a] == W[i, b]:
                    continue
                agree.append(1.0 if (W[i, a] > W[i, b]) == (D[i, a] < D[i, b]) else 0.0)
        return float(np.mean(agree)) if agree else float("nan")
    if scheme == "top1":
        return float(np.mean([1.0 if np.argmax(W[i]) == np.argmin(D[i]) else 0.0
                              for i in range(n)]))
    raise ValueError(scheme)


def boot_ci_per_image(W, D, rng, B=B_BOOT):
    """以「图」为重采样单位的 bootstrap CI（R2）。"""
    n = W.shape[0]
    t = np.array([kendalltau(W[i], -D[i])[0] for i in range(n)])
    bs = np.array([rng.choice(t, n, replace=True).mean() for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return t.mean(), t.std(), float(lo), float(hi)


def random_baseline(W, rng, B=B_RAND):
    """随机指标零分布（R3）：每图独立置换距离向量后，取逐图 tau 均值。

    零模型含义：一个「保留了每图距离的多重集、但对应关系被随机打乱」的指标。
    这比「完全均匀随机」更严格，因为它保留了各指标自身的距离分布形状。
    """
    n, m = W.shape
    vals = []
    for _ in range(B):
        D = np.array([rng.permutation(m) for _ in range(n)], dtype=float)
        vals.append(float(np.mean([kendalltau(W[i], -D[i])[0] for i in range(n)])))
    return np.array(vals)


def perm_pvalues(W, objs, null, n_perm=None):
    """各指标相对零分布的经验 p 值，并给出 Bonferroni 校正判决。"""
    n = W.shape[0]
    N = len(null)
    if n_perm is None:
        n_perm = len(objs)
    out = []
    for k, D in objs.items():
        D = D.astype(float)
        obs = float(np.mean([kendalltau(W[i], -D[i])[0] for i in range(n)]))
        p = (np.sum(null >= obs) + 1) / (N + 1)
        out.append(dict(metric=k, observed=obs, p=p, p_bonf=min(1.0, p * n_perm)))
    return out


def compute(W, objs, outdir):
    n, m = W.shape
    names = list(objs.keys())
    rng = np.random.default_rng(SEED)

    # 形状校验
    for k, D in objs.items():
        if D.shape != (n, m):
            raise ValueError("metric %s has shape %s, which does not match the subjective matrix %s" % (k, D.shape, (n, m)))

    # R3 随机基线
    null = random_baseline(W, rng, B=B_RAND)
    rb_mean, rb_lo, rb_hi = float(null.mean()), \
        float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))

    rows = []
    for k in names:
        D = objs[k]
        mean, sd, lo, hi = boot_ci_per_image(W, D, rng)
        vals = {s: scheme_value(W, D, s) for s in SCHEMES}
        rows.append(dict(metric=k, mean=mean, sd=sd, ci_lo=lo, ci_hi=hi,
                         ci_width=hi - lo, **vals))

    # 各口径下的排名
    for s in SCHEMES:
        order = sorted(rows, key=lambda r: -r[s])
        for i, r in enumerate(order):
            r["rank_" + s] = i + 1

    # 排名一致性（R1 的核心证据：换口径排名是否变）
    rank_sets = {s: tuple(r["metric"] for r in sorted(rows, key=lambda r: -r[s]))
                 for s in SCHEMES}
    champ = {s: rank_sets[s][0] for s in SCHEMES}
    champ_stable = len(set(champ.values())) == 1

    os.makedirs(outdir, exist_ok=True)

    # Markdown 报表
    lines = []
    lines.append("# IRQA standard report (generated)\n")
    lines.append("Data: %d images x %d operators; bootstrap B=%d (resampling unit = image); null baseline B=%d\n"
                 % (n, m, B_BOOT, B_RAND))
    lines.append("\n## Table 1  Agreement and uncertainty\n")
    lines.append("| metric | mean per-image tau | sd | 95% CI | CI width | pooled tau | pairwise agreement | top-1 agreement |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: -r["mean"]):
        lines.append("| %s | %.3f | %.3f | [%.3f, %.3f] | %.3f | %.3f | %.3f | %.3f |"
                     % (r["metric"], r["mean"], r["sd"], r["ci_lo"], r["ci_hi"],
                        r["ci_width"], r["pooled"], r["pairwise"], r["top1"]))
    lines.append("\n**Random baseline (R3)**: mean per-image tau = %.3f, 95%% interval [%.3f, %.3f]"
                 % (rb_mean, rb_lo, rb_hi))
    lines.append("\n> Criterion: the interval above is descriptive - it says where the mean tau of a\n> metric unrelated to the data would land. Verdicts are taken from the paired,\n> within-image permutation test in Table 3, which is more sensitive than comparing\n> this interval with the metrics' bootstrap CIs (the two can disagree, because a\n> bootstrap CI reflects between-image heterogeneity, not the null). Reported\n> verdicts are the Table 3 ones.\n"
                 "")

    # 表 3：相对随机零分布的置换检验（R3）
    perm = perm_pvalues(W, objs, null, n_perm=len(objs))
    perm.sort(key=lambda r: r["p"])
    n_sig = sum(1 for r in perm if r["p"] < 0.05)
    n_bonf = sum(1 for r in perm if r["p_bonf"] < 0.05)
    lines.append("\n## Table 3  Permutation test against the random null (R3)\n")
    lines.append("Null model: the distance vector is permuted independently within each image\n(distance multiset preserved, correspondence shuffled); B=%d\n" % B_RAND)
    lines.append("| metric | observed | empirical p | Bonferroni p | verdict |")
    lines.append("|---|---|---|---|---|")
    for r in perm:
        verdict = "better than random" if r["p_bonf"] < 0.05 else (
            "nominal only" if r["p"] < 0.05 else "indistinguishable from random")
        lines.append("| %s | %.3f | %.4f | %.4f | %s |"
                     % (r["metric"], r["observed"], r["p"], r["p_bonf"], verdict))
    lines.append("\n**R3 verdict**: of %d metrics, **%d** reach nominal p<0.05; after\nBonferroni correction (alpha=0.05/%d) only **%d** remain."
                 ""
                 % (len(perm), n_sig, len(perm), n_bonf))
    if n_bonf < len(perm):
        lines.append("\nThe remaining %d metrics on this library **cannot be distinguished from a\nrandom ranking** - their non-zero correlations are not evidence that the\nmeasure works."
                     ""
                     % (len(perm) - n_bonf))
    lines.append("")

    lines.append("\n## Table 2  Ranking under each aggregation scheme (R1)\n")
    lines.append("| metric | " + " | ".join(SCHEME_CN[s] for s in SCHEMES) + " |")
    lines.append("|---|" + "---|" * len(SCHEMES))
    for r in sorted(rows, key=lambda r: r["rank_per_image"]):
        lines.append("| %s | " % r["metric"]
                     + " | ".join("#%d" % r["rank_" + s] for s in SCHEMES) + " |")
    lines.append("\n**Is the winner consistent across schemes**: %s" % ("yes" if champ_stable else "no"))
    if not champ_stable:
        lines.append("\nWinner per scheme:" + "; ".join("%s → %s" % (SCHEME_CN[s], champ[s])
                                            for s in SCHEMES))
        lines.append("\n> This means the conclusion *which metric is best* is itself protocol-\n> dependent: a single number cannot identify the best metric.\n"
                     "")

    # 结论行
    ciw = np.mean([r["ci_width"] for r in rows])
    gaps = []
    srt = sorted(rows, key=lambda r: -r["mean"])
    for a, b in zip(srt, srt[1:]):
        gaps.append(a["mean"] - b["mean"])
    if gaps:
        med_gap = float(np.median(gaps))
        lines.append("\n## Key quantities\n")
        lines.append("- mean CI width: **%.3f**" % ciw)
        lines.append("- median gap between adjacent metrics: **%.3f**" % med_gap)
        lines.append("- gap / CI width = **%.0f%%**  (well below 100%% means indistinguishable)"
                     % (med_gap / ciw * 100 if ciw else float("nan")))

    # 机读结果：供出图与审计直接取数，避免从 markdown 里正则抠数字
    stats = dict(
        n_images=int(n), n_operators=int(m), boot=int(B_BOOT), null_boot=int(B_RAND),
        null=dict(mean=rb_mean, lo=rb_lo, hi=rb_hi),
        metrics=[dict(metric=r["metric"], mean=r["mean"], sd=r["sd"],
                      ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], ci_width=r["ci_width"],
                      pooled=r["pooled"], pairwise=r["pairwise"], top1=r["top1"],
                      p=next((q["p"] for q in perm if q["metric"] == r["metric"]), None),
                      p_bonf=next((q["p_bonf"] for q in perm if q["metric"] == r["metric"]), None))
                 for r in sorted(rows, key=lambda r: -r["mean"])],
        key=dict(mean_ci_width=float(ciw), median_adjacent_gap=float(med_gap),
                 gap_over_ci_width=float(med_gap / ciw) if ciw else None,
                 n_nominal=int(n_sig), n_bonferroni=int(n_bonf),
                 champion_stable=bool(champ_stable)),
    )
    with open(os.path.join(outdir, "standard_report.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    md = "\n".join(lines) + "\n"
    md_path = os.path.join(outdir, "standard_report.md")
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)

    # CSV
    csv_path = os.path.join(outdir, "standard_report.csv")
    cols = ["metric", "mean", "sd", "ci_lo", "ci_hi", "ci_width"] + SCHEMES + \
           ["rank_" + s for s in SCHEMES]
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(("%.4f" % r[c]) if isinstance(r[c], float) else str(r[c])
                             for c in cols) + "\n")

    # 报告卡片模板（供 audit 用）
    card = {
        "R1_aggregation": {"answered": False,
                           "schemes_reported": [],
                           "note": "State the aggregation scheme; report at least two, with rankings"},
        "R2_uncertainty": {"answered": False,
                           "ci_reported": False, "resample_unit": "",
                           "note": "Report a bootstrap CI resampled by image"},
        "R3_baseline": {"answered": False,
                        "random_baseline_reported": False,
                        "note": "Report a random-ranking baseline and test whether the metric beats it"},
        "R4_protocol": {"answered": False,
                        "reference_visible": None, "n_raters_total": None,
                        "n_raters_per_image": None, "votes_per_pair": None,
                        "note": "Report the subjective protocol (reference visible or not, "
                                "total raters, raters per image, votes per pair, ties)"},
        "R5_commensurability": {"answered": False,
                                "design_type": "",
                                "note": "Cross-library claims must state whether the two designs are commensurable"},
        "R6_reproducibility": {"answered": False,
                               "code_url": "", "data_url": "", "seed": None,
                               "note": "Give code and data availability plus the random seed"},
        "R7_subjective_reliability": {"answered": False,
                                      "split_half_r": None,
                                      "reliability_sb": None,
                                      "ceiling": None,
                                      "note": "Report subjective reliability (split-half + Spearman-Brown)"
                                              " and the resulting ceiling"},
        "R8_item_count": {"answered": False,
                          "n_items": None, "effect_size_reported": False,
                          "note": "Report the number of items n; describe its effect via a standardised effect size, not CI width"},
        "L_implementation": {"answered": False, "metrics": {},
                             "note": "Every metric entering a conclusion must pass L1 rank agreement / L2 reference reproduction / "
                                     "L3 dynamic range; unused metrics need an excluded_reason"},
    }
    card_path = os.path.join(outdir, "report_card.json")
    with open(card_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)

    print("written: %s/standard_report.{json,md,csv}" % outdir)
    print("  " + md_path)
    print("  " + csv_path)
    print("  " + card_path)
    print("\n" + "-" * 60)
    print(md)
    return 0


# ------------------------------------------------------------------ 审计

RULES = [
    ("R1_aggregation", "declares the aggregation scheme, at least two"),
    ("R2_uncertainty", "bootstrap CI resampled by image"),
    ("R3_baseline", "random baseline, tested for significance"),
    ("R4_protocol", "subjective protocol (reference, raters, votes, ties)"),
    ("R5_commensurability", "cross-library commensurability stated"),
    ("R6_reproducibility", "code, data and seed given"),
    ("R7_subjective_reliability", "subjective reliability and ceiling"),
    ("R8_item_count", "n reported, effect via effect size"),
]


def _ok(key, v):
    if not isinstance(v, dict) or not v.get("answered"):
        return False
    if key == "R1_aggregation":
        return len(v.get("schemes_reported") or []) >= 2
    if key == "R2_uncertainty":
        return bool(v.get("ci_reported")) and bool(v.get("resample_unit"))
    if key == "R3_baseline":
        return bool(v.get("random_baseline_reported"))
    if key == "R4_protocol":
        # 注意：不能直接 and 串起来返回——and 返回的是最后一个操作数（会是 9），
        # 累加时会把通过数算成 16/8 这种荒谬值。
        # 被试人数接受两种写法：旧卡的 n_raters，或新卡拆分后的
        # n_raters_total / n_raters_per_image（全库总数与每图人数含义不同，
        # 混作一个字段会被读者误读）。
        n_ok = bool(v.get("n_raters")
                    or (v.get("n_raters_total") and v.get("n_raters_per_image")))
        return bool(v.get("reference_visible") is not None
                    and n_ok and v.get("votes_per_pair"))
    if key == "R5_commensurability":
        return bool(v.get("design_type"))
    if key == "R6_reproducibility":
        return bool(v.get("code_url")) and v.get("seed") is not None
    if key == "R7_subjective_reliability":
        rel, ceil = v.get("reliability_sb"), v.get("ceiling")
        if rel is None or ceil is None:
            return False
        try:
            rel, ceil = float(rel), float(ceil)
        except (TypeError, ValueError):
            return False
        # 信度须落在 (0,1]；天花板应等于 sqrt(信度)（容差 0.02）
        return 0 < rel <= 1 and abs(ceil - rel ** 0.5) < 0.02
    if key == "R8_item_count":
        return bool(v.get("n_items")) and bool(v.get("effect_size_reported"))
    return False


# 实现验证三级：R1–R8 检查「你怎么报告」，L1–L3 检查「你的指标实现对不对」。
# 二者缺一不可：一个口径写得非常规范的指标，也可能是实现错了的指标。
L1_MIN_POOLED = 0.80     # 与参考实现的池化排序一致率下限
L1_MIN_PAIRS = 100       # 参与一致率计算的算子对下限
L2_MAX_TOL = 0.10        # 复现已发表数值允许的最大容差（约 2 个标准误）
L3_RANGE = (0.6, 1.6)    # 图内区分度 ours/ref 的合理区间


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _check_L(m):
    """检查单个指标的实现验证记录，返回 (是否通过, 说明)。

    不进入结论的指标（used_in_paper=False）不要求通过，但必须写明排除理由，
    否则等于「悄悄丢掉一个对自己不利的指标」。
    """
    if not isinstance(m, dict):
        return False, "no record"

    if not m.get("used_in_paper"):
        why = (m.get("excluded_reason") or "").strip()
        if why:
            return True, "excluded: reason given"
        return False, "excluded but no excluded_reason"

    pa, npair = _num(m.get("pooled_agreement")), _num(m.get("n_pairs"))
    if pa is None or npair is None:
        return False, "L1 lacks pooled_agreement / n_pairs"
    if not (pa >= L1_MIN_POOLED and npair >= L1_MIN_PAIRS):
        return False, "L1 agreement %.3f over %d pairs (need >=%.2f and >=%d)" % (
            pa, int(npair), L1_MIN_POOLED, L1_MIN_PAIRS)

    rep, got, tol = m.get("reported"), m.get("reproduced"), _num(m.get("tolerance"))
    if not (isinstance(rep, list) and isinstance(got, list)
            and rep and len(rep) == len(got)):
        return False, "L2 needs reported and reproduced as two equal-length lists"
    vr = [_num(x) for x in rep]
    vg = [_num(x) for x in got]
    if None in vr or None in vg:
        return False, "L2 values are not parseable"
    if tol is None or tol <= 0 or tol > L2_MAX_TOL:
        return False, "L2 tolerance must be stated and lie in (0, %.2f]" % L2_MAX_TOL
    dev = max(abs(a - b) for a, b in zip(vr, vg))
    if dev > tol:
        return False, "L2 max deviation %.3f > tolerance %.3f" % (dev, tol)

    ours, ref = _num(m.get("dynamic_range_ours")), _num(m.get("dynamic_range_ref"))
    if ours is None or ref is None or ref <= 0:
        return False, "L3 lacks dynamic_range_ours / dynamic_range_ref"
    ratio = ours / ref
    if not (L3_RANGE[0] <= ratio <= L3_RANGE[1]):
        return False, "L3 ratio %.2f outside [%.1f, %.1f]; exclude the metric or justify" % (
            (ratio,) + L3_RANGE)
    return True, "L1 %.3f / L2 dev %.3f / L3 ratio %.2f" % (pa, dev, ratio)


def audit(card_path):
    with open(card_path, encoding="utf-8-sig") as f:  # 兼容编辑器保存的 BOM
        card = json.load(f)
    print("=" * 74)
    print("IRQA reporting-standard compliance check (R1-R8 reporting + L1-L3 implementation)")
    print("=" * 74)
    print("  %-4s %-38s %s" % ("item", "requirement", "status"))
    print("  " + "-" * 70)
    passed = 0
    for key, desc in RULES:
        ok = _ok(key, card.get(key))
        passed += ok
        print("  %-4s %-38s %s" % (key[:3], desc, "PASS" if ok else "missing"))

    print("  " + "-" * 70)
    metrics = ((card.get("L_implementation") or {}).get("metrics") or {})
    used = 0
    l_pass = 0
    if not metrics:
        print("  L    %-38s %s" % ("implementation validation (no record)", "missing"))
        l_ok = False
    else:
        for name in sorted(metrics):
            ok, msg = _check_L(metrics[name])
            if (metrics[name] or {}).get("used_in_paper"):
                used += 1
            l_pass += ok
            print("  %-4s %-38s %s" % (
                ("L·" + name)[:4], msg, "PASS" if ok else "FAIL"))
        l_ok = (l_pass == len(metrics)) and used >= 1
        if used < 1:
            print("  L    %-38s %s" % ("no metric enters the conclusion", "FAIL"))

    print("  " + "-" * 70)
    print("  R %d / %d  |  L %d / %d  |  %d metric(s) used"
          % (passed, len(RULES), l_pass, len(metrics), used))
    if passed < len(RULES) or not l_ok:
        print("\n  Missing items prevent independent verification; not submittable as is.")
        return 1
    print("\n  All items present: the report satisfies R1-R8 and every metric used\n  passes L1-L3. Reproducible and comparable.")
    return 0


# ------------------------------------------------------------------ CLI

def main():
    ap = argparse.ArgumentParser(description="IRQA reporting-standard checker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compute", help="generate the standard report")
    c.add_argument("--subj", required=True, help="subjective matrix (.mat/.csv/.npy)")
    c.add_argument("--obj-mat", required=True, help="objective distance matrices (.mat with several variables, or a directory)")
    c.add_argument("--out", default="out", help="output directory")

    a = sub.add_parser("audit", help="audit a report card")
    a.add_argument("--card", required=True, help="path to report_card.json")

    args = ap.parse_args()
    if args.cmd == "compute":
        W = load_subj(args.subj)
        objs = load_obj_dir(args.obj_mat)
        print("loaded: subjective %s; %d objective metric(s): %s"
              % (W.shape, len(objs), ", ".join(objs.keys())))
        return compute(W, objs, args.out)
    return audit(args.card)


if __name__ == "__main__":
    sys.exit(main())
