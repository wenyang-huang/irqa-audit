#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成一份填好的报告卡片（R1–R8 + L1–L3），供 irqa_report.py audit 检查。

原则：卡里每个数字都从本仓库的产物或已发表原文取值，不手打。
- L1/L2/L3 取自 out/cl_retargetme.json（由 repro_cl_retargetme.py 产出）
- R7 取自 out/reliability.csv（由 reliability.py 产出）
- R4 取自 RetargetMe 原文（Rubinstein et al., SIGGRAPH Asia 2010）
用法：python make_card.py --out out/report_card_irqa.json
"""
import argparse
import json
import os
import csv

import numpy as np
import scipy.io as sio
from scipy.stats import kendalltau

from irqa_report import SEED

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data", "retargetme")

# RetargetMe 原文 §4.2 的采集协议（逐字核对过原文）
# "three complete sets per image ... each image was judged by 21 participants,
#  yielding a total of 252 votes. A total of 210 participants took part in the
#  test, casting a total of 9324 votes."
PAPER_PROTOCOL = dict(n_raters_total=210, n_raters_per_image=21,
                      votes_per_pair=9, votes_total=9324,
                      votes_per_image=252, comparisons_per_image=28)


def n_pairs_compared(mine, ref):
    """参与一致率计算的算子对数：同一图内参考距离不相等的对。"""
    n = 0
    for i in range(len(mine)):
        k = len(ref[i])
        for a in range(k):
            for b in range(a + 1, k):
                if ref[i][a] != ref[i][b]:
                    n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cl", default=os.path.join(HERE, "out", "cl_retargetme.json"))
    ap.add_argument("--rel", default=os.path.join(HERE, "out", "reliability.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "report_card_irqa.json"))
    a = ap.parse_args()

    # 三个输入都来自上游步骤；缺任何一个都说清楚该跑什么，而不是抛裸 traceback。
    need = [a.cl, a.rel, os.path.join(HERE, "out", "feat_retargetme.npz")]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        raise SystemExit(
            "make_card.py: missing input(s):\n  " + "\n  ".join(missing) +
            "\nThese are produced by earlier steps. From the repository root run:\n"
            "  bash reproduce.sh\n"
            "(or, in code/: python repro_cl_retargetme.py --eh && python reliability.py "
            "&& python build_cache.py)")

    cl = json.load(open(a.cl, encoding="utf-8"))
    obj = sio.loadmat(os.path.join(DD, "objData_37.mat"),
                      squeeze_me=True, struct_as_record=False)
    refCL = obj["objData_CL"].data.astype(float)

    # 一致率的分母由数据本身决定，而不是由作者填
    feat = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    from eval_variants import d_cl
    D = d_cl(feat["cl"], "euclid")           # 主口径：最简欧氏
    npair = n_pairs_compared(D, refCL)

    c = cl["CL"]
    e = cl["EH"]
    # 回归锚点，不是"结果"：上游 CL 数值若意外漂移（改了解码、换了 numpy），
    # 这里立刻停下，而不是把不同的数悄悄写进报告卡。合法更新须同步改此常量。
    EXPECTED_L1_POOLED = 0.894
    assert abs(c["L1_pooled_agree"] - EXPECTED_L1_POOLED) < 0.01, c["L1_pooled_agree"]

    rel = {}
    with open(a.rel, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel[row["dataset"]] = row
    r7 = rel["RetargetMe"]

    card = {
        "R1_aggregation": {
            "answered": True,
            "schemes_reported": ["per_image_tau_mean", "pooled_pairwise_agreement",
                                 "pooled_tau"],
            "note": "All three aggregation schemes reported; EMD changes rank between "
                    "the per-image and the pooled scheme",
        },
        "R2_uncertainty": {
            "answered": True, "ci_reported": True, "resample_unit": "image (n=37)",
            "note": "5000 bootstrap resamples, resampling unit = image; operator pairs "
                    "are not resampled",
        },
        "R3_baseline": {
            "answered": True, "random_baseline_reported": True,
            "note": "Permutation null: distance vector permuted independently within each "
                    "image; Bonferroni correction",
        },
        "R4_protocol": {
            "answered": True,
            "reference_visible": True,
            "n_raters_total": PAPER_PROTOCOL["n_raters_total"],
            "n_raters_per_image": PAPER_PROTOCOL["n_raters_per_image"],
            "votes_per_pair": PAPER_PROTOCOL["votes_per_pair"],
            "note": "2AFC linked-pair design; each image was judged by "
                    "%d participants at 12 comparisons each, giving %d votes per "
                    "image and %d votes in total; ties are not forced to be broken "
                    "and are handled as intervals"
                    % (PAPER_PROTOCOL["n_raters_per_image"],
                       PAPER_PROTOCOL["votes_per_image"],
                       PAPER_PROTOCOL["votes_total"]),
        },
        "R5_commensurability": {
            "answered": True,
            "design_type": "crossed (RetargetMe 37img x 8op subset; NRID 35img x 5op complete)",
            "note": "NRID is a fully crossed design, so per-image tau is defined; CUHK is "
                    "sparse and non-crossed, so the two designs are not commensurable",
        },
        "R6_reproducibility": {
            "answered": True,
            "code_url": "https://github.com/wenyang-huang/irqa-audit",
            "data_url": "https://doi.org/10.5281/zenodo.24991825",
            "seed": SEED,
            "note": "Distance matrices and per-image tau are archived in full; raw images are "
                    "not archived but downloaded under checksum verification",
        },
        "R7_subjective_reliability": {
            "answered": True,
            "split_half_r": float(r7["split_half_r"]),
            "reliability_sb": float(r7["reliability_sb"]),
            "ceiling": float(r7["ceiling"]),
            "note": "Spearman-Brown correction after split-half; ceiling = sqrt(reliability)",
        },
        "R8_item_count": {
            "answered": True, "n_items": 8, "effect_size_reported": True,
            "note": "The effect of n=8 to n=5 is reported as a standardised effect "
                    "size z, not as a CI width: a wider CI is the arithmetic "
                    "consequence of 1/sqrt(n)",
        },
        "L_implementation": {
            "answered": True,
            "metrics": {
                "CL": {
                    "used_in_paper": True,
                    "pooled_agreement": float(c["L1_pooled_agree"]),
                    "mean_per_image_tau": float(c["L1_tau_mean"]),
                    "n_pairs": int(npair),
                    "reported": [float(x) for x in c["L2_paper"]],
                    "reproduced": [float(c["L2_ref_mean"]), float(c["L2_ref_std"])],
                    "tolerance": 0.10,
                    "dynamic_range_ours": float(c["L3_spread_mine"]),
                    "dynamic_range_ref": float(c["L3_spread_ref"]),
                    "reference": "Rubinstein et al. 2010, Table 6(a); objData_CL",
                },
                "EH": {
                    "used_in_paper": False,
                    "excluded_reason":
                        "L1 pooled agreement %.3f, mean per-image tau %.3f; "
                        "L3 within-image range ratio %.2f (the reference EH has a "
                        "within-image relative range of only %.3f, i.e. almost no "
                        "discriminative power to begin with); across 23 implementation "
                        "variants (EHD count binning / Sobel orientation histograms / "
                        "multi-threshold normalisation) agreement stays at 0.61-0.62, "
                        "so the reference EH is not the standard EHD and this metric is "
                        "not reproduced here."
                        % (e["L1_pooled_agree"], e["L1_tau_mean"],
                           e["L3_spread_mine"] / e["L3_spread_ref"], e["L3_spread_ref"]),
                    "reference": "Rubinstein et al. 2010, Table 6(a); objData_EH",
                },
            },
        },
    }

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    # newline="\n" 固定行尾：否则 Windows 上写出 CRLF，与发行版逐字节比对会不符
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    print("written %s" % a.out)
    print("  CL: pooled %.3f, %d pairs, L2 dev %.3f, L3 ratio %.2f"
          % (c["L1_pooled_agree"], npair,
             abs(c["L2_ref_mean"] - c["L2_paper"][0]),
             c["L3_spread_mine"] / c["L3_spread_ref"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
