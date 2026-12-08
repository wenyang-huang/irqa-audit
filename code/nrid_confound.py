#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
跨库符号翻转的混淆排查
======================
必须排除的解释，按顺序：
  C1 缩放比不同（RetargetMe 混 0.50/0.75，NRID 只有 0.75）-> 分层重算
  C2 算子集不同（RetargetMe 含 cropping，NRID 无）-> 已用同族 5 算子对齐，再单独看 cr
  C3 投票口径/票数不同（NRID 每对 30 票）-> 看聚合层面：各算子平均票 vs 平均距离
  C4 数据错误（票的方向搞反）-> 检查票数最多的算子是不是视觉上最好的
"""

from __future__ import annotations

import os
import numpy as np
from scipy.stats import kendalltau, spearmanr

from eval_variants import d_cl, tau_vs_subj
from nrid_cl import boot_ci, PAIR, KIND
from verify_eh_cl import per_image_tau

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")


def main():
    rm = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    nr = np.load(os.path.join(HERE, "out", "feat_nrid.npz"), allow_pickle=True)
    import scipy.io as sio
    subj = sio.loadmat(os.path.join(DD, "retargetme", "subjData-ref_37.mat"),
                       squeeze_me=True, struct_as_record=False)
    Wr = subj[[k for k in subj if not k.startswith("__")][0]].data.astype(float)

    names = [str(x) for x in rm["names"]]
    ratio = np.array([n.rsplit("_", 1)[1] for n in names])
    rm_ops = [str(o) for o in rm["ops"]]
    sel = [rm_ops.index(PAIR[o]) for o in ["MO", "SCL", "SC", "SM", "WARP"]]
    D8 = d_cl(rm["cl"], KIND)
    D5 = D8[:, sel]
    W5 = Wr[:, sel]

    print("== C1 stratification by resizing ratio (RetargetMe, CL) ==")
    for r in sorted(set(ratio)):
        m = ratio == r
        for tag, D, W in [("8op", D8[m], Wr[m]), ("5op", D5[m], W5[m])]:
            t = tau_vs_subj(W, D)
            print(f"  ratio={r} {tag}  n={m.sum():2d}  mean={t.mean():+.3f} "
                  f"sd={t.std():.3f}  CI=[{boot_ci(t)[0]:+.3f},{boot_ci(t)[1]:+.3f}]")
    # 只用 0.75 子集和 NRID 比（同比例）
    m75 = ratio == "0.75"
    t75 = tau_vs_subj(W5[m75], D5[m75])
    nr_ok = nr["ok"].astype(bool)
    Dn = d_cl(nr["cl"], KIND)[nr_ok]
    Wn = nr["votes"][nr_ok]
    tn = tau_vs_subj(Wn, Dn)
    print(f"\n  same ratio (0.75), same 5 operators: RetargetMe {t75.mean():+.3f} (n={m75.sum()}) "
          f"vs NRID {tn.mean():+.3f} (n={len(tn)})  diff {tn.mean()-t75.mean():+.3f}")
    print(f"  standard error of the difference ~ {np.sqrt(t75.var()/len(t75)+tn.var()/len(tn)):.3f}")

    print("\n== C2 single-operator influence: drop one operator at a time and watch CL tau on RetargetMe ==")
    for k in range(8):
        keep = [j for j in range(8) if j != k]
        t = tau_vs_subj(Wr[:, keep], D8[:, keep])
        print(f"  dropping {rm_ops[k]:7s} -> mean={t.mean():+.3f} sd={t.std():.3f}")

    print("\n== C3 aggregate level: mean votes per operator vs. mean CL distance ==")
    print("  NRID:")
    mv = Wn.mean(0); md = Dn.mean(0)
    for i, o in enumerate(["MO", "SCL", "SC", "SM", "WARP"]):
        print(f"    {o:5s} votes {mv[i]:6.1f}  distance {md[i]:7.2f}")
    print(f"    operator-level spearman(votes, -distance) = {spearmanr(mv, -md)[0]:+.3f}")
    print("  RetargetMe (5 same-family):")
    mv2 = W5.mean(0); md2 = D5.mean(0)
    for i, o in enumerate(["MO", "SCL", "SC", "SM", "WARP"]):
        print(f"    {o:5s} votes {mv2[i]:6.1f}  distance {md2[i]:7.2f}")
    print(f"    operator-level spearman(votes, -distance) = {spearmanr(mv2, -md2)[0]:+.3f}")

    print("\n== C4 direction check on votes: the most-voted operator in each library ==")
    print(f"  NRID      : {['MO','SCL','SC','SM','WARP'][int(np.argmax(mv))]}")
    print(f"  RetargetMe: {[str(o) for o in rm['ops']][int(np.argmax(Wr.mean(0)))]}")

    print("\n== distribution difference (image-level tau) ==")
    print(f"  RetargetMe (0.75, 5op)  tau<0: {np.mean(t75<0)*100:.0f}%")
    print(f"  NRID                   tau<0: {np.mean(tn<0)*100:.0f}%")
    from scipy.stats import mannwhitneyu
    u = mannwhitneyu(t75, tn, alternative="two-sided")
    print(f"  Mann-Whitney p = {u.pvalue:.4f}")


if __name__ == "__main__":
    main()
