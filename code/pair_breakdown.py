#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
逐算子对拆解：两库的差异到底出在哪一对
======================================
对每个算子对（共 10 对），统计「指标排序与主观排序一致」的图占比。
这比一个总数更能说明机制：如果差异集中在少数几对上，就能在正文里点名。
"""

from __future__ import annotations

import itertools
import os
import numpy as np

from eval_variants import d_cl
from nrid_cl import PAIR, KIND

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")
OPS5 = ["MO", "SCL", "SC", "SM", "WARP"]


def pair_table(D, W):
    """返回 {(a,b): (agreement, n_used)}"""
    out = {}
    for a, b in itertools.combinations(range(len(OPS5)), 2):
        dd = D[:, a] - D[:, b]
        dv = W[:, a] - W[:, b]
        m = (dd != 0) & (dv != 0)
        out[(OPS5[a], OPS5[b])] = (float(((dd > 0) == (dv < 0))[m].mean()), int(m.sum()))
    return out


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
    sel = [rm_ops.index(PAIR[o]) for o in OPS5]
    D5 = d_cl(rm["cl"], KIND)[:, sel]
    m75 = ratio == "0.75"
    ok = nr["ok"].astype(bool)
    Dn = d_cl(nr["cl"], KIND)[ok]

    t_rm = pair_table(D5[m75], Wr[m75][:, sel])
    t_nr = pair_table(Dn, nr["votes"][ok])
    t_rm8 = pair_table(d_cl(rm["cl"], KIND)[:, sel], Wr[:, sel])

    print(f"CL={KIND}; RetargetMe restricted to ratio 0.75 ({m75.sum()} images), same ratio as NRID\n")
    print(f"{'pair':12s} {'RM all':>8s} {'RM0.75':>8s} {'NRID':>8s} {'flip?':>6s}")
    flips = []
    for k in t_rm:
        a8, _ = t_rm8[k]; a7, _ = t_rm[k]; an, _ = t_nr[k]
        flag = "YES" if (a7 < 0.5) != (an < 0.5) else ""
        print(f"{k[0]+'-'+k[1]:12s} {a8:8.2f} {a7:8.2f} {an:8.2f} {flag:>6s}")
        if flag:
            flips.append((k, a7, an))
    print(f"\nOperator pairs crossing 0.5: {len(flips)}/10; pooled agreement RM0.75="
          f"{np.mean([t_rm[k][0] for k in t_rm]):.3f} NRID="
          f"{np.mean([t_nr[k][0] for k in t_nr]):.3f}")


if __name__ == "__main__":
    main()
