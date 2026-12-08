#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
结论是否依赖 CL 的距离写法（三种写法 x 三个设定）
=================================================
预设规则：三种写法若给出同一结论，取最简单的 euclid 作为主口径，
其余作为敏感性附录。这个规则在看到 NRID 结果之前写定。
"""

from __future__ import annotations

import os
import numpy as np

from eval_variants import d_cl, tau_vs_subj
from nrid_cl import boot_ci, PAIR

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
    ok = nr["ok"].astype(bool)
    Wn = nr["votes"][ok]

    print(f"{'variant':14s} {'RM8':>16s} {'RM5':>16s} {'RM0.75-5':>16s} {'NRID5':>16s}")
    for kind in ("euclid", "quant", "quant-perchan"):
        D8 = d_cl(rm["cl"], kind); D5 = D8[:, sel]
        Dn = d_cl(nr["cl"], kind)[ok]
        cells = []
        for D, W in [(D8, Wr), (D5, Wr[:, sel]), (D5[ratio == "0.75"], Wr[ratio == "0.75"][:, sel]),
                     (Dn, Wn)]:
            t = tau_vs_subj(W, D)
            lo, hi = boot_ci(t)
            cells.append(f"{t.mean():+.3f}[{lo:+.2f},{hi:+.2f}]")
        print(f"{kind:14s} " + " ".join(f"{c:>16s}" for c in cells))

    print("\n(brackets are 95% CIs from bootstrapping over images; consistency means both\nintervals exclude 0, or both include 0)")


if __name__ == "__main__":
    main()
