#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把要写进报告的数字统一算一遍（禁止手算）
========================================
输出一段可直接粘贴的数字块。所有 CI 都是对图重采样 10000 次的 bootstrap。
"""

from __future__ import annotations

import itertools
import os
import numpy as np
from scipy.stats import kendalltau, mannwhitneyu

from eval_variants import d_cl, tau_vs_subj
from nrid_cl import boot_ci, PAIR
from verify_eh_cl import per_image_tau
from probe_eh_cl_variants import pooled_agree

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")
OPS5 = ["MO", "SCL", "SC", "SM", "WARP"]


def sd_null(n):
    return np.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))


def block(tag, D, W):
    t = tau_vs_subj(W, D)
    m, s = t.mean(), t.std()
    lo, hi = boot_ci(t)
    z = m / (sd_null(W.shape[1]) / np.sqrt(len(t)))
    print(f"  {tag:22s} n_img={len(t):2d} n_op={W.shape[1]}  "
          f"tau={m:+.3f} sd={s:.3f} CI=[{lo:+.3f},{hi:+.3f}] w={hi-lo:.3f} z={z:+.2f}")
    return t, m, s, lo, hi, z


def main():
    rm = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    nr = np.load(os.path.join(HERE, "out", "feat_nrid.npz"), allow_pickle=True)
    import scipy.io as sio
    s = sio.loadmat(os.path.join(DD, "retargetme", "subjData-ref_37.mat"),
                    squeeze_me=True, struct_as_record=False)
    Wr = s[[k for k in s if not k.startswith("__")][0]].data.astype(float)
    sb = sio.loadmat(os.path.join(DD, "retargetme", "subjData-blind_37.mat"),
                     squeeze_me=True, struct_as_record=False)
    Wb = sb[[k for k in sb if not k.startswith("__")][0]].data.astype(float)
    obj = sio.loadmat(os.path.join(DD, "retargetme", "objData_37.mat"),
                      squeeze_me=True, struct_as_record=False)
    refCL = obj["objData_CL"].data.astype(float)
    refEH = obj["objData_EH"].data.astype(float)
    names = [str(x) for x in rm["names"]]
    ratio = np.array([n.rsplit("_", 1)[1] for n in names])
    rm_ops = [str(o) for o in rm["ops"]]
    sel = [rm_ops.index(PAIR[o]) for o in OPS5]
    ok = nr["ok"].astype(bool)
    Wn = nr["votes"][ok]

    print("== A. agreement of CL with the published values (diagnostic) ==")
    for kind in ("euclid", "quant", "quant-perchan"):
        D = d_cl(rm["cl"], kind)
        t = np.array([per_image_tau(D[i], refCL[i]) for i in range(len(D))])
        print(f"  {kind:13s} per-img tau={t.mean():+.3f} pooled agree={pooled_agree(D, refCL):.3f}")

    print("\n== B. reproducing Table 6(a) (acceptance) ==")
    for kind in ("euclid", "quant-perchan"):
        D = d_cl(rm["cl"], kind)
        for nm, W in (("ref", Wr), ("blind", Wb)):
            t = tau_vs_subj(W, D)
            print(f"  {kind:13s} vs {nm:5s}: {t.mean():+.3f} / {t.std():.3f}")
    print("  paper Tab. 6(a) CL(ref): -0.068 / 0.301")

    print("\n== C. both libraries side by side (primary convention: euclid) ==")
    t8, m8, s8, lo8, hi8, z8 = block("RetargetMe 8op", d_cl(rm["cl"], "euclid"), Wr)
    t5, m5, s5, lo5, hi5, z5 = block("RetargetMe 5op", d_cl(rm["cl"], "euclid")[:, sel], Wr[:, sel])
    tn, mn, sn, lon, hin, zn = block("NRID 5op", d_cl(nr["cl"], "euclid")[ok], Wn)
    m75 = ratio == "0.75"
    t75, m75_, s75, lo75, hi75, z75 = block("RetargetMe 0.75 5op",
                                            d_cl(rm["cl"], "euclid")[m75][:, sel],
                                            Wr[m75][:, sel])
    print(f"\n  same ratio, same operators, difference: {mn-m75_:+.3f}  SE={np.sqrt(t75.var()/len(t75)+tn.var()/len(tn)):.3f}"
          f"  z={(mn-m75_)/np.sqrt(t75.var()/len(t75)+tn.var()/len(tn)):+.2f}")
    u = mannwhitneyu(t75, tn, alternative="two-sided")
    print(f"  per-image tau distribution difference, Mann-Whitney p={u.pvalue:.4f}")
    print(f"  fraction tau<0: RM0.75 {np.mean(t75<0)*100:.0f}% vs NRID {np.mean(tn<0)*100:.0f}%")

    print("\n== D. operator count k -> observed vs. theoretical CI width ==")
    for k in (8, 5, 3):
        subs = list(itertools.combinations(range(8), k))
        w_obs = []
        for sub in subs:
            t = tau_vs_subj(Wr[:, list(sub)], d_cl(rm["cl"], "euclid")[:, list(sub)])
            t = t[~np.isnan(t)]
            if len(t) < 5:
                continue
            a, b = boot_ci(t, n_boot=2000, seed=3)
            w_obs.append((b - a) / (sd_null(k) / np.sqrt(len(t))))   # 相对零分布的理论宽
        print(f"  k={k}: subsets {len(subs):2d}  CI width / theoretical = {np.mean(w_obs):.2f} "
              f"(sd_null={sd_null(k):.3f})")
    print(f"  theoretical ratio sd_null(5)/sd_null(8) = {sd_null(5)/sd_null(8):.2f}")
    print(f"  observed CI width ratio = {(hi5-lo5)/(hi8-lo8):.2f}")

    print("\n== E. EH verdict (diagnostic) ==")
    Dh = np.abs(rm["eh"][:, 1:, :] - rm["eh"][:, :1, :]).sum(-1)
    t = np.array([per_image_tau(Dh[i], refEH[i]) for i in range(len(Dh))])
    print(f"  per-img tau={t.mean():+.3f} pooled agree={pooled_agree(Dh, refEH):.3f}")
    th = tau_vs_subj(Wr, Dh)
    print(f"  vs subjective {th.mean():+.3f}/{th.std():.3f}  | paper +0.004/0.334")
    for nm, D in (("mine", Dh), ("ref", refEH)):
        sp = np.mean((D.max(1) - D.min(1)) / D.mean(1))
        print(f"  {nm} within-image relative range {sp:.3f}")


if __name__ == "__main__":
    main()
