#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CL 指标跨库：RetargetMe(8算子) / RetargetMe(5算子同族) / NRID(5算子)
====================================================================
回答两件事：
  1. 已验证的 CL 在第二库上给出什么数（Fig.1 的另一半)；
  2. 算子数 8 -> 5 时，逐图 tau 的离散度与均值 CI 怎么变（用户要的那个问题)。

设计要点：NRID 的 5 个算子（MO/SCL/SC/SM/WARP)在 RetargetMe 里有一一对应的
同族算子（multiop/scl/sc/sm/warp)，所以「8 -> 5」可以在同一库、同一指标、
同一批图上做，不用跨库比较来冒充算子数效应。

运行：python nrid_cl.py
"""

from __future__ import annotations

import os
import numpy as np
from scipy.stats import kendalltau

import irqa_metrics as M
from verify_eh_cl import per_image_tau
from eval_variants import d_cl, tau_vs_subj

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")
# NRID 算子 -> RetargetMe 同族算子
PAIR = {"MO": "multiop", "SCL": "scl", "SC": "sc", "SM": "sm", "WARP": "warp"}
KIND = "quant-perchan"


def boot_ci(x, n_boot=10000, seed=0):
    """对图重采样的 bootstrap 95% CI（图是独立单位)。"""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(tag, D, W):
    taus = tau_vs_subj(W, D)
    lo, hi = boot_ci(taus)
    sd_null = np.sqrt(2 * (2 * W.shape[1] + 5) / (9 * W.shape[1] * (W.shape[1] - 1)))
    z = taus.mean() / (sd_null / np.sqrt(len(taus)))
    return dict(tag=tag, n_img=len(taus), n_op=W.shape[1],
                mean=float(taus.mean()), sd=float(taus.std()),
                ci=(lo, hi), width=float(hi - lo),
                lo=float(taus.min()), hi_t=float(taus.max()),
                z=float(z), taus=taus)


def main():
    rm = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    nr = np.load(os.path.join(HERE, "out", "feat_nrid.npz"), allow_pickle=True)

    import scipy.io as sio
    subj = sio.loadmat(os.path.join(DD, "retargetme", "subjData-ref_37.mat"),
                       squeeze_me=True, struct_as_record=False)
    Wr = subj[[k for k in subj if not k.startswith("__")][0]].data.astype(float)

    D8 = d_cl(rm["cl"], KIND)
    rm_ops = [str(o) for o in rm["ops"]]
    sel = [rm_ops.index(PAIR[o]) for o in ["MO", "SCL", "SC", "SM", "WARP"]]
    D5 = d_cl(rm["cl"], KIND)[:, sel]
    W5 = Wr[:, sel]

    ok = nr["ok"].astype(bool)
    Dn = d_cl(nr["cl"], KIND)[ok]
    Wn = nr["votes"][ok]

    print(f"CL = {KIND}; NRID usable images {ok.sum()}/{len(ok)}\n")
    rows = [summarize("RetargetMe 8op", D8, Wr),
            summarize("RetargetMe 5op", D5, W5),
            summarize("NRID 5op", Dn, Wn)]
    print(f"{'setting':16s} {'img':>3s} {'op':>3s} {'mean tau':>9s} "
          f"{'sd':>6s} {'95%CI':>17s} {'width':>6s} {'z':>6s}")
    for r in rows:
        print(f"{r['tag']:16s} {r['n_img']:3d} {r['n_op']:3d} {r['mean']:+9.3f} "
              f"{r['sd']:6.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] "
              f"{r['width']:6.3f} {r['z']:6.2f}")

    d = rows[1]["width"] / rows[0]["width"]
    print(f"\nSame library, 5 operators: CI width {rows[0]['width']:.3f} -> {rows[1]['width']:.3f}"
          f" (x{d:.2f}), per-image sd {rows[0]['sd']:.3f} -> {rows[1]['sd']:.3f}")
    print(f"Cross-library, same 5 operators: RetargetMe {rows[1]['mean']:+.3f} vs NRID {rows[2]['mean']:+.3f}"
          f" (diff {rows[2]['mean']-rows[1]['mean']:+.3f})")

    # 两库并排：逐图 tau 分布的五数概括
    print("\nPer-image tau distribution:")
    for r in rows:
        q = np.percentile(r["taus"], [5, 25, 50, 75, 95])
        print(f"  {r['tag']:16s} P5..P95 = "
              + " ".join(f"{v:+.2f}" for v in q)
              + f"   tau<0: {np.mean(r['taus']<0)*100:.0f}%")

    np.savez(os.path.join(HERE, "out", "cl_two_lib.npz"),
             rm8=rows[0]["taus"], rm5=rows[1]["taus"], nrid=rows[2]["taus"])
    print("\nwritten out/cl_two_lib.npz")


if __name__ == "__main__":
    main()
