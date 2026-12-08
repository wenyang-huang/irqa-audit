#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从缓存做口径评估(不重读图片)
==============================
只回答三件事：
  1. CL 的距离写法(未量化 / 量化 / 量化逐通道)会不会改结论；
  2. CL 与原文 CL 的分歧是否集中在「原文自己几乎并列」的算子对上(并列诊断)；
  3. EH 为什么复现不了：图内区分度对比。
选择规则在跑之前写死：取pooled率最高者；若三者差距 < 0.05，取最简单的。
"""

from __future__ import annotations

import os
import numpy as np
from scipy.stats import kendalltau

import irqa_metrics as M
from verify_eh_cl import per_image_tau
from probe_eh_cl_variants import pooled_agree

HERE = os.path.dirname(os.path.abspath(__file__))
W_CL = np.concatenate([M.CL_W_Y, M.CL_W_C, M.CL_W_C])


def d_cl(V, kind):
    """V: (n, 9, 12)，第 0 列是源图。"""
    d = V[:, 1:, :] - V[:, :1, :]
    if kind == "euclid":
        return np.sqrt((W_CL * d * d).sum(-1))
    if kind == "quant":
        q = np.round(V)
        dq = q[:, 1:, :] - q[:, :1, :]
        return np.sqrt((W_CL * dq * dq).sum(-1))
    if kind == "quant-perchan":
        q = np.round(V)
        dq = q[:, 1:, :] - q[:, :1, :]
        parts = [np.sqrt((W_CL[:6] * dq[..., :6] ** 2).sum(-1)),
                 np.sqrt((W_CL[6:9] * dq[..., 6:9] ** 2).sum(-1)),
                 np.sqrt((W_CL[9:] * dq[..., 9:] ** 2).sum(-1))]
        return sum(parts)
    raise ValueError(kind)


def d_eh(H):
    return np.abs(H[:, 1:, :] - H[:, :1, :]).sum(-1)


def tau_vs_subj(W, D):
    return np.array([kendalltau(W[i], -D[i])[0] for i in range(W.shape[0])])


def bucket_agree(mine, ref):
    """按原文 |Δ| 分位分桶，看分歧是否集中在近似并列。"""
    dm = mine[:, :, None] - mine[:, None, :]
    dr = ref[:, :, None] - ref[:, None, :]
    iu = np.triu_indices(mine.shape[1], 1)
    dm, dr = dm[:, iu[0], iu[1]], dr[:, iu[0], iu[1]]
    m = dr != 0
    scale = np.abs(ref).mean(1, keepdims=True) * 0.05     # 相对 5% 作为「近似并列」界
    rows = []
    for lo, hi, tag in [(0, 1, "|dref| < 5% of mean"), (1, 2, "5%~20%"), (2, 1e9, ">20%")]:
        sel = m & (np.abs(dr) >= lo * scale) & (np.abs(dr) < hi * scale)
        if sel.sum() == 0:
            continue
        agree = ((dm > 0) == (dr > 0))[sel].mean()
        rows.append((tag, int(sel.sum()), float(agree)))
    return rows


def main():
    rm = np.load(os.path.join(HERE, "out", "feat_retargetme.npz"), allow_pickle=True)
    import scipy.io as sio
    dd = os.path.join(HERE, "..", "data", "retargetme")
    obj = sio.loadmat(os.path.join(dd, "objData_37.mat"), squeeze_me=True,
                      struct_as_record=False)
    refCL = obj["objData_CL"].data.astype(float)
    refEH = obj["objData_EH"].data.astype(float)
    subj = sio.loadmat(os.path.join(dd, "subjData-ref_37.mat"), squeeze_me=True,
                       struct_as_record=False)
    Wr = subj[[k for k in subj if not k.startswith("__")][0]].data.astype(float)
    subjb = sio.loadmat(os.path.join(dd, "subjData-blind_37.mat"), squeeze_me=True,
                        struct_as_record=False)
    Wb = subjb[[k for k in subjb if not k.startswith("__")][0]].data.astype(float)

    print("== CL distance formulations (37 images, 8 operators) ==")
    print(f"{'variant':14s} {'per-img tau':>8s} {'pooled':>9s} {'vs subj ref':>10s} "
          f"{'std':>6s} {'vs blind':>8s}")
    best = None
    for kind in ("euclid", "quant", "quant-perchan"):
        D = d_cl(rm["cl"], kind)
        taus = np.array([per_image_tau(D[i], refCL[i]) for i in range(len(D))])
        pa = pooled_agree(D, refCL)
        tr = tau_vs_subj(Wr, D); tb = tau_vs_subj(Wb, D)
        print(f"{kind:14s} {taus.mean():+8.3f} {pa:9.3f} {tr.mean():+10.3f} "
              f"{tr.std():6.3f} {tb.mean():+8.3f}")
        if best is None or pa > best[1]:
            best = (kind, pa)
    print(f"paper (Tab. 6a) CL: -0.068 / 0.301")

    kind = best[0]
    D = d_cl(rm["cl"], kind)
    print(f"\n== Tie diagnosis ({kind})==")
    for tag, n, a in bucket_agree(D, refCL):
        print(f"  {tag:16s} pairs {n:4d}  agreement {a:.3f}")

    print("\n== EH (standard MPEG-7 EHD + L1) ==")
    Dh = d_eh(rm["eh"])
    taus = np.array([per_image_tau(Dh[i], refEH[i]) for i in range(len(Dh))])
    pa = pooled_agree(Dh, refEH)
    tr = tau_vs_subj(Wr, Dh)
    print(f"  per-img tau {taus.mean():+.3f}  pooled {pa:.3f}  "
          f"vs subj {tr.mean():+.3f}/{tr.std():.3f}  paper +0.004/0.334")
    def sp(D):
        return float(np.mean((D.max(1) - D.min(1)) / np.maximum(D.mean(1), 1e-9)))
    print(f"  within-image relative range, ours {sp(Dh):.3f} / paper {sp(refEH):.3f}")
    Dc = d_cl(rm["cl"], kind)
    print(f"  (for contrast, CL: ours {sp(Dc):.3f} / paper {sp(refCL):.3f})")
    print("\n== Tie diagnosis (EH)==")
    for tag, n, a in bucket_agree(Dh, refEH):
        print(f"  {tag:16s} pairs {n:4d}  agreement {a:.3f}")


if __name__ == "__main__":
    main()
