#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EH / CL 口径探针（小样本，用于选定唯一实现，不做大规模搜参）
============================================================
预声明 8 个候选，全部来自文献/标准里出现过的写法，不引入自由参数：
  EH: L1@norm, L1@pct, L2@pct, L1@raw, chi2@norm, thresh=0, thresh=8, thresh=16
  CL: 加权欧氏（未量化）, 量化后加权欧氏, 量化+去DC, 量化+逐通道欧氏相加
评估两个层次：
  (A) 与 objData 的逐图 tau（诊断用，不作为验收判据）
  (B) 与 objData 的池化一致率（1036 个算子对的排序一致比例）
"""

from __future__ import annotations

import os
import numpy as np
from scipy.stats import kendalltau

import irqa_metrics as M
from verify_eh_cl import Dataset, load_obj, find_paths, per_image_tau

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data", "retargetme")


def eh_dists(h0, hs):
    out = {}
    H = np.stack([h0] + hs)
    out["L1@norm"] = np.abs(H[1:] - H[0]).sum(1)
    Hp = H * 100.0
    out["L1@pct"] = np.abs(Hp[1:] - Hp[0]).sum(1)
    out["L2@pct"] = np.sqrt(((Hp[1:] - Hp[0]) ** 2).sum(1))
    out["chi2@norm"] = (((H[1:] - H[0]) ** 2) / (H[1:] + H[0] + 1e-9)).sum(1)
    return out


def cl_dists(v0, vs, w):
    V = np.stack([v0] + vs)
    d = V[1:] - V[0]
    out = {}
    out["w-euclid"] = np.sqrt((w * d * d).sum(1))
    q = np.round(V)
    dq = q[1:] - q[0]
    out["quant"] = np.sqrt((w * dq * dq).sum(1))
    # 逐通道欧氏后相加
    def perchan(x):
        a, b, c = x[:, :6], x[:, 6:9], x[:, 9:]
        return (np.sqrt((w[:6] * a * a).sum(1)) + np.sqrt((w[6:9] * b * b).sum(1))
                + np.sqrt((w[9:] * c * c).sum(1)))
    out["quant-perchan"] = perchan(dq)
    return out


def pooled_agree(mine_mat, ref_mat):
    """所有图所有算子对的排序一致率（并列对剔除）。"""
    ok = tot = 0
    for i in range(mine_mat.shape[0]):
        for a in range(8):
            for b in range(a + 1, 8):
                dm = mine_mat[i, a] - mine_mat[i, b]
                dr = ref_mat[i, a] - ref_mat[i, b]
                if dm == 0 or dr == 0:
                    continue
                tot += 1
                ok += int((dm > 0) == (dr > 0))
    return ok / max(tot, 1)


def main(n_img=8):
    names, ref = load_obj(DD)
    ds = Dataset(os.path.join(DD, "dataset-20110512.zip"))
    idx = [0, 3, 7, 11, 15, 22, 29, 35][:n_img]

    eh_res, cl_res = {}, {}
    eh_ref, cl_ref = [], []
    for i in idx:
        src, outs, miss = find_paths(ds, names[i])
        if miss:
            print("skip", names[i], miss[:2]); continue
        img = ds.read(src)
        # EH：四个阈值各算一次直方图
        hists = {}
        for th in (0.0, 8.0, 11.0, 16.0):
            hists[th] = M.eh_descriptor(img, thresh=th, normalize=True)
            for o in outs:
                hists.setdefault(("o", th), []).append(
                    M.eh_descriptor(ds.read(o), thresh=th, normalize=True))
        for th in (0.0, 8.0, 11.0, 16.0):
            d = eh_dists(hists[th], hists[("o", th)])
            for k, v in d.items():
                eh_res.setdefault(f"{k}|th={int(th)}", []).append(v)
        # CL
        v0 = M.cl_descriptor(img)
        vs = [M.cl_descriptor(ds.read(o)) for o in outs]
        w = np.concatenate([M.CL_W_Y, M.CL_W_C, M.CL_W_C])
        for k, v in cl_dists(v0, vs, w).items():
            cl_res.setdefault(k, []).append(v)
        eh_ref.append(ref["EH"][i]); cl_ref.append(ref["CL"][i])
        print("done", names[i])

    eh_ref = np.array(eh_ref); cl_ref = np.array(cl_ref)
    print(f"\nn={len(eh_ref)} images\n")
    print(f"{'variant':22s} {'mean_tau_vs_ref':>16s} {'pooled_agree':>13s}")
    for name, lst in list(eh_res.items()) + [(k, v) for k, v in cl_res.items()]:
        mat = np.array(lst)
        rf = eh_ref if name in eh_res else cl_ref
        taus = [per_image_tau(mat[j], rf[j]) for j in range(len(rf))]
        print(f"{name:22s} {np.mean(taus):+16.3f} {pooled_agree(mat, rf):13.3f}")


if __name__ == "__main__":
    main()
