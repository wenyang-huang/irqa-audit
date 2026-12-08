#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EH 第二轮探针：换「特征结构」而不是换归一化
============================================
第一轮已排除：L1/L2/chi2 x 归一化方式 x 阈值（全部 ~0.2）。
本轮只测两个结构上不同的标准写法：
  A. MPEG-7 EHD 不变，但距离用「原始计数」L1（对工作分辨率敏感 -> 与全局边缘量相关）
  B. Sobel 梯度方向直方图（4x4 cell x 4 方向，幅值阈值），L1
若仍不过 0.9，判定 EH 不可复现，停止。
"""

from __future__ import annotations

import os
import numpy as np

import irqa_metrics as M
from verify_eh_cl import Dataset, load_obj, find_paths, per_image_tau
from probe_eh_cl_variants import pooled_agree

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data", "retargetme")


def eh_raw(img, side=128, thresh=11.0):
    """MPEG-7 EHD 的计数版（不归一化）。"""
    g = M.box_resize(M.to_gray(img), side, side)
    bs = side // (2 * M.EH_GRID)          # 每 cell 的 2x2 块数
    b = g.reshape(M.EH_GRID * bs, 2, M.EH_GRID * bs, 2)
    a, bb, c, d = b[:, 0, :, 0], b[:, 0, :, 1], b[:, 1, :, 0], b[:, 1, :, 1]
    E = np.stack([np.abs(a - bb) + np.abs(c - d),
                  np.abs(a - c) + np.abs(bb - d),
                  (np.abs(a - d) + np.abs(bb - c)) / np.sqrt(2),
                  np.abs(a - bb - c + d) / np.sqrt(2)])
    lab = np.where(E.max(0) >= thresh, E.argmax(0), 4)
    hist = np.zeros((M.EH_GRID ** 2, 5))
    for r in range(M.EH_GRID):
        for cc in range(M.EH_GRID):
            sub = lab[r * bs:(r + 1) * bs, cc * bs:(cc + 1) * bs].ravel()
            hist[r * M.EH_GRID + cc] += np.bincount(sub, minlength=5)
    return hist.ravel()


def sobel_hist(img, side=256, thresh=30.0, nbins=4, normalize=True):
    """Sobel 梯度方向直方图：4x4 cell x nbins，L1。"""
    g = M.box_resize(M.to_gray(img), side, side)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi        # 0..pi 无向
    cell = side // M.EH_GRID
    hist = np.zeros((M.EH_GRID ** 2, nbins))
    q = np.minimum((ang / np.pi * nbins).astype(int), nbins - 1)
    m = mag >= thresh
    for r in range(M.EH_GRID):
        for c in range(M.EH_GRID):
            sl = (slice(r * cell, (r + 1) * cell), slice(c * cell, (c + 1) * cell))
            qq = q[sl][m[sl]]
            hist[r * M.EH_GRID + c] += np.bincount(qq, minlength=nbins)
    h = hist.ravel()
    if normalize and h.sum() > 0:
        h = h / h.sum()
    return h


def main(n_img=8):
    names, ref = load_obj(DD)
    ds = Dataset(os.path.join(DD, "dataset-20110512.zip"))
    idx = [0, 3, 7, 11, 15, 22, 29, 35][:n_img]

    res = {}
    refs = []
    for i in idx:
        src, outs, miss = find_paths(ds, names[i])
        if miss:
            continue
        img = ds.read(src)
        outs_img = [ds.read(o) for o in outs]
        for side in (64, 128, 256):
            d = [np.abs(eh_raw(img, side) - eh_raw(o, side)).sum() for o in outs_img]
            res.setdefault(f"A:EHraw@side{side}", []).append(d)
        for side in (128, 256):
            for th in (20.0, 40.0):
                h0 = sobel_hist(img, side, th)
                d = [np.abs(h0 - sobel_hist(o, side, th)).sum() for o in outs_img]
                res.setdefault(f"B:sobel{side}_t{int(th)}", []).append(d)
        refs.append(ref["EH"][i])

    refs = np.array(refs)
    print(f"\nn={len(refs)}\n{'variant':22s} {'mean_tau':>9s} {'pooled':>7s}")
    for k, v in res.items():
        mat = np.array(v)
        taus = [per_image_tau(mat[j], refs[j]) for j in range(len(refs))]
        print(f"{k:22s} {np.mean(taus):+9.3f} {pooled_agree(mat, refs):7.3f}")


if __name__ == "__main__":
    main()
