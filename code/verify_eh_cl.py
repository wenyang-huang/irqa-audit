#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EH / CL 自实现 vs RetargetMe objData 的逐图对照
================================================
目的：在没有 ground truth 的第二库（NRID）上做指标之前，先在 RetargetMe 上
      证明「我的 EH/CL 实现与原文口径一致」。判据：逐图（8 个算子间）
      Kendall tau 的均值 > 0.9。

做法：
  对每张源图，取 8 个算子的重定向结果，分别算 descriptor 距离；
  与 objData 里同一张图的 8 个距离做秩相关。8 个点算一个 tau，
  37 张图得 37 个 tau -> 均值 / 中位数 / 最小 / 不达标张数。
  误差完全来自「实现口径」而不是主观数据，所以 tau 高就是实现对的。

运行：
    python verify_eh_cl.py --limit 3          # 先小样本试口径
    python verify_eh_cl.py                    # 全量 37 张
    python verify_eh_cl.py --scan-variants    # 口径敏感性（一次性看清）
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile

import numpy as np
from scipy.stats import kendalltau, spearmanr

import irqa_metrics as M

OPS = ["cr", "sv", "multiop", "sc", "scl", "sm", "sns", "warp"]  # objData 列序


def load_obj(data_dir):
    import scipy.io as sio
    m = sio.loadmat(os.path.join(data_dir, "objData_37.mat"),
                    squeeze_me=True, struct_as_record=False)
    names = [str(x) for x in m["objData_EH"].datasetNames]
    return names, {k: m["objData_" + k].data.astype(float)
                   for k in ["EH", "CL"]}


class Dataset:
    """直接从 zip 读图，避免解压 600MB。"""

    def __init__(self, zip_path):
        self.z = zipfile.ZipFile(zip_path)
        self.names = set(self.z.namelist())

    def read(self, path):
        from PIL import Image
        with self.z.open(path) as f:
            im = Image.open(io.BytesIO(f.read())).convert("RGB")
            return np.asarray(im)


def find_paths(ds, entry):
    """entry 形如 'BedRoom_0.75' -> (源图, [8 个算子图])"""
    img, ratio = entry.rsplit("_", 1)
    src = f"{img}/{img}.png"
    outs = [f"{img}/{img}_{ratio}_{op}.png" for op in OPS]
    missing = [p for p in [src] + outs if p not in ds.names]
    return src, outs, missing


def per_image_tau(mine, ref, method="tau-b"):
    if method == "tau-b":
        return kendalltau(mine, ref)[0]
    if method == "tau-a":
        n = len(mine)
        nc = nd = 0
        for i in range(n):
            for j in range(i + 1, n):
                dm, dr = mine[i] - mine[j], ref[i] - ref[j]
                if dm == 0 or dr == 0:
                    continue
                if (dm > 0) == (dr > 0):
                    nc += 1
                else:
                    nd += 1
        return (nc - nd) / (0.5 * n * (n - 1))
    raise ValueError(method)


def desc_pair(ds, src, outs, metric, **kw):
    """返回 mine(8,) 与源图、输出图的尺寸信息。"""
    img = ds.read(src)
    if metric == "EH":
        kwd = dict(thresh=kw.get("thresh", M.EH_THRESH),
                   normalize=kw.get("normalize", True),
                   gray_coeff=kw.get("gray_coeff", "bt601"))
        f = M.eh_descriptor; dist = M.eh_distance
    else:
        kwd = dict(use_dc=kw.get("use_dc", True))
        f = M.cl_descriptor; dist = M.cl_distance
    h0 = f(img, **kwd)
    mine = [dist(h0, f(ds.read(p), **kwd)) for p in outs]
    return np.array(mine), img.shape


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(here, "..", "data", "retargetme"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--metric", default="both", choices=["EH", "CL", "both"])
    ap.add_argument("--scan-variants", action="store_true")
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    dd = args.data_dir
    names, ref = load_obj(dd)
    ds = Dataset(os.path.join(dd, "dataset-20110512.zip"))
    idx = list(range(len(names)))
    if args.limit:
        idx = idx[: args.limit]

    work = []
    for i in idx:
        src, outs, miss = find_paths(ds, names[i])
        if miss:
            print(f"[SKIP] {names[i]} missing {len(miss)} file(s), e.g.: {miss[:2]}")
            continue
        work.append((i, src, outs))
    print(f"usable images {len(work)} / {len(idx)}\n")

    metrics = ["EH", "CL"] if args.metric == "both" else [args.metric]
    variants = {}
    if args.scan_variants:
        variants = {
            "EH": [("std norm", dict(normalize=True)),
                   ("raw cnt", dict(normalize=False)),
                   ("thresh=8", dict(normalize=True, thresh=8.0)),
                   ("thresh=16", dict(normalize=True, thresh=16.0)),
                   ("luma709", dict(normalize=True, gray_coeff="bt709"))],
            "CL": [("std dc", dict(use_dc=True)),
                   ("no dc", dict(use_dc=False))],
        }
    else:
        variants = {"EH": [("std", {})], "CL": [("std", {})]}

    results = {}
    for met in metrics:
        for vname, kw in variants[met]:
            taus, rhos, rows = [], [], []
            for i, src, outs in work:
                mine, shp = desc_pair(ds, src, outs, met, **kw)
                r = ref[met][i]
                t = per_image_tau(mine, r)
                taus.append(t)
                rows.append((names[i], mine, r))
                rhos.append(spearmanr(mine, r)[0])
            taus = np.array(taus, dtype=float)
            key = f"{met}:{vname}"
            results[key] = (taus, rows)
            print(f"[{key:14s}] n={len(taus)}  mean_tau={taus.mean():+.3f} "
                  f"median={np.median(taus):+.3f} min={taus.min():+.3f} "
                  f"#<0.9={int((taus < 0.9).sum())}  mean_rho={np.mean(rhos):+.3f}")

    # 明细：默认口径下最差三张
    for met in metrics:
        taus, rows = results[f"{met}:std"] if f"{met}:std" in results else results[f"{met}:{list(variants[met])[0][0]}"]
        order = np.argsort(taus)[:3]
        print(f"\n{met} worst three:")
        for o in order:
            nm, mine, r = rows[o]
            print(f"  {nm:28s} tau={taus[o]:+.3f}")
            print(f"    mine {np.round(mine, 2)}")
            print(f"    ref  {np.round(r, 2)}")

    if args.dump:
        np.savez(args.dump, **{f"{k}__tau": v[0] for k, v in results.items()})
        print(f"\nwritten {args.dump}")


if __name__ == "__main__":
    main()
