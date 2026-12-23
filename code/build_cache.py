#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把两个库的描述子预先算好存盘（只算一次，后续所有口径实验读缓存）
==============================================================
RetargetMe: 37 张 x (1 源 + 8 算子)   -> out/feat_retargetme.npz
NRID      : 35 张 x (1 源 + 5 算子)   -> out/feat_nrid.npz

存的是描述子本身（CL 12 维、EH 80 维），不是距离。这样换距离/换口径
不用重读图片，也保证两库用完全相同的实现。
"""

from __future__ import annotations

import os
import time

import numpy as np

import irqa_metrics as M
from verify_eh_cl import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")

RM_OPS = ["cr", "sv", "multiop", "sc", "scl", "sm", "sns", "warp"]
NRID_OPS = ["MO", "SCL", "SC", "SM", "WARP"]
NRID_DIR = {"MO": "mo", "SCL": "scaling", "SC": "seam", "SM": "shift", "WARP": "warp"}
NRID_TAG = {"MO": "multiop", "SCL": "scal", "SC": "seam", "SM": "shif", "WARP": "warp"}


def feats(ds, path):
    img = ds.read(path)
    return M.cl_descriptor(img), M.eh_descriptor(img), img.shape


def build_rm():
    import scipy.io as sio
    names = [str(x) for x in sio.loadmat(
        os.path.join(DD, "retargetme", "objData_37.mat"),
        squeeze_me=True, struct_as_record=False)["objData_EH"].datasetNames]
    ds = Dataset(os.path.join(DD, "retargetme", "dataset-20110512.zip"))
    n, ops = len(names), RM_OPS
    cl = np.zeros((n, len(ops) + 1, 12))
    eh = np.zeros((n, len(ops) + 1, 80))
    ok = np.zeros(n, bool)
    for i, e in enumerate(names):
        img, ratio = e.rsplit("_", 1)
        src = f"{img}/{img}.png"
        outs = [f"{img}/{img}_{ratio}_{o}.png" for o in ops]
        if any(p not in ds.names for p in [src] + outs):
            print("  skip", e); continue
        c, h, _ = feats(ds, src); cl[i, 0], eh[i, 0] = c, h
        for j, p in enumerate(outs, 1):
            c, h, _ = feats(ds, p); cl[i, j], eh[i, j] = c, h
        ok[i] = True
        print(f"  {i+1}/{n} {e}")
    np.savez(os.path.join(HERE, "out", "feat_retargetme.npz"),
             names=np.array(names), ops=np.array(ops), cl=cl, eh=eh, ok=ok)
    print("saved feat_retargetme.npz", ok.sum(), "rows")


def build_nrid():
    import csv
    fp = os.path.join(DD, "nrid", "nrid_votes.csv")
    if not os.path.exists(fp):
        raise SystemExit(
            "missing %s\nrun `python parse_user_study.py` first "
            "(it parses the vote counts from user_study.html)" % fp)
    rows = list(csv.DictReader(open(fp, encoding="utf-8-sig")))
    ds = Dataset(os.path.join(DD, "nrid", "NRID20130902.zip"))
    ids = [r["id"] for r in rows]
    n, ops = len(ids), NRID_OPS
    cl = np.zeros((n, len(ops) + 1, 12))
    eh = np.zeros((n, len(ops) + 1, 80))
    ok = np.zeros(n, bool)
    for i, iid in enumerate(ids):
        src = f"src/{iid}_aaa.jpg"
        outs = []
        for o in ops:
            cands = [f"{NRID_DIR[o]}/{iid}_{NRID_TAG[o]}_0.75.jpg",
                     f"{NRID_DIR[o]}/{iid}_{NRID_TAG[o]}.jpg"]   # 部分图无比例后缀
            hit = next((c for c in cands if c in ds.names), None)
            if hit is None:
                outs.append(cands[0]); continue
            outs.append(hit)
        if any(p not in ds.names for p in [src] + outs):
            print("  skip", iid, [p for p in [src] + outs if p not in ds.names]); continue
        c, h, _ = feats(ds, src); cl[i, 0], eh[i, 0] = c, h
        for j, p in enumerate(outs, 1):
            c, h, _ = feats(ds, p); cl[i, j], eh[i, j] = c, h
        ok[i] = True
        print(f"  {i+1}/{n} {iid}")
    np.savez(os.path.join(HERE, "out", "feat_nrid.npz"),
             names=np.array(ids), ops=np.array(ops), cl=cl, eh=eh, ok=ok,
             votes=np.array([[float(r[o]) for o in ops] for r in rows]))
    print("saved feat_nrid.npz", ok.sum(), "rows")


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    t = time.time()
    print("== RetargetMe =="); build_rm()
    print("== NRID =="); build_nrid()
    print(f"total time {time.time()-t:.1f}s")
