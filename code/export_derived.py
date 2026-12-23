#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 derived/ 里的三张派生数值表从特征缓存重建。

输入  code/out/feat_retargetme.npz、code/out/feat_nrid.npz（build_cache.py 生成）
      data/retargetme/subjData-ref_37.mat
输出  derived/retargetme_cl_distances.csv
      derived/nrid_cl_distances.csv
      derived/per_image_tau.csv

derived/nrid_votes.csv 是转录输入（由 parse_user_study.py --check 逐格对齐），
不在这里重建；derived/README.md 是文档，也不重建。
"""
import csv
import os

import numpy as np
import scipy.io as sio
from scipy.stats import kendalltau

from eval_variants import d_cl

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
DERIVED = os.path.join(HERE, "..", "derived")
DD = os.path.join(HERE, "..", "data")


def main():
    os.makedirs(DERIVED, exist_ok=True)
    rm = np.load(os.path.join(OUT, "feat_retargetme.npz"), allow_pickle=True)
    nr = np.load(os.path.join(OUT, "feat_nrid.npz"), allow_pickle=True)

    # --- RetargetMe 距离 ---
    D = d_cl(rm["cl"], "euclid")
    names, ops = rm["names"], rm["ops"]
    with open(os.path.join(DERIVED, "retargetme_cl_distances.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image", "ratio", "operator", "cl_distance"])
        for i, nm in enumerate(names):
            base, ratio = nm.rsplit("_", 1)
            for j, op in enumerate(ops):
                w.writerow([base, ratio, op, "%.6f" % D[i, j]])

    # --- NRID 距离 ---
    Dn = d_cl(nr["cl"], "euclid")
    with open(os.path.join(DERIVED, "nrid_cl_distances.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image", "operator", "cl_distance"])
        for i, nm in enumerate(nr["names"]):
            for j, op in enumerate(nr["ops"]):
                w.writerow([nm, op, "%.6f" % Dn[i, j]])

    # --- 逐图 tau ---
    subj = sio.loadmat(os.path.join(DD, "retargetme", "subjData-ref_37.mat"),
                       squeeze_me=True, struct_as_record=False)
    Wr = subj[[k for k in subj if not k.startswith("__")][0]].data.astype(float)
    rows = []
    for i, nm in enumerate(names):
        base, ratio = nm.rsplit("_", 1)
        t = kendalltau(Wr[i], -D[i])[0]
        rows.append(["RetargetMe", base, ratio, 8, "" if np.isnan(t) else "%.6f" % t])
    Wn = nr["votes"].astype(float)
    for i, nm in enumerate(nr["names"]):
        t = kendalltau(Wn[i], -Dn[i])[0]
        rows.append(["NRID", nm, "0.75", 5, "" if np.isnan(t) else "%.6f" % t])
    with open(os.path.join(DERIVED, "per_image_tau.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["library", "image", "ratio", "n_operators", "kendall_tau"])
        w.writerows(rows)

    print("written derived/{retargetme_cl_distances,nrid_cl_distances,per_image_tau}.csv")


if __name__ == "__main__":
    main()