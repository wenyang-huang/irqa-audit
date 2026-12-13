# -*- coding: utf-8 -*-
"""解析 RetargetMe 官方完整用户数据库 survey-20100824.sql

目的
----
官方分析集只有 37 张图 x 8 算子（subjData-ref_37.mat）。
下载页另提供"完整用户数据（更多用户、更多图像）"的 MySQL dump，
此前从未被使用。本脚本把它还原成可分析的表格，重点回答：

  完整库里是否包含 1.25 / 1.50 这两个"放大"比例的评价数据？
  ——若不包含，则"高缩放比标注不存在"成立；
  ——若包含，则缩放比作为自变量的分析在免新采数据下是可能的。

表结构（来自 dump 的 CREATE TABLE）
  images(id,name,width,height)
  datasets(id, imid, r, dim, filter, mode)        r = 缩放比
  results(id, did, filename, opid)                did -> datasets.id
  comparisons(sid, cid, did, res1, res2, selected, ctime, options, qtime)
  operators(id,name)

输出
----
out/rm_full_datasets.csv   每个 dataset 一行（图、比例、算子组合数）
out/rm_full_votes.csv      每个 (dataset, 被选中的算子) 的胜场计数
out/rm_full_ratio_stats.csv 按比例汇总
"""
import csv
import os
import re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SQL = os.path.join(HERE, "..", "data", "retargetme", "survey.sql")
OUT = os.path.join(HERE, "out")


def split_tuples(body):
    """把 "(1,'a',2),(3,'b',4)" 切成 [[...],[...]]，正确处理引号内逗号与转义。"""
    rows, cur, field, in_q, esc = [], [], [], False, False
    for ch in body:
        if esc:
            field.append(ch)
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if in_q:
            if ch == "'":
                in_q = False
            else:
                field.append(ch)
            continue
        if ch == "'":
            in_q = True
            continue
        if ch == "(" and not cur:
            cur = [""]
            continue
        if ch == "," and cur:
            cur.append("")
            continue
        if ch == ")" and cur:
            cur[-1] = "".join(cur[-1:])
            rows.append(cur[:])
            cur = []
            continue
        if cur:
            cur[-1] += ch
    return rows


def parse_dump(path):
    s = open(path, encoding="utf-8", errors="ignore").read()
    tables = defaultdict(list)
    for m in re.finditer(r"insert\s+into\s+`(\w+)`\s*\(([^)]*)\)\s*values\s*", s, re.I):
        name = m.group(1)
        cols = [c.strip().strip("`") for c in m.group(2).split(",")]
        # 取到匹配的下一个 ";"（该 insert 结束）
        end = s.find(";", m.end())
        body = s[m.end():end]
        # 用括号深度切分元组
        depth, start, tuples = 0, None, []
        in_q, esc = False, False
        for i, ch in enumerate(body):
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if in_q:
                if ch == "'":
                    in_q = False
                continue
            if ch == "'":
                in_q = True
                continue
            if ch == "(":
                if depth == 0:
                    start = i + 1
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and start is not None:
                    tuples.append(body[start:i])
                    start = None
        for t in tuples:
            vals, cur, in_q, esc = [], "", False, False
            for ch in t:
                if esc:
                    cur += ch
                    esc = False
                    continue
                if ch == "\\":
                    esc = True
                    continue
                if in_q:
                    if ch == "'":
                        in_q = False
                    else:
                        cur += ch
                    continue
                if ch == "'":
                    in_q = True
                    continue
                if ch == ",":
                    vals.append(cur.strip())
                    cur = ""
                    continue
                cur += ch
            vals.append(cur.strip())
            if len(vals) == len(cols):
                tables[name].append(dict(zip(cols, vals)))
    return tables


def main():
    os.makedirs(OUT, exist_ok=True)
    t = parse_dump(SQL)
    print("tables parsed and their row counts:")
    for k, v in sorted(t.items(), key=lambda x: -len(x[1])):
        print("  %-20s %6d rows  cols=%s" % (k, len(v), list(v[0].keys()) if v else []))

    imgs = {int(r["id"]): r["name"] for r in t["images"]}
    ds = {}
    for r in t["datasets"]:
        ds[int(r["id"])] = {"imid": int(r["imid"]), "r": float(r["r"]),
                            "dim": r.get("dim"), "mode": r.get("mode")}

    # ---- comparisons：selected 指向 1 或 2（第 1/2 个被选者）----
    # res1/res2 是 results.id
    res = {int(r["id"]): r for r in t["results"]}
    print("\nresults rows %d, comparisons rows %d" % (len(res), len(t["comparisons"])))

    # 比例分布（按 dataset）
    ratio_cnt = Counter(d["r"] for d in ds.values())
    print("\nKEY: distribution of resizing ratios over all datasets in the full library:")
    for r in sorted(ratio_cnt):
        print("   r=%.2f  datasets %4d" % (r, ratio_cnt[r]))

    # 有投票的 dataset
    voted = set()
    for c in t["comparisons"]:
        voted.add(int(c["did"]))
    vr = Counter(ds[d]["r"] for d in voted if d in ds)
    print("\ndatasets with votes %d / %d" % (len(voted), len(ds)))
    print("distribution over datasets that received votes:")
    for r in sorted(vr):
        print("   r=%.2f  %4d datasets" % (r, vr[r]))

    # ---- 组装 votes ----
    # 实测确认（见 survey.sql 原始行）：
    #   comparisons.res1 / res2 是【算子编号 opid】，不是 results.id
    #   （results.id 列在 dump 中恒为 1，不可用）
    #   comparisons.selected 直接就是【被选中的算子编号】，不是 1/2 索引
    wins = Counter()
    bad = 0
    for c in t["comparisons"]:
        did = int(c["did"])
        try:
            r1, r2, sel = int(c["res1"]), int(c["res2"]), int(c["selected"])
        except (ValueError, KeyError):
            bad += 1
            continue
        if sel not in (r1, r2):
            bad += 1
            continue
        lose = r2 if sel == r1 else r1
        wins[(did, sel)] += 1
    print("unparseable comparisons rows: %d / %d" % (bad, len(t["comparisons"])))

    ops = {int(r["id"]): r["name"] for r in t["operators"]}
    print("\noperator table:", ops)

    # 每 dataset 覆盖的算子数
    per_ds_ops = defaultdict(set)
    for (did, opid) in wins:
        per_ds_ops[did].add(opid)
    nops = Counter(len(v) for v in per_ds_ops.values())
    print("\noperators covered per dataset:", dict(sorted(nops.items())))

    # 写出
    with open(os.path.join(OUT, "rm_full_ratio_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ratio", "n_dataset", "n_dataset_voted", "n_comparison"])
        comp_by_r = Counter(ds[int(c["did"])]["r"] for c in t["comparisons"]
                            if int(c["did"]) in ds)
        for r in sorted(ratio_cnt):
            w.writerow([r, ratio_cnt[r], vr.get(r, 0), comp_by_r.get(r, 0)])

    with open(os.path.join(OUT, "rm_full_votes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset_id", "image", "ratio", "opid", "operator", "wins"])
        for (did, opid), n in sorted(wins.items()):
            d = ds.get(did, {})
            w.writerow([did, imgs.get(d.get("imid"), "?"), d.get("r"),
                        opid, ops.get(opid, "?"), n])

    print("\nwritten: %s/rm_full_ratio_stats.csv, rm_full_votes.csv" % OUT)


if __name__ == "__main__":
    main()
