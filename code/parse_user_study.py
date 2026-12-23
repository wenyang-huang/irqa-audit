#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 NRID 的 user_study.html 解析成票数表
======================================
`user_study.html` 是 NRID 发布包里的投票统计页（Word 导出的单表 HTML）。
本脚本把它转成 `data/nrid/nrid_votes.csv`，供 `build_cache.py` 与 `reliability.py` 读取。

为什么必须有这一步
------------------
这张表原先由人工转写，转写件（`derived/nrid_votes.csv`）被当作"验证用副本"放进包，
但代码读的是 `data/nrid/nrid_votes.csv`，而 `fetch_data.py` 不提供它。
结果：任何干净 clone 跑到第 3 步必然 FileNotFoundError。
现在解析变成流水线里可再生成的一步，转写件退回它本来的角色——校验用的参考答案。

自检（解析错了会当场退出，不会静默产出错数）
--------------------------------------------
1. ID 不可重复；
2. 每行五列票数之和恒为 300（10 对 x 30 被试，NRID 的固定配额）——列错位会立刻崩；
3. `--check` 时与参考答案逐行逐格比对。

用法
----
    python parse_user_study.py
    python parse_user_study.py --check ../dist/.../derived/nrid_votes.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DD = os.path.join(HERE, "..", "data")

OPS = ["MO", "SCL", "SC", "SM", "WARP"]
VOTES_PER_ROW = 300          # 10 对 x 30 被试

_TAG = re.compile(r"<[^>]+>")
_ROW = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.S | re.I)
_CELL = re.compile(r"<td\b[^>]*>(.*?)</td>", re.S | re.I)
_ID = re.compile(r"^ours_\d+$")


def _text(cell):
    s = _TAG.sub("", cell)
    s = s.replace("&nbsp;", " ").replace("\xa0", " ")
    return s.strip()


def parse(path):
    """返回 [(id, [v1..v5]), ...]，顺序与 HTML 表格一致（不重排）。"""
    with open(path, encoding="utf-8-sig") as f:
        html = f.read()

    rows = []
    for chunk in _ROW.findall(html):
        cells = [_text(c) for c in _CELL.findall(chunk)]
        if len(cells) != len(OPS) + 1 or not _ID.match(cells[0]):
            continue
        try:
            votes = [int(c) for c in cells[1:]]
        except ValueError:
            continue
        rows.append((cells[0], votes))

    if not rows:
        raise SystemExit("parse failed: %s has no row with an ID + %d vote columns"
                         % (path, len(OPS)))

    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("parse failed: duplicate IDs; the table structure may have changed")

    for iid, votes in rows:
        if sum(votes) != VOTES_PER_ROW:
            raise SystemExit(
                "parse failed: vote counts of %s sum to %d, expected %d "
                "(columns may be misaligned)"
                % (iid, sum(votes), VOTES_PER_ROW))
    return rows


def write(rows, out):
    d = os.path.dirname(os.path.abspath(out))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id"] + OPS)
        for iid, votes in rows:
            w.writerow([iid] + votes)
    print("written %s (%d rows x %d operators)" % (out, len(rows), len(OPS)))


def check(rows, ref):
    with open(ref, encoding="utf-8-sig") as f:
        got = list(csv.reader(f))
    hdr, body = got[0], got[1:]
    if hdr != ["id"] + OPS:
        raise SystemExit("column headers differ: got %s, expected %s" % (hdr, ["id"] + OPS))

    mine = [[iid] + [str(v) for v in votes] for iid, votes in rows]
    if len(mine) != len(body):
        raise SystemExit("row count differs: parsed %d rows, reference has %d"
                         % (len(mine), len(body)))

    bad = [(a, b) for a, b in zip(mine, body) if a != b]
    if bad:
        for a, b in bad[:5]:
            print("  difference  parsed=%s  reference=%s" % (a, b))
        raise SystemExit("comparison failed: %d row(s) differ" % len(bad))

    print("check passed: %d rows x %d operators identical to %s"
          % (len(mine), len(OPS), os.path.basename(ref)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default=os.path.join(DD, "nrid", "user_study.html"))
    ap.add_argument("--out", default=os.path.join(DD, "nrid", "nrid_votes.csv"))
    ap.add_argument("--check", metavar="REF",
                    help="compare cell by cell against the reference CSV")
    a = ap.parse_args()

    rows = parse(a.html)
    write(rows, a.out)
    if a.check:
        check(rows, a.check)


if __name__ == "__main__":
    main()
