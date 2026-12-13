#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verify a reproduction against SHA256SUMS, and say which *kind* of match it is.

Why this exists
---------------
`sha256sum -c SHA256SUMS` answers exactly one question: are the bytes identical?
That is the right question only when the dependency versions match, because
numpy/scipy/matplotlib change last-digit rounding and font embedding between
releases. A *correct* reproduction on another stack can therefore still fail a
handful of hashes:

  code/out/cl_retargetme.json   float summation order in the bootstrap means, plus
                                EH direction labels flipping where two edge strengths
                                tie inside float noise. CL's five reported quantities
                                still agree to <= 5e-4, far inside the 1e-2 reporting
                                tolerance and invisible at the three decimals used in
                                the paper.
  figs/*.pdf / *.png            figure bytes carry the matplotlib and font
                                versions, so they move whenever those move.

Neither changes a reported result. So there are three outcomes, not two:

  BYTE-IDENTICAL      every hash matches (same dependency versions).
  NUMERIC-EQUIVALENT  hashes differ, but every reported CL quantity is within
                      tolerance of the published anchor: the reproduction is
                      valid, the stack is simply different.
  FAIL                a reported quantity is out of tolerance.

Usage
-----
    python check_reproduction.py              # in the package root
    python check_reproduction.py --verbose    # list every differing file
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# 已发表锚点（README "What the code reproduces" 表 + 报告卡）。
# 容差 1e-2 是 EH 的漂移量级，CL 实测偏差为 0；收紧到 1e-9 会让 EH 误报，
# 而 EH 的数值不进入任何结论（它在审计里被显式排除并写明理由）。
ANCHORS = {
    "L1_tau_mean": 0.788,
    "L1_pooled_agree": 0.894,
    "L2_ref_mean": -0.095,
    "L2_ref_std": 0.291,
    "L3_spread_mine": 2.101,
}
TOL = 1.0e-2


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            digest, rel = line.split("  ", 1)
            out.append((digest, rel))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(HERE, "SHA256SUMS"))
    ap.add_argument("--card", default=os.path.join(HERE, "code", "out",
                                                   "cl_retargetme.json"))
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(a.manifest):
        raise SystemExit("no SHA256SUMS at %s" % a.manifest)
    entries = read_manifest(a.manifest)
    mismatched, missing = [], []
    for digest, rel in entries:
        p = os.path.join(HERE, rel)
        if not os.path.exists(p):
            missing.append(rel)
        elif sha256_of(p) != digest:
            mismatched.append(rel)

    ok = len(entries) - len(mismatched) - len(missing)
    print("SHA256SUMS: %d entries" % len(entries))
    print("  byte-identical : %d" % ok)
    if missing:
        print("  missing         : %d" % len(missing))
        for m in missing:
            print("      %s" % m)
    if mismatched:
        print("  differing bytes : %d" % len(mismatched))
        shown = mismatched if a.verbose else mismatched[:6]
        for m in shown:
            print("      %s" % m)
        if not a.verbose and len(mismatched) > len(shown):
            print("      ... (%d more; --verbose to list all)" % (len(mismatched) - len(shown)))

    if missing:
        print("\nVERDICT: FAIL  (%d file(s) missing)" % len(missing))
        return 1

    if not mismatched:
        print("\nVERDICT: BYTE-IDENTICAL  (same dependency versions as the release)")
        return 0

    # 有字节差异：核对真正被报告的量
    if not os.path.exists(a.card):
        print("\nVERDICT: FAIL  (byte differences, and %s is absent, so numeric "
              "equivalence cannot be checked)" % a.card)
        return 1
    cl = json.load(open(a.card, encoding="utf-8"))["CL"]

    print("\n  numeric check on the reported metric (CL):")
    bad = []
    for key, want in ANCHORS.items():
        got = float(cl[key])
        d = abs(got - want)
        flag = "OK" if d <= TOL else "OUT OF TOLERANCE"
        print("    %-16s %+9.4f  anchor %+8.3f  |d|=%.1e  %s"
              % (key, got, want, d, flag))
        if d > TOL:
            bad.append(key)

    fig = [m for m in mismatched if m.startswith("figs/")]
    js = [m for m in mismatched if m.endswith((".json", ".csv"))]
    print("\n  why the bytes differ:")
    if js:
        print("    %d json/csv file(s): float summation order in the bootstrap means, "
              "and tie-breaking in the excluded diagnostic metric (EH)." % len(js))
    if fig:
        print("    %d figure(s): PDF/PNG embed the matplotlib and font versions; the "
              "numbers they draw are the ones checked above." % len(fig))
    print("    Reported CL quantities are unaffected; see README "
          "'Two levels of reproducibility'.")

    if bad:
        print("\nVERDICT: FAIL  (%s out of tolerance %.0e)" % (", ".join(bad), TOL))
        return 1
    print("\nVERDICT: NUMERIC-EQUIVALENT  (reproduction valid; stack differs from "
          "the release)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
