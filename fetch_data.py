#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载/校验两库原始文件。

本仓库不重新分发任何图像或第三方 .mat 文件：RetargetMe 与 NRID 均未给出明示
许可（见 NOTICE.md），因此改为「按官方地址下载 + SHA-256 校验」。校验通过
才允许跑后续脚本，这样复现是可验证的，而不是「请相信我下到的是同一份」。

用法：
  python fetch_data.py --check        # 只校验本地是否已存在且哈希一致
  python fetch_data.py --download     # 缺失项从官方地址下载后再校验
  python fetch_data.py --list         # 打印清单与官方地址
"""
import argparse
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(HERE, "data")

R = "http://people.csail.mit.edu/mrub/retargetme/download"
N = "https://www.ee.nthu.edu.tw/cwlin/Retargeting_Quality"

# 本地路径 -> (官方地址, sha256, 字节数)
MANIFEST = {
    "retargetme/dataset-20110512.zip":
        (R + "/dataset-20110512.zip",
         "31bf097a2c06d4946e800fc3672e9a74b0bb4ca9228eee7a9b69b3452513e478", 594806165),
    "retargetme/objData_37.mat":
        (R + "/objData_37.mat",
         "7ce6e9359d09617e792e4e0453911c17592016821e5a2c9a98a7fad1f4c8f715", 23311),
    "retargetme/subjData-ref_37.mat":
        (R + "/subjData-ref_37.mat",
         "d4b842ff7780d15e67a440aa116e8e7f1ebbe00d6302fcb6a44b7813825e0d85", 987),
    "retargetme/subjData-blind_37.mat":
        (R + "/subjData-blind_37.mat",
         "beb7bff740430195c13461119a4e31392622d6b905f11299cfc31a1a9cfab8b5", 982),
    # 上游文件名为 survey-20100824.sql，本地存为 survey.sql
    "retargetme/survey.sql":
        (R + "/survey-20100824.sql",
         "cf2fdec1ff91b1598ee1f99168fe5d24e3d17721d7ef6327acc3bf28f0175af7", 1233110),
    "nrid/NRID20130902.zip":
        (N + "/NRID20130902.zip",
         "2f37708b11c430fbc046229057f8b46da0c33d34de1df809fbda00f889487fea", 19309326),
    "nrid/user_study.html":
        (N + "/user_study.html",
         "52463003012f10f28d48b6a77b5538ec45b65a1dce4f069b99ff29bdcfd6ef10", 21233),
}


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify(root, verbose=True):
    """返回 (ok_cnt, miss_cnt, bad_cnt)。"""
    ok = miss = bad = 0
    for rel, (url, want, size) in sorted(MANIFEST.items()):
        p = os.path.join(root, rel)
        if not os.path.exists(p):
            miss += 1
            if verbose:
                print("  missing    %-34s  %s" % (rel, url))
            continue
        got = sha256_of(p)
        if got != want:
            bad += 1
            if verbose:
                print("  mismatch   %-33s  expected %s...  got %s..."
                      % (rel, want[:12], got[:12]))
        else:
            ok += 1
            if verbose:
                print("  OK    %-34s  %10.1f MB" % (rel, size / 1048576.0))
    return ok, miss, bad


def download(root, insecure=False):
    import ssl
    import urllib.error
    import urllib.request

    ctx = ssl._create_unverified_context() if insecure else None
    for rel, (url, want, size) in sorted(MANIFEST.items()):
        p = os.path.join(root, rel)
        if os.path.exists(p) and sha256_of(p) == want:
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        print("  downloading  %s" % url)
        tmp = p + ".part"
        try:
            with urllib.request.urlopen(url, timeout=120, context=ctx) as r, \
                    open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except urllib.error.URLError as e:
            # NRID 所在服务器（www.ee.nthu.edu.tw）用的是旧证书，缺 Subject Key
            # Identifier，OpenSSL 3.2+ 默认拒绝。这不是数据问题，也不是我们可以
            # 修的证书问题。完整性由下面 verify() 的 SHA-256 强制兜底，所以跳过
            # TLS 校验仍能得到「可验证是同一份」的数据——传输层不是信任锚，哈希是。
            if "CERTIFICATE_VERIFY_FAILED" in str(e) and not insecure:
                raise SystemExit(
                    "  TLS verification failed for %s\n"
                    "  Reason: that server's certificate predates RFC 5280's Subject Key\n"
                    "  Identifier requirement, which OpenSSL 3.2+ enforces.\n"
                    "  Integrity is still enforced by the pinned SHA-256 (%s...),\n"
                    "  so you can fetch it without TLS verification:\n"
                    "      python fetch_data.py --download --insecure\n"
                    "  The hash check below still runs and still fails on any mismatch."
                    % (url, want[:16]))
            raise
        os.replace(tmp, p)
    return verify(root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--insecure", action="store_true",
                    help="skip TLS verification when downloading; the pinned SHA-256 "
                         "is still enforced, so the data is still identified exactly")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for rel, (url, want, size) in sorted(MANIFEST.items()):
            print("%-34s %12d  %s\n  sha256=%s" % (rel, size, url, want))
        return 0

    ok, miss, bad = (download(a.root, a.insecure) if a.download else verify(a.root))
    print("\nTotal: %d OK, %d missing, %d hash mismatch (of %d)"
          % (ok, miss, bad, len(MANIFEST)))
    if miss or bad:
        print("Data not ready. Run: python fetch_data.py --download")
        if not a.insecure:
            print("If a server rejects TLS (old certificate), add --insecure: the "
                  "SHA-256 check still applies.")
        return 1
    print("Data check passed: this is the version used for the reported results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
