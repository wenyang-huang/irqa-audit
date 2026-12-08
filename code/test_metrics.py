#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
指标实现单元测试（先验后算）
============================
全部断言必须通过，否则任何下游数字都不可信。
运行：python test_metrics.py
"""

from __future__ import annotations

import numpy as np

import irqa_metrics as M

fail = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        fail.append(name)


def main():
    rng = np.random.default_rng(0)

    # ---- T1 box_resize：形状 / 无 NaN / 均值保持
    for (H, W, oh, ow) in [(768, 1024, 8, 8), (480, 640, 256, 256),
                           (37, 53, 512, 512), (5, 5, 64, 64), (300, 200, 8, 8)]:
        a = rng.integers(0, 256, (H, W)).astype(np.float64)
        b = M.box_resize(a, oh, ow)
        ok = (b.shape == (oh, ow) and np.isfinite(b).all()
              and abs(b.mean() - a.mean()) < 1e-6)
        check(f"box_resize {H}x{W}->{oh}x{ow}", ok,
              f"shape={b.shape} finite={np.isfinite(b).all()} dmean={abs(b.mean()-a.mean()):.2e}")

    # ---- T2 三通道形状保持
    c = rng.integers(0, 256, (300, 400, 3)).astype(np.float64)
    b = M.box_resize(c, 8, 8)
    check("box_resize 3ch", b.shape == (8, 8, 3) and np.isfinite(b).all(), str(b.shape))

    # ---- T3 同图距离为 0
    img = rng.integers(0, 256, (240, 320, 3)).astype(np.uint8)
    h = M.eh_descriptor(img)
    v = M.cl_descriptor(img)
    check("EH self-distance == 0", abs(M.eh_distance(h, h)) < 1e-12)
    check("CL self-distance == 0", abs(M.cl_distance(v, v)) < 1e-12)
    check("EH normalised histogram sums to 1", abs(h.sum() - 1) < 1e-9, f"sum={h.sum():.6f}")
    check("descriptor length", h.size == 80 and v.size == 12, f"{h.size},{v.size}")

    # ---- T4 确定性
    check("EH determinism", np.array_equal(h, M.eh_descriptor(img)))
    check("CL determinism", np.array_equal(v, M.cl_descriptor(img)))

    # ---- T5 单调性：模糊越强，EH 距离越大
    try:
        from PIL import Image, ImageFilter
        big = Image.fromarray(img).resize((640, 480), Image.BICUBIC)
        ds = []
        for r in (0.5, 1.5, 4.0):
            bl = big.filter(ImageFilter.GaussianBlur(r))
            ds.append(M.eh_distance(M.eh_descriptor(np.asarray(big)),
                                    M.eh_descriptor(np.asarray(bl))))
        check("EH increases monotonically under blur", ds[0] < ds[1] < ds[2], str(np.round(ds, 4)))
    except ImportError:
        print("SKIP  EH monotonicity (no PIL)")

    # ---- T6 CL 对纯缩放近似不变（这是 CL 作为重定向指标的前提性质）
    try:
        from PIL import Image
        base = Image.fromarray(img)
        r1 = np.asarray(base.resize((256, 192), Image.BICUBIC))
        d_scale = M.cl_distance(M.cl_descriptor(img), M.cl_descriptor(r1))
        # 对照：把右半边替换为常数（内容改变）
        alt = img.copy(); alt[:, 160:] = 128
        d_content = M.cl_distance(M.cl_descriptor(img), M.cl_descriptor(alt))
        check("CL invariant to rescaling, sensitive to content change", d_scale < 0.5 * d_content,
              f"scale={d_scale:.3f} content={d_content:.3f}")
    except ImportError:
        print("SKIP  CL scale invariance")

    print("\n" + ("all tests passed" if not fail else f"failed {len(fail)} item(s): {fail}"))
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
