#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
IRQA 指标实现库（阶段 1：仅 MPEG-7 描述子）
============================================
只实现两个定义最明确、无训练、可逐图对照的指标：

  EH  = MPEG-7 Edge Histogram（4x4 子图 x 5 类边缘 = 80 bin），距离 = L1
  CL  = MPEG-7 Color Layout（8x8 DCT -> 6Y + 3Cb + 3Cr），距离 = 加权欧氏

设计约束（对齐项目纪律）：
  1. 纯 numpy，CPU，无训练，无随机性；
  2. 描述子对尺寸不敏感（重定向后尺寸变了，必须先在固定网格上重采样）；
  3. 每个口径开关都显式暴露为参数，便于做「口径敏感性」而不是偷偷调参。

注意：本文件不做任何针对 objData 的拟合。所有参数取值来自 MPEG-7 标准
（ISO/IEC 15938-3），不是从 37 张图上搜出来的。
"""

from __future__ import annotations

import numpy as np

SQRT2 = np.sqrt(2.0)

# MPEG-7 EH：4x4 子图、5 类边缘（vertical / horizontal / 45 / 135 / non-directional）
EH_GRID = 4
EH_NTYPES = 5
# 边缘判定阈值。MPEG-7 参考实现用 11（8bit 灰度、2x2 块均值差之和的量级）
EH_THRESH = 11.0

# MPEG-7 CL：zigzag 取前 6 个（Y）、前 3 个（Cb/Cr）
CL_ZIGZAG = [
    (0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2),
    (0, 3), (1, 2), (2, 1), (3, 0), (4, 0), (3, 1),
    (2, 2), (1, 3), (0, 4), (0, 5), (1, 4), (2, 3),
    (3, 2), (4, 1), (5, 0), (6, 0), (5, 1), (4, 2),
    (3, 3), (2, 4), (1, 5), (0, 6), (0, 7), (1, 6),
    (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), (7, 0),
]
CL_N_Y = 6
CL_N_C = 3
# 低频系数权重（MPEG-7 推荐：Y 前 3 个权重 2，其余 1；色度一律 1）
CL_W_Y = np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
CL_W_C = np.array([1.0, 1.0, 1.0])


# ---------------------------------------------------------------- 基础工具

def to_gray(rgb: np.ndarray, coeff: str = "bt601") -> np.ndarray:
    """RGB(float or uint8) -> 灰度 float64。"""
    x = rgb.astype(np.float64)
    if coeff == "bt601":
        return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    if coeff == "bt709":
        return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    if coeff == "mean":
        return x.mean(axis=2)
    raise ValueError(coeff)


def to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """RGB -> YCbCr (BT.601)，Cb/Cr 以 128 为中心。"""
    x = rgb.astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1)


def _area_weights(n_out: int, n_in: int) -> np.ndarray:
    """面积重采样的权重矩阵 (n_out, n_in)，每行和为 1，精确覆盖。"""
    e = np.linspace(0.0, n_in, n_out + 1)
    lo, hi = e[:-1][:, None], e[1:][:, None]
    j = np.arange(n_in)[None, :]
    ov = np.clip(np.minimum(hi, j + 1) - np.maximum(lo, j), 0.0, None)
    s = ov.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return ov / s


def box_resize(a: np.ndarray, oh: int, ow: int) -> np.ndarray:
    """面积平均重采样（任意通道数）。纯 numpy，无插值振铃，精确保持均值。"""
    a = a.astype(np.float64)
    H, W = a.shape[:2]
    if (H, W) == (oh, ow):
        return a.copy()
    Wy = _area_weights(oh, H)
    Wx = _area_weights(ow, W)
    if a.ndim == 2:
        return Wy @ a @ Wx.T
    return np.einsum("ij,jkc,lk->ilc", Wy, a, Wx, optimize=True)


# ---------------------------------------------------------------- EH

def eh_descriptor(rgb: np.ndarray, thresh: float = EH_THRESH,
                  normalize: bool = True, gray_coeff: str = "bt601") -> np.ndarray:
    """MPEG-7 Edge Histogram，返回长度 80 的向量。

    步骤：
      1. 转灰度；
      2. 切成 4x4 子图（重采样到 4*K x 4*K 的整数网格，K=每子图块数）；
      3. 每个子图内按 2x2 像素块算 4 个方向强度，取最大者归类，否则计入
         non-directional；
      4. 16 x 5 = 80 bin，可按子图归一或全局归一。
    """
    g = to_gray(rgb, gray_coeff)
    H, W = g.shape
    # 目标网格：每子图取 BS x BS 个块，BS 自适应但封顶，保证大图不爆内存
    bs = int(np.clip(round(min(H, W) / EH_GRID / 8.0), 8, 64))
    side = EH_GRID * bs * 2  # 2x2 像素块 -> 边长翻倍
    g = box_resize(g, side, side)

    # 2x2 非重叠块：a b / c d
    b = g.reshape(EH_GRID * bs, 2, EH_GRID * bs, 2)
    a = b[:, 0, :, 0]
    bb = b[:, 0, :, 1]
    c = b[:, 1, :, 0]
    d = b[:, 1, :, 1]

    e_v = np.abs(a - bb) + np.abs(c - d)                 # 垂直边缘
    e_h = np.abs(a - c) + np.abs(bb - d)                 # 水平边缘
    e_45 = (np.abs(a - d) + np.abs(bb - c)) / SQRT2      # 45 度
    e_135 = (np.abs(a - bb - c + d)) / SQRT2             # 135 度（对角差分）
    E = np.stack([e_v, e_h, e_45, e_135], axis=0)        # 4 x (4bs) x (4bs)

    emax = E.max(axis=0)
    lab = E.argmax(axis=0)
    lab = np.where(emax >= thresh, lab, 4)               # 4 = non-directional

    hist = np.zeros((EH_GRID * EH_GRID, EH_NTYPES), dtype=np.float64)
    for r in range(EH_GRID):
        for cc in range(EH_GRID):
            sub = lab[r * bs:(r + 1) * bs, cc * bs:(cc + 1) * bs].ravel()
            cnt = np.bincount(sub, minlength=EH_NTYPES).astype(np.float64)
            hist[r * EH_GRID + cc] += cnt
    h = hist.ravel()
    if normalize:
        s = h.sum()
        if s > 0:
            h = h / s
    return h


def eh_distance(h1: np.ndarray, h2: np.ndarray) -> float:
    """L1 距离。归一化后取值 [0,2]。"""
    return float(np.abs(h1 - h2).sum())


# ---------------------------------------------------------------- CL

def _dct8(x: np.ndarray) -> np.ndarray:
    """8x8 二维 DCT-II（正交归一化），可广播到 (..., 8, 8)。"""
    n = 8
    k = np.arange(n)
    # DCT-II 矩阵
    C = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    C[0, :] *= 1.0 / np.sqrt(2.0)
    C *= np.sqrt(2.0 / n)
    return C @ x @ C.T


def cl_descriptor(rgb: np.ndarray, grid: int = 8,
                  use_dc: bool = True) -> np.ndarray:
    """MPEG-7 Color Layout，返回长度 12（6Y + 3Cb + 3Cr）的向量。

    步骤：YCbCr -> 按 grid x grid 做块均值（等价于 8x8 块平均后 DCT 的
    DC 抽样近似，块均值即 DC；交流项用 grid 点 DCT 得到）-> zigzag 取系数。
    use_dc=False 时去掉直流项（只比频率结构，不比整体亮度）。
    """
    ycc = to_ycbcr(rgb)
    # MPEG-7 规定先划分 8x8 块求均值，得 8x8 图，再做 8x8 DCT。
    # 这里等价实现：直接重采样到 8x8（面积平均 = 块均值），再做 DCT。
    small = box_resize(ycc, grid, grid)          # (8,8,3)
    feats = []
    for ci, (nkeep, w) in enumerate([(CL_N_Y, CL_W_Y),
                                     (CL_N_C, CL_W_C),
                                     (CL_N_C, CL_W_C)]):
        ch = small[..., ci]
        if not use_dc:
            ch = ch - ch.mean()
        coef = _dct8(ch).ravel()
        zig = np.array([coef[r * grid + c] for r, c in CL_ZIGZAG[:nkeep]])
        feats.append(zig)
    return np.concatenate(feats)


def cl_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """加权欧氏距离。"""
    w = np.concatenate([CL_W_Y, CL_W_C, CL_W_C])
    dv = v1 - v2
    return float(np.sqrt((w * dv * dv).sum()))
