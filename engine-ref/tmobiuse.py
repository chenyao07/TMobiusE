# -*- coding: utf-8 -*-
#
# TMöbiusE distance on the twisted torus TM_alpha (alpha = 2^-k) with generic PyTorch tensor
# operations, in the two representations compared by E01:
#
#   FP32  : every coordinate x in [0, 1).
#   UINT8 : every coordinate stored as the byte X = 256 x (mod 256), held in int16 tensors
#           while computing.
#
# Layout matches v2 SoA: last axis is [data1 | data2] (pairs then pairs). Ring c pairs
# data1[c] with data2[c] (same as train_bin pair_dist4), not interleaved even/odd.

import torch as th


def _pairs(values):
    half = values.shape[-1] // 2
    return values[..., :half] + values[..., half:]


def _expand_pairs(pair_values):
    return th.cat([pair_values, pair_values], dim=-1)


def fp32_dist(x, y, k=1, need_sign=False):
    """dist(x, y) over the last axis (float32), and optionally the int8 sign d dist / d x."""
    diff = x - y
    if k == 1:
        m = th.remainder(diff, 1.0)
        s0 = 1.0 - _pairs(th.abs(m - 0.5))
        dist = (0.5 - th.abs(s0 - 0.5)).sum(-1)
        if not need_sign:
            return dist, None
        sign = 1 - 2 * (m >= 0.5).to(th.int8)
        flip = 1 - 2 * (s0 > 0.5).to(th.int8)
        return dist, sign * _expand_pairs(flip)
    q = 1 << k
    best = None
    jstar = None
    for j in range(q):
        mj = th.remainder(diff + j / q, 1.0)
        sj = _pairs(0.5 - th.abs(mj - 0.5))
        if best is None:
            best = sj
            jstar = th.zeros_like(sj, dtype=th.int16)
        else:
            less = sj < best
            best = th.where(less, sj, best)
            jstar = th.where(less, th.full_like(jstar, j), jstar)
    dist = best.sum(-1)
    if not need_sign:
        return dist, None
    mstar = th.remainder(diff + _expand_pairs(jstar).to(diff.dtype) / q, 1.0)
    return dist, 1 - 2 * (mstar >= 0.5).to(th.int8)


def u8_dist(x, y, k=1, need_sign=False):
    """dist(X, Y) over the last axis for byte values in int16 tensors: int32 distances in units of
    1/256, and optionally the int8 sign d dist / d X. No floating point is involved."""
    diff = (x - y) & 255
    if k == 1:
        s0 = _pairs(th.min(diff, 256 - diff))
        dist = th.min(s0, 256 - s0).sum(-1, dtype=th.int32)
        if not need_sign:
            return dist, None
        sign = 1 - 2 * (diff >= 128).to(th.int8)
        flip = 1 - 2 * (s0 > 128).to(th.int8)
        return dist, sign * _expand_pairs(flip)
    q = 1 << k
    shift = 1 << (8 - k)
    best = None
    jstar = None
    for j in range(q):
        uj = (diff + j * shift) & 255
        sj = _pairs(th.min(uj, 256 - uj))
        if best is None:
            best = sj
            jstar = th.zeros_like(sj)
        else:
            less = sj < best
            best = th.where(less, sj, best)
            jstar = th.where(less, th.full_like(jstar, j), jstar)
    dist = best.sum(-1, dtype=th.int32)
    if not need_sign:
        return dist, None
    ustar = (diff + _expand_pairs(jstar) * shift) & 255
    return dist, 1 - 2 * (ustar >= 128).to(th.int8)


class TMobiusDistFP32(th.autograd.Function):
    """dist(x, y) for same-shape float32 x, y (expand broadcast operands before the call), with the
    production subgradient and tie rule instead of autograd's choice inside remainder/min/abs."""

    @staticmethod
    def forward(ctx, x, y, k):
        dist, sign = fp32_dist(x, y, k, need_sign=True)
        ctx.save_for_backward(sign)
        return dist

    @staticmethod
    def backward(ctx, grad):
        sign, = ctx.saved_tensors
        grad_x = grad.unsqueeze(-1) * sign.to(grad.dtype)
        return grad_x, -grad_x, None
