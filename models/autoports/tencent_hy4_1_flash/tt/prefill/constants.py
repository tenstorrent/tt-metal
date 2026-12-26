"""Weights of the layer boundaries as prefill's boundary program reads them: 97 pages of 16 KB per boundary."""
import numpy as np

from ..decode.program import bf16


def tiles(x):
    """[32, 32 n] -> [n, 1024] in face order"""
    n = x.shape[1] // 32
    return x.reshape(2, 16, n, 2, 16).transpose(2, 0, 3, 1, 4).reshape(n, 1024)


def planes(v):
    """[4, 32 tokens] -> tile: value i of token t in all columns of plane 8 i + t / 4 (p_b.hpp)"""
    t = np.zeros((4, 16, 16), np.float32)
    for r in range(8):
        t[:, r // 2 * 4 : r // 2 * 4 + 4, r % 2 :: 2] = v[:, 4 * r : 4 * r + 4, None]
    return t.reshape(-1)


def boundary_constants(out_norm, fn, base, scale, in_norm):
    """as decode's Hc.boundary gives them -> uint8 [97, 16384]"""
    a = np.zeros((97, 16384), np.uint8)
    rows = lambda w: tiles(np.repeat(w[None], 32, 0)).view(np.uint8)
    a[:96, :4096], a[:96, 4096:8192] = rows(out_norm), rows(in_norm)
    for i in range(4):  # [32 hidden, 8 weights] per hidden tile, stream i
        f = np.zeros((96, 32, 32), np.float32)
        f[:, :, :8] = fn[i::4].reshape(8, 96, 32).transpose(1, 2, 0)
        a[:96, 8192 + 2048 * i :][:, :2048] = bf16(tiles(f.transpose(1, 0, 2).reshape(32, -1))).view(np.uint8)
    k = np.zeros((4, 16, 16), np.float32)
    k[0, :4, :8] = np.repeat(scale, 4)
    k[0, 4:8, :8] = base
    a[96, :4096] = k.reshape(-1).view(np.uint8)
    return a
