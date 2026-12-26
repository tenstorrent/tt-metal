"""Weights of the layer boundaries as prefill's boundary program reads them: 32 pages of 16 KB per boundary."""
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


PAGES, PER, SIZE = 32, 3, 5120  # per boundary; hidden tiles per page; bytes of one


def boundary_constants(out_norm, fn, base, scale, in_norm):
    """as decode's Hc.boundary gives them -> uint8 [PAGES, 16384]. Per hidden tile only what is looked at of five tiles: of an fp32 tile
    the first 8 rows of faces 0 and 1 (four rows output norm, four rows next input norm), of the four streams' F (bf16, [32 hidden, 8
    weights]) faces 0 and 2. The root's constants: 8 rows of a face, behind the first page's hidden tiles"""
    a = np.zeros((PAGES, 16384), np.uint8)
    f = fn.reshape(8, 4, 96, 32).transpose(2, 1, 3, 0)  # [hidden tile, stream, 32, 8]
    for h in range(96):
        at = a[h // PER, h % PER * SIZE :]
        n = np.stack([v[32 * h : 32 * h + 32] for v in (out_norm, in_norm)]).reshape(2, 1, 2, 16).repeat(4, 1).transpose(2, 0, 1, 3)  # [half, norm, 4 rows, 16]
        at[:1024] = np.ascontiguousarray(n, np.float32).reshape(-1).view(np.uint8)
        x = np.zeros((4, 2, 16, 16), np.float32)
        x[..., :8] = f[h].reshape(4, 2, 16, 8)
        at[1024:SIZE] = bf16(x).reshape(-1).view(np.uint8)
    k = np.zeros((8, 16), np.float32)
    k[:4, :8] = np.repeat(scale, 4)
    k[4:, :8] = base
    a[0, PER * SIZE : PER * SIZE + 512] = k.reshape(-1).view(np.uint8)
    return a
