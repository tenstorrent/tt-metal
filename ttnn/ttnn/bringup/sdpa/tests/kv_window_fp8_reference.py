# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Torch-only reference for ttnn.bringup.sparse_sdpa(kv_format=FP8_E4M3, kv_window=...) (fork option KV_WINDOW_FP8,
pone kern D2: P's history read as raw fp8 rows, rel7's pool format, plus P's bf16 window). No ttnn import: the G0 CPU
test (tests/unit/test_sparse_sdpa_kv_window_fp8_cpu.py) and the device tests share it.

- ``fp8_exact``: values the device holds for an FP8_E4M3 row: E4M3FN (bias 7, max 448, no inf), round to nearest even,
  subnormals flushed to zero (the HW has none; tt_metal/impl/data_format/float8.cpp). Generators return exact values,
  so ttnn's host conversion (``host_fp8_bits``, a port of that file's fp32_to_fp8_e4m3_bits) is exact on them.
- ``index_rows``: the [window k_chunk | top-k] index list (sentinel -1, each part its own sentinel tail).
- ``golden``: float64 attention with an attention sink on the exact values (fp8 history decoded, bf16 window as is).
- ``cb_plan``: the per-core CB bytes of sparse_sdpa_program_factory.cpp for the modes P can use (a mirror, [C])."""

from __future__ import annotations

import math
import struct

import torch

MASKED = -1
FP8_MAX = 448.0
FP8_MIN_NORMAL = 2.0**-6


# ------------------------------------------------------------------------------------------------------- fp8 values
def fp8_exact(x: torch.Tensor) -> torch.Tensor:
    """x (any float) -> float32 values on the device's FP8_E4M3 grid (E4M3FN, RNE, saturating, subnormals -> 0)."""
    v = x.float().clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return torch.where(v.abs() < FP8_MIN_NORMAL, torch.zeros_like(v), v)


def fp8_rows(T: int, K: int, g: torch.Generator, spread: int = 3) -> torch.Tensor:
    """[T, K] float32 exact fp8 values: randn rows scaled by 2^[-spread, spread) per row (as the fork's tests do)."""
    x = torch.randn(T, K, generator=g) * torch.pow(2.0, torch.randint(-spread, spread, (T, 1), generator=g).float())
    return fp8_exact(x)


def host_fp8_bits(val: float) -> int:
    """Python port of tt_metal/impl/data_format/float8.cpp fp32_to_fp8_e4m3_bits (ttnn's host fp32 -> fp8)."""
    if val != val:
        return 0x7F
    u = struct.unpack("<I", struct.pack("<f", val))[0]
    sign = (u >> 31) & 1
    if val in (float("inf"), float("-inf")):
        return (sign << 7) | 0x7E
    e32, m32 = (u >> 23) & 0xFF, u & 0x7FFFFF
    if e32 == 0:
        return sign << 7  # zero or fp32 subnormal
    e8 = e32 - 127 + 7
    if e8 > 15:
        return (sign << 7) | 0x7E
    if e8 <= 0:
        return sign << 7  # fp8 subnormal range: flushed
    m8 = (m32 >> 20) & 0x7
    if ((m32 >> 19) & 1) and ((m32 & 0x7FFFF) or (m8 & 1)):
        m8 += 1
        if m8 >= 8:
            m8 = 0
            e8 += 1
            if e8 > 15:
                return (sign << 7) | 0x7E
    if e8 == 15 and m8 == 7:
        return (sign << 7) | 0x7E
    return (sign << 7) | (e8 << 3) | m8


def fp8_bits_value(b: int) -> float:
    """E4M3FN bits -> value, the device's reading (exponent 0 = zero: no subnormals)."""
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 0x7
    if e == 15 and m == 7:
        return float("nan")
    if e == 0:
        return 0.0 * s
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)


# ------------------------------------------------------------------------------------------------------ index lists
def index_rows(S, win_chunk, topk, Tw, T, n_win, n_top, g, consecutive=False):
    """[1, 1, S, win_chunk + topk] int64 lists [window part | top-k part], each with its own -1 tail.

    n_win(s) / n_top(s): valid counts. consecutive: window ids s+1 .. s+n (P's window table [carry 128 | own rows],
    row s's window = the 128 positions up to and including it), else a random choice in [0, Tw)."""
    idx = torch.full((1, 1, S, win_chunk + topk), MASKED, dtype=torch.int64)
    for s in range(S):
        w, k = n_win(s), n_top(s)
        assert 1 <= w <= win_chunk and 0 <= k <= topk
        if consecutive:
            assert s + win_chunk < Tw, f"window table of {Tw} rows too short for row {s}"
            idx[0, 0, s, :w] = torch.arange(s + 1 + (win_chunk - w), s + 1 + win_chunk)
        else:
            idx[0, 0, s, :w] = torch.randperm(Tw, generator=g)[:w]
        if k:
            idx[0, 0, s, win_chunk : win_chunk + k] = (
                torch.randperm(T, generator=g)[:k] if T <= 1 << 22 else torch.randint(0, T, (k,), generator=g)
            )
    return idx


def check_index_rows(idx, win_chunk, Tw, T):
    """The producer contract: per part a valid prefix then sentinels only; ids in range; the window part non-empty."""
    i = idx[0, 0]
    for part, lo, hi, n in ((i[:, :win_chunk], 0, Tw, "window"), (i[:, win_chunk:], 0, T, "top-k")):
        valid = part >= 0
        nv = valid.sum(-1)
        prefix = torch.arange(part.shape[-1])[None] < nv[:, None]
        assert torch.equal(valid, prefix), f"{n} part: sentinels are not a contiguous tail"
        assert bool(((part[valid] >= lo) & (part[valid] < hi)).all()), f"{n} ids out of range"
    assert bool((i[:, 0] >= 0).all()), "every row needs >= 1 valid window key"


# ----------------------------------------------------------------------------------------------------------- golden
def golden(q, win, hist, idx, sink, win_chunk, v_dim=None):
    """float64 [1, H, S, v_dim]: softmax over the selected keys (window rows for the first win_chunk ids, history rows
    for the rest) with the sink in the denominator; q / win / hist as given (exact values), scale 1."""
    qd, wd, hd = q.double()[0], win.double(), hist.double()
    v_dim = v_dim or qd.shape[-1]
    i = idx[0, 0]
    iw, ih = i[:, :win_chunk], i[:, win_chunk:]
    sel = torch.cat([wd[iw.clamp(min=0)], hd[ih.clamp(min=0)]], dim=1)  # [S, W, K]
    valid = torch.cat([iw >= 0, ih >= 0], dim=1)
    sc = torch.einsum("hsk,swk->hsw", qd, sel).masked_fill(~valid[None], float("-inf"))
    sk = sink.double().view(-1, 1, 1)
    m = torch.maximum(sc.amax(-1, keepdim=True), sk)
    p = torch.exp(sc - m)
    den = p.sum(-1, keepdim=True) + torch.exp(sk - m)
    return (torch.einsum("hsw,swv->hsv", p, sel[..., :v_dim]) / den)[None]


def golden_loop(q, win, hist, idx, sink, win_chunk):
    """An independent per-(head, row) loop of ``golden`` (G0 cross-check only; small shapes)."""
    H, S = q.shape[1], q.shape[2]
    out = torch.zeros(1, H, S, q.shape[-1], dtype=torch.float64)
    for s in range(S):
        keys = []
        for j, t in enumerate(idx[0, 0, s].tolist()):
            if t >= 0:
                keys.append((win if j < win_chunk else hist)[t].double())
        K = torch.stack(keys)
        for h in range(H):
            sc = K @ q[0, h, s].double()
            m = max(sc.max().item(), float(sink[h]))
            e = torch.exp(sc - m)
            out[0, h, s] = (e[:, None] * K).sum(0) / (e.sum() + math.exp(float(sink[h]) - m))
    return out


def pcc(a, b) -> float:
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def rel(a, b) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


# --------------------------------------------------------------------------------------------------------- CB plan
def _align(n, a=64):  # CB bases: the DRAM alignment (program.cpp allocate_circular_buffers)
    return (n + a - 1) // a * a


def cb_plan(mode, H=64, K_DIM=512, v_dim=512, k_chunk=128, topk=640, sink=True):
    """Per-core CB bytes of sparse_sdpa_program_factory.cpp (bf16 q, no high_precision / fp32_* options), by mode:
    'bf16' (no window), 'fp8' (no window), 'kv_window' (BF16 + bf16 window), 'kv_window_fp8' (FP8_E4M3 + bf16 window),
    'row_bfp4' (ROW_BFP4 + bf16 window). A mirror of the factory: [C], checked against the code by review only."""
    TB, BFP8T, BFP4T = 2048, 1088, 576
    DHt, vDHt, Skt, Sqt = K_DIM // 32, v_dim // 32, k_chunk // 32, H // 32
    fp8_plain = mode == "fp8"
    k_row = K_DIM * (1 if fp8_plain else 2)  # cb_k_rm: the window's (or kv's) native rows
    cb = {
        "q_rm": K_DIM * 2 * H,
        "q_in": TB * Sqt * DHt,
        "k_rm": k_row * k_chunk,
        "k_in": (BFP8T if fp8_plain else TB) * Skt * DHt,
        "neginf": TB,
        "mask_part": TB,
        "scale": TB,
        "qk_im": TB * Sqt * Skt,
        "max_a": TB * Sqt,
        "max_b": TB * Sqt,
        "sum_a": TB * Sqt,
        "sum_b": TB * Sqt,
        "out_a": TB * Sqt * vDHt,
        "out_b": TB * Sqt * vDHt,
        "corr": TB * Sqt,
        "out_im": TB * Sqt * vDHt,
        "out_rm": TB * Sqt * vDHt,
        "idx": topk * 4,
        "ctrl": 16 * 2,
        "col_identity": TB,
        "recip_scratch": TB,
        "kreq": 32 * 2,
        "kack": 16 * 2,
    }
    if mode == "row_bfp4":
        cb["k4_rm"] = (k_chunk * (K_DIM // 16 + K_DIM // 2) + 64) * 2
        cb["k4"] = BFP4T * Skt * DHt
        cb["k4_rec"] = k_chunk * (2 * (K_DIM // 16) + K_DIM // 2) + 64
    if mode == "kv_window_fp8":
        cb["kf_rm"] = K_DIM * k_chunk
    if sink:
        cb["attention_sink"] = TB * Sqt
        cb["sink_scratch"] = H * 2
    return {k: _align(v) for k, v in cb.items()}
