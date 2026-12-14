# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DFLASH_PF_SPLIT: run a fresh prompt whose padded bucket wastes rows as two prefills: a fresh prefill of the
largest warmed fresh bucket B that the prompt fills exactly (no padding), then a resumed prefill (the prefix-cache
path, DFLASH_APC) of the rest from S0 = B - back, padded to the fine resumed buckets. Pure Python (no ttnn): plan()
picks B with a cost model fitted to served prefill times (runs st2/st67 c256, 3877 calls, fit R^2 1.00 fresh /
0.95 resumed):

  fresh   t = 49 ms + 6.06 GFLOP x padded rows / 351 TFLOP/s + 12 x 16384 x rows^2/2 / 554 TFLOP/s
  resumed t = 65 ms + 6.06 GFLOP x padded rows / 461 TFLOP/s + 12 x 16384 x rows x (S0 + rows/2) / 406 TFLOP/s

The resume point must satisfy what vllm_batched.prefill_forward's APC branch checks, else it backs off further:
  - the drafter window: S0 <= L - DRAFT_WINDOW - 2 x block
  - suffix pow2 bucket <= DFLASH_APC_MAX_SUFFIX (32768) and S0 + pow2 <= DFLASH_APC_TOP (131072)
  - S0 a multiple of the suffix SDPA chunk (256 / 512 / 1024 for pow2 < 4096 / < 16384 / else)
  - DFLASH_SWR: a sliding-window snapshot at S0. A fresh prompt of B tokens snapshots every DFLASH_SWR_SNAP
    positions in its last DFLASH_SWR_TAIL tokens except its last ring (SWR_R x 64 = 512 positions): so S0 = B - 512
    when 512 is aligned, else B - 1024."""
import os

COST_DEFAULT = "0.049,351,554,0.065,461,406"


def _cost():
    v = [float(x) for x in os.environ.get("DFLASH_PF_SPLIT_COST", COST_DEFAULT).split(",")]
    return (v[0], v[1] * 1e12, v[2] * 1e12), (v[3], v[4] * 1e12, v[5] * 1e12)


LIN = 2 * 3.03e9  # FLOP per token outside attention (24 layers: q/k/v/o + 4 of 32 experts)
ATT = 12 * 16384  # FLOP per (query, key) pair summed over the 12 full-attention layers (64 heads x 64 x 2 x 2)


def t_fresh(rows):
    (fx, lt, at), _ = _cost()
    return fx + LIN * rows / lt + ATT * rows * rows / 2 / at


def t_resumed(S0, rows):
    _, (fx, lt, at) = _cost()
    return fx + LIN * rows / lt + ATT * rows * (S0 + rows / 2) / at


def _need(p2):
    need = 256 if p2 < 4096 else 512 if p2 < 16384 else 1024
    if os.environ.get("DFLASH_RESUME_SDPA"):
        need = max([need] + [int(x) for x in os.environ["DFLASH_RESUME_SDPA"].split(",")])
    return need


def plan(L, pad_fresh, pad_resumed, draft_window, block, swr, ring_rows=512, snap=256):
    """(B, S0, est_unsplit_s, est_split_s) for a fresh prompt of L tokens, or None (no split).
    pad_fresh(n) / pad_resumed(n): the model's buckets (model_config.get_padded_prefill_len)."""
    if os.environ.get("DFLASH_PF_SPLIT", "0") != "1" or L < int(os.environ.get("DFLASH_PF_SPLIT_MIN", "32768")):
        return None
    max_suffix = int(os.environ.get("DFLASH_APC_MAX_SUFFIX", "32768"))
    top = int(os.environ.get("DFLASH_APC_TOP", "131072"))
    al = int(os.environ.get("DFLASH_APC_ALIGN", "1024"))
    gain = float(os.environ.get("DFLASH_PF_SPLIT_GAIN", "0.05"))
    base = t_fresh(pad_fresh(L))
    best = None
    seen = set()
    for x in range(4096, L, 2048):
        B = pad_fresh(x)
        if B in seen or B != x or B >= L:
            continue
        seen.add(B)
        S0 = None
        for back in (ring_rows, 2 * ring_rows) if swr else (0,):
            s0 = B - back
            p2 = 1 << max(7, (L - s0 - 1).bit_length())
            if s0 > 0 and s0 % snap == 0 and s0 % al == 0 and s0 % _need(p2) == 0:
                S0 = s0
                break
        if S0 is None or S0 > L - draft_window - 2 * block:
            continue
        p2 = 1 << max(7, (L - S0 - 1).bit_length())
        if p2 > max_suffix or S0 + p2 > top:
            continue
        t = t_fresh(B) + t_resumed(S0, pad_resumed(L - S0))
        if best is None or t < best[3]:
            best = (B, S0, base, t)
    if best is None or best[3] > base * (1 - gain):
        return None
    return best
