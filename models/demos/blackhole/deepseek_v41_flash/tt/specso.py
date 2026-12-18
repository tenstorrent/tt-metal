# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_SPECSO=1 (default off): structured rows speculate on the masked verify round (pure torch, CPU-testable).

The plugin (mode ``m3``, ``vllm_tt_plugin/specso.py``) hands ``_spec_verify`` a mask provider instead of a packed block. The drafts a structured row really
verifies are known only here (``DSV41_LAZY_DRAFT`` writes them into the block at entry), so the per-position masks are built from them, and built while
trace A runs: the sampler (trace S) is the first reader of the mask buffer. ``tt/grammar_mask.permute_to_runner`` lays them out as in M2.

Why no draft is truncated before the verify: a draft the grammar rejects can never equal the masked sample of the column before it, so the exact-match accept
stops there by itself. The provider's caps cover the rows it serves without a usable mask (cap 0 = M1 for that round) and the unrestricted (reasoning) rows
(never accept a draft that ends the reasoning). A cap must hold on both sides: the device cap (``SpecDecoder.set_cap``) and the plugin's walk, which reads it
from the ``accept_caps`` attribute of the returned ids.
"""

import os

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import grammar_mask as GM

NO_CAP = 99.0


def specso_on():
    return os.environ.get("DSV41_SPECSO", "0") == "1"


def is_provider(grammar_bitmask):
    return bool(getattr(grammar_bitmask, "specso", False))


def drafts_by_row(X, rows, nv_l, n):
    """{logical row: the drafts the round verifies for it} (columns 1..nv of the block, as filled), rows = [(i, user, pos, runner row)]."""
    out = {}
    for i, _p, _pos, r in rows:
        m = min(int(nv_l[i]), n - 1)
        if m > 0:
            out[i] = [int(t) for t in X[r, 1 : 1 + m].tolist()]
    return out


def merge_caps(accept_cap, caps, rows, B):
    """accept_cap [B] (None = no cap) lowered to the provider's caps {logical row: cap}; returns the new tensor (or the old one when nothing changes)."""
    if not caps:
        return accept_cap
    r_of = {i: r for i, _p, _pos, r in rows}
    cap = torch.full((B,), NO_CAP) if accept_cap is None else accept_cap.clone()
    for i, c in caps.items():
        r = r_of.get(i)
        if r is not None:
            cap[r] = min(float(cap[r]), float(c))
    return cap


def mask_thunk(provider, drafts, rows, B, n, runner, stats):
    """The deferred mask of one round: called by SpecRunner._round while trace A runs (or before it when parameters are not set late)."""

    def build():
        import time

        t0 = time.perf_counter()
        block, caps = provider.build(drafts, n)
        if caps:
            runner.accept_cap = merge_caps(runner.accept_cap, caps, rows, B)
        packed = GM.permute_to_runner(block, [(i, r) for i, _p, _pos, r in rows], B, n, kv=n - 1, column0_only=False)
        stats["so_ms"] = stats.get("so_ms", 0.0) + 1e3 * (time.perf_counter() - t0)
        stats["so_rounds"] = stats.get("so_rounds", 0) + 1
        return packed

    return build


def attach_caps(ids_out, caps):
    """Hang the caps on the returned id tensor (``accept_caps`` [W] int32; the plugin's walk takes min(valid drafts, cap)). No caps: unchanged."""
    if not caps:
        return ids_out
    W, n = int(ids_out.shape[0]), int(ids_out.shape[1])
    c = torch.full((W,), n, dtype=torch.int32)
    for i, v in caps.items():
        if 0 <= int(i) < W:
            c[int(i)] = min(int(c[int(i)]), int(v))
    ids_out.accept_caps = c
    return ids_out
