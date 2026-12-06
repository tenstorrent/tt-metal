# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-MOE test helpers, CPU only (no ttnn): synthetic top-8 routing cases for one chip's 64 local experts and the bit-exact check of the
``moe_pack.LocalRoutedGather`` outputs against its torch golden.  Shared by ``k1_pack_smoke.py`` (direct op) and ``k1_moe.py`` (``--routing``)."""

import torch

E, K, E_LOC = 256, 8, 64
SENTINEL = E  # ids >= E: "no expert" (a pad); 65535 too
CASES = ("random", "skew90", "nonlocal", "one_expert", "sentinel")
HOT_OFFSETS = (0, 7, 13, 21, 34, 40, 55, 63)  # the 8 local experts of the skew case (spread over the chip's 64)


def _distinct(g, t, allowed):
    """[t, 8] distinct ids per row drawn uniformly from the 1-D id set ``allowed``."""
    r = torch.rand(t, len(allowed), generator=g)
    return allowed[torch.argsort(r, dim=1)[:, :K]]


def make_routing(case: str, t: int, lo: int, seed: int = 0):
    """``(ids [t, 8] int64, scores [t, 8] bf16)`` of a routing case; ``lo`` = the chip's first global expert (its 64 experts are lo..lo+63).

    random: 8 distinct experts per token.  skew90: 90 % of the tokens on the same 8 local experts (permuted per token), the rest random.
    nonlocal: no token touches a local expert (counts all 0).  one_expert: every token has local expert lo+5 (count == t), the other 7 slots non-local.
    sentinel: random, with 10 % of the slots 256 and 2 % 65535 (ids >= E must be ignored)."""
    g = torch.Generator().manual_seed(seed * 1000 + t)
    allx = torch.arange(E)
    local = (allx >= lo) & (allx < lo + E_LOC)
    if case == "random":
        ids = _distinct(g, t, allx)
    elif case == "skew90":
        hot = torch.tensor([lo + o for o in HOT_OFFSETS])
        ids = _distinct(g, t, allx)
        hit = torch.rand(t, generator=g) < 0.9
        ids[hit] = _distinct(g, int(hit.sum()), hot)
    elif case == "nonlocal":
        ids = _distinct(g, t, allx[~local])
    elif case == "one_expert":
        ids = _distinct(g, t, allx[~local])
        slot = torch.randint(0, K, (t,), generator=g)
        ids[torch.arange(t), slot] = lo + 5
    elif case == "sentinel":
        ids = _distinct(g, t, allx)
        u = torch.rand(t, K, generator=g)
        ids[u < 0.10] = SENTINEL
        ids[u > 0.98] = 65535
    else:
        raise ValueError(f"unknown routing case {case!r}: {CASES}")
    scores = (torch.rand(t, K, generator=g) + 0.01).to(
        torch.bfloat16
    )  # nonzero: a zero weight would be skipped by the consumer
    return ids.to(torch.int64), scores


def check_pack(h_counts, h_offsets, h_ri, h_w, h_buf, gold, x_host) -> dict:
    """Bit-exact comparison of the pack program's outputs (host tensors) with ``LocalRoutedGather.golden`` = ``gold`` = (rows, counts, offsets, row_index, weights).

    ``h_counts`` / ``h_offsets`` [1, E] (all 256 entries), ``h_ri`` [T, K] uint32 as int64, ``h_w`` [T, K] bf16, ``h_buf`` [M, H] bf16 (only the real rows
    are compared: padding rows are never written), ``x_host`` [T, H] bf16.  Returns the per-output verdicts and ``ok``.
    """
    rows, g_counts, g_offsets, g_ri, g_w = gold
    out = dict(
        counts_ok=bool(torch.equal(h_counts.reshape(-1).to(torch.int64), g_counts)),
        offsets_ok=bool(torch.equal(h_offsets.reshape(-1).to(torch.int64), g_offsets)),
        row_index_ok=bool(torch.equal(h_ri.to(torch.int64) & 0xFFFFFFFF, g_ri)),
        weights_ok=bool(
            torch.equal(h_w.contiguous().view(torch.int16), g_w.to(torch.bfloat16).contiguous().view(torch.int16))
        ),
    )
    bad = 0
    if rows:
        r_idx = torch.tensor(list(rows.keys()))
        toks = torch.tensor(list(rows.values()))
        bad = int(
            (h_buf[r_idx].contiguous().view(torch.int16) != x_host[toks].contiguous().view(torch.int16))
            .any(dim=1)
            .sum()
        )
    out.update(buffer_rows=len(rows), buffer_bad_rows=bad, local_pairs=int(g_counts.sum()), busiest=int(g_counts.max()))
    out["ok"] = all(out[k] for k in ("counts_ok", "offsets_ok", "row_index_ok", "weights_ok")) and bad == 0
    return out
