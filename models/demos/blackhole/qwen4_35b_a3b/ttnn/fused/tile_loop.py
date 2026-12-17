# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V (D-796, ``QWEN4_K7_ROWS``, default OFF): the one-tile row ops over the 32-row tiles of a 64 / 128-row round.

Every op below is a ONE 32-row-tile program (``hc_program``'s rows contract: "every decode activation is one 32-row tile").  A multi-tile round holds its activations as a LIST of per-tile tensors
(tile t = compact rows 32 t .. 32 t + 31, ``dfl.iface.split_tiles``) and these wrappers run the unchanged op once per tile on that tile's tensors, with ONE shared ``state`` / ``Layout`` / constants
(weights are uploaded once; the weight stream is re-read per tile: the "call per tile" cost).  Per tile the result is the 32-row op's result by construction (same program, same inputs) -- the bit-equality
gate of KV_TWOTILE_K7 s6 is therefore a plumbing check (right tile to the right call), not a numerics question.  An in-kernel multi-tile loop (one weight stream for both tiles: the ``T`` columns of the s2
table, -0.7 ms gr_read / -0.4 ms head at B = 8) would replace these calls behind the same signatures.

* ``gr_read_tiles`` / ``gr_write_tiles``   the hyper-connection read / write (``fused/gr_read``, ``fused/gr_write``); ``coef`` is one ``[1, 1, 1, 128]`` vector PER TILE (branch * 32 + row-in-tile)
* ``greedy_candidates_tiles`` / ``resolve_tiles``   the head's candidates and resolve (``fused/greedy_tail``, rows 1..32 per call): one packed row set and one fp32 token row ``[1, 1, 1, 32]`` per tile
"""

from __future__ import annotations

TILE = 32


def tile_count(rows: int) -> int:
    if int(rows) < 1:
        raise ValueError(f"rows {rows}")
    return -(-int(rows) // TILE)


def tile_live(rows: int, t: int) -> int:
    """Live rows of tile ``t`` of a ``rows``-row round (a PREFIX of the tile: compact rows are dense from 0)."""
    n = tile_count(rows)
    if not 0 <= t < n:
        raise ValueError(f"tile {t} outside the {n} tiles of {rows} rows")
    return min(TILE, int(rows) - TILE * t)


def tile_gate_rows(gate_rows, rows: int, t: int):
    """``gr_read(gate_rows=)`` of tile ``t``: ``gate_rows`` counts live rows of the WHOLE round (None = every row of the tile); a full tile passes None (the whole-tile gate), a partial tile its live prefix (>= 1)."""
    if gate_rows is None:
        return None
    live = min(max(1, int(gate_rows) - TILE * t), tile_live(rows, t))
    return None if live >= TILE else live


def _check(name: str, seq, rows: int):
    if len(seq) != tile_count(rows):
        raise ValueError(f"{name}: {len(seq)} tiles for {rows} rows ({tile_count(rows)} needed)")


def gr_read_tiles(residuals, state: dict, rows: int, *, gate_rows=None, absorbs=None, layout=None, **kw) -> list:
    """``[gr_read(R_t, state, ...)]``: per tile ``(block_t, coef_t)`` (``(block_t, coef_t, R'_t)`` with ``absorbs[t] = (reduced_t, coef_prev_t)``).  ``kw`` goes to every call unchanged.
    One ``Layout`` for all tiles (built by the first call when ``layout`` is None)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr

    _check("residuals", residuals, rows)
    if absorbs is not None:
        _check("absorbs", absorbs, rows)
    out = []
    for t, r in enumerate(residuals):
        if layout is None:
            layout = grr.Layout(r.device())
        out.append(
            grr.gr_read(
                r,
                state,
                layout=layout,
                gate_rows=tile_gate_rows(gate_rows, rows, t),
                absorb=None if absorbs is None else absorbs[t],
                **kw,
            )
        )
    return out


def gr_write_tiles(block_outputs, residuals, injections, rows: int, **kw) -> list:
    """``[gr_write(block_t, R_t, coef_t, ...)]``: the new residual tile per tile (``injections[t]`` = tile t's coefficient vector or tile)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_write as grw

    for n, v in (("block_outputs", block_outputs), ("residuals", residuals), ("injections", injections)):
        _check(n, v, rows)
    return [grw.gr_write(b, r, i, **kw) for b, r, i in zip(block_outputs, residuals, injections)]


def greedy_candidates_tiles(logits_tiles, rows: int, **kw) -> list:
    """``[greedy_candidates(logits_t, ...)]``: logits per tile ``[1, 1, live_t, vocab]`` bf16 TILE (``live_t`` = ``tile_live``); per tile the (values, indices, packed) triple."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import greedy_tail as gt

    _check("logits_tiles", logits_tiles, rows)
    for t, lg in enumerate(logits_tiles):
        if int(lg.shape[2]) != tile_live(rows, t):
            raise ValueError(f"logits tile {t}: {int(lg.shape[2])} rows, expected {tile_live(rows, t)}")
    return [gt.greedy_candidates(lg, **kw) for lg in logits_tiles]


def resolve_tiles(gathered_tiles, tie_break, vocab_starts, rows: int, *, intos=None, **kw) -> list:
    """``[resolve(gathered_t, ...)]``: one fp32 token row ``[1, 1, 1, 32]`` per tile (lane r of tile t = compact row 32 t + r's global id); ``intos[t]`` = the resident token row of tile t."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import greedy_tail as gt

    _check("gathered_tiles", gathered_tiles, rows)
    if intos is not None:
        _check("intos", intos, rows)
    return [
        gt.resolve(g, tie_break, vocab_starts, into=None if intos is None else intos[t], **kw)
        for t, g in enumerate(gathered_tiles)
    ]


def token_ids(token_rows, rows: int):
    """The compact id vector ``[rows]`` from the per-tile token rows (host: fp32 ``[1, 1, 1, 32]`` tensors / arrays -> int64), lane r of tile t = compact row 32 t + r; the dead lanes of the last tile are dropped."""
    import numpy as np

    _check("token_rows", token_rows, rows)
    out = []
    for t, tr in enumerate(token_rows):
        v = np.asarray(tr, dtype=np.float32).reshape(-1)
        if v.size != TILE:
            raise ValueError(f"token row {t}: {v.size} lanes, expected {TILE}")
        out.append(v[: tile_live(rows, t)].astype(np.int64))
    return np.concatenate(out)
