# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""K-C (Dflash2 wide verify, D-714): host oracle of how the MoE front routes the 32-row carrier at ``B`` users x ``W`` rows (no device, no new kernel).

The front already takes any row count: ``FrontOpts.live_tokens`` (compile-time suffix fold, in the base) and the per-round row table (``live_table``, branch
``ssinghal/qwen4-levers-ab`` d9f00c45bbe, not merged) both read ``src_row`` = the logit row token ``c`` routes by.  What the wide round adds is only WHICH rows are live:

* compact row ``r = j B + u`` (``dfl.iface.compact_row``): rows ``0 .. B W - 1`` are live, ``B W .. 31`` are padded.  ``B W = 32`` (B = 4, W = 8 and B = 8, W = 4): no padded row, the front is
  the plain one (``live_tokens = 32`` = off) = the B = 16 k = 1 shape that is already in the tree.
* padded rows must NOT route by their own junk (that adds experts to the busiest chip: the WP5 finding): they route by compact row 0's logits (``live_tokens = B W`` or a table) -> their
  idx / scores are row 0's bit for bit -> the expert union is the live rows' union.  The ids replicated by ``iface.pad_compact`` do not keep them clones of row 0 (a dead lane's attention output
  is 0 from layer 0 on), so the fold / fill is what carries the guarantee, not the padding.
* idle lanes (a user slot without a request: its W rows run a dummy round) need the table: ``source_table`` below (live lane's rows by themselves, every other row by the lowest live row).

Everything here is a pure function of ``(B, W, live_lane)``; ``tests/test_dfl_kc_moe_rows_no_device.py`` pins it against ``reference.token_source_rows`` (suffix fold), ``mtp_v2.dead_fill_matrices`` (the
0/1 fill matmul) and the documented behaviour of the levers branch's ``V2Ctx.live_row_table``.
"""

from __future__ import annotations

import torch

from . import reference as ref

TOKENS = 32
STREAM_MAX_ROWS = 8  # == fused.moe_block.STREAM_MAX_ROWS (D-253; a test pins it): the K2a stream experts run rows <= 8, every wider round runs the stock moe_compute block


def live_rows(B: int, W: int) -> int:
    """Live compact rows ``B W`` (<= 32)."""
    if not (B >= 1 and W >= 1 and B * W <= TOKENS):
        raise ValueError(f"B x W = {B} x {W} does not fit the {TOKENS}-row carrier")
    return B * W


def front_live_tokens(B: int, W: int) -> int:
    """``FrontOpts.live_tokens`` / ``MoeFront.set_live_tokens`` argument of a wide round: ``B W`` (32 = fold off, the all-live shape)."""
    return live_rows(B, W)


def block_kind(B: int, W: int) -> str:
    """Which routed-experts program the wide round runs: ``k2a`` (stream experts, rows <= 8) or ``stock`` (``moe_compute``, bit-identical numerics to the B = 16 k = 1 path)."""
    return "k2a" if live_rows(B, W) <= STREAM_MAX_ROWS else "stock"


def source_rows(B: int, W: int) -> list[int]:
    """Suffix fold (every lane live): token ``c`` routes by logit row ``c`` for ``c < B W``, by row 0 for the padded rows (= ``reference.token_source_rows(B W)``)."""
    return ref.token_source_rows(front_live_tokens(B, W))


def source_table(B: int, W: int, live_lane=None) -> list[int]:
    """The per-round row table (``live_table``): a live lane's rows ``j B + u`` route by themselves, EVERY other row (padded rows, the rows of idle lanes) by the lowest live row
    (compact row ``u0`` of the lowest live lane); nobody live -> row 0.  ``live_lane`` None = all lanes live (== ``source_rows``).
    """
    live_rows(B, W)
    live = [True] * B if live_lane is None else [bool(v) for v in live_lane]
    if len(live) != B:
        raise ValueError(f"live_lane has {len(live)} entries for B = {B}")
    lowest = next((u for u in range(B) if live[u]), 0)
    tab = []
    for c in range(TOKENS):
        u, j = (c % B, c // B) if c < B * W else (None, None)
        tab.append(c if (u is not None and live[u]) else lowest)
    return tab


def fill_matrix(rows: int) -> torch.Tensor:
    """The 0/1 [32, 32] fill matmul (``mtp_v2.dead_fill_matrices`` generalised from 2 B to ``rows``): identity on rows < ``rows``, column 0 on the padded rows.  The fold replaces it (one program
    per layer saved); equal on the router logits, NOT on x / shared (the fold leaves those rows as they are: junk, never read, but they must stay FINITE: the lane permutations and
    ``RowShift`` are 0/1 matmuls and 0 x Inf = NaN)."""
    if not 1 <= rows <= TOKENS:
        raise ValueError(f"rows {rows} outside 1..{TOKENS}")
    m = torch.zeros(TOKENS, TOKENS)
    m[:rows, :rows] = torch.eye(rows)
    m[rows:, 0] = 1
    return m


def wide_plan(B: int, W: int) -> dict:
    """What K-H wires for one compile target: rows, padded rows, the ``live_tokens`` to set on every layer's front, whether a fold is needed at all, the experts program."""
    n = live_rows(B, W)
    return dict(
        B=B, W=W, rows=n, padded=TOKENS - n, live_tokens=front_live_tokens(B, W), fold_needed=n < TOKENS, experts=block_kind(B, W),
        source_rows=source_rows(B, W),
    )  # fmt: skip
