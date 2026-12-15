# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa P2: opt-in fast QSA chain for ``QsaShard`` (default OFF; every variant has its own lone-smoke + PCC record in b2/b2-qsa/RESULT.md).

``QWEN4_QSA_FAST=1``: ``idx_tail`` (index_tail4: norm / RoPE / ring / pool / compressed row in one program), ``sel_pipe`` (selection_row_pipe),
``post_tiles=2`` (post_attention on 32 cores), ``seg_mask`` (length mask applied by segment_rows, no separate add) and ``mt_live`` (main_tail writes only
the live lanes' non-zero bytes into a persistent zero-initialised sparse query).
``QWEN4_QSA_SDPA_FID=HiFi2`` (default HiFi4): sparse_sdpa math fidelity (-3 us per layer, attn PCC -2e-5).
``QWEN4_QSA_KSPLIT=1`` (default OFF, except B = 4 in the V2 ring round where ``model.apply_lever_defaults`` sets it with X = 50, D-274; =0 opts out; F-QSA a): sparse_sdpa K-split (ksplit.py: 544-wide KV row with a ones column, sink merge folded into post_attention);
``QWEN4_QSA_KSPLIT_K`` overrides the per-lane-count K table.  Off = the chain options and every plain token are unchanged.
``QWEN4_QSA_ROWS34=1`` (default OFF; D-69): ``rows_per_user`` 3 / 4 (MTP k = 2 / 3) in ``QsaShard`` / ``QsaChipStock`` / ``StepInputs``.
``QWEN4_QSA_DRAFT_SCRATCH=1`` (default OFF; D-69 fix S): draft passes 2 .. k on the same caches without clobbering pass 1's KV / ring / compressed index rows.
``QWEN4_QSA_TAILFUSE=1`` (default OFF; D-116 item c): ``index_tail4`` and ``main_tail_live`` (+ kv_row_stage) in ONE program (qsa_q4.tails_fused: disjoint core rows) where both fit the
compute grid (<= 16 lanes per chip); off, or 32 lanes = the two programs.
``QWEN4_KV_FMT=e4m3`` (default ``bf16``; P2 F1): the KV pool of the QSA chains is raw fp8_e4m3 (``kv_layout.KvLayout``; plain 512 B / K-split 576 B rows); off = the bf16 pool bit for bit.
``QWEN4_QSA_ROWS8=1`` / ``QWEN4_WIDE=<W>`` (default OFF; K-D, D-713): ``rows_per_user`` up to 8 (Dflash2 wide round, ``qsa_wide``); both imply ``QWEN4_QSA_INDEX_K2``, which every ``rows_per_user`` > 2 requires
(also ``QWEN4_QSA_ROWS34``: set ``QWEN4_QSA_INDEX_K2=1`` with it, else rpu 3 / 4 refuses at build).
``QWEN4_QSA_INDEX_K2=1`` (default OFF; implied by ``QWEN4_QSA_ROWS8`` / ``QWEN4_WIDE`` unless explicitly 0, NOT by ``QWEN4_QSA_ROWS34``; required for ``rows_per_user`` > 2; K-D, D-713): the lane-parallel, position-keyed index program (``index_tail4(ring_pos=True)``,
kernel define ``RING_POS``): 16 ring snapshot groups per user (group = position & 15), one core pair per lane, compressed rows written by block completions only; fixes the 4-slot ring
hazard of a round whose rejected rows overwrite the open block's keys (``qsa_wide`` docstring).  Off = every kernel and table unchanged.
``QWEN4_QSA_ONE_INDEX=1`` (default OFF; Stage C / K1): the MTP index pass is ONE ``index_tail4`` program for all rows of a user (``rows_per_user`` lanes per pair, qsa_q4 K1)
instead of one program per row; off, or ``rows_per_user`` 1 = unchanged.
"""

import os

ENV, ENV_FID, ENV_KSPLIT = "QWEN4_QSA_FAST", "QWEN4_QSA_SDPA_FID", "QWEN4_QSA_KSPLIT"
ENV_LIVE = "QWEN4_QSA_LIVE_LANES"
ENV_ROWS34 = "QWEN4_QSA_ROWS34"
ENV_DRAFT = "QWEN4_QSA_DRAFT_SCRATCH"
ENV_TAILFUSE = "QWEN4_QSA_TAILFUSE"
ENV_ONE_INDEX = "QWEN4_QSA_ONE_INDEX"
ENV_ROWS8 = "QWEN4_QSA_ROWS8"
ENV_K2 = "QWEN4_QSA_INDEX_K2"
ENV_KV_FMT = "QWEN4_KV_FMT"


def ksplit_on() -> bool:
    return os.environ.get(ENV_KSPLIT, "0") == "1"


def kv_fmt() -> str:
    """``QWEN4_KV_FMT`` (default ``bf16`` = today's pool, bit for bit): ``e4m3`` = the raw fp8_e4m3 KV pool (P2 F1, ``kv_layout``).  Any other value is an error, never a silent default."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_layout

    fmt = os.environ.get(ENV_KV_FMT, "bf16")
    if fmt not in kv_layout.FMTS:
        raise ValueError(f"{ENV_KV_FMT}={fmt!r}: expected one of {kv_layout.FMTS}")
    return fmt


def live_lanes_on() -> bool:
    """``QWEN4_QSA_LIVE_LANES=1`` (default OFF; implied by the K-split): the QSA chain's pool / lanes are the LIVE ones of the pair, not the full 16 (QsaShard.chain_users).
    Alone it is a K = 1 lever (chain 262.6 us at 16 lanes, 240.5 at 8, 237.7 at 4): the K-split gate runs with it ON in both flag states to isolate the K-split.
    """
    return ksplit_on() or os.environ.get(ENV_LIVE, "0") == "1"


def max_rows_per_user() -> int:
    """``QWEN4_QSA_ROWS34=1`` (default OFF; D-69): ``rows_per_user`` 3 / 4 (MTP k = 2 / 3: k + 1 rows per user) are accepted, with ``QWEN4_QSA_INDEX_K2=1`` (``check_rows_per_user``); ``QWEN4_QSA_ROWS8=1`` or
    ``QWEN4_WIDE`` (K-D): up to 8; off = 1 | 2 only."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide

    return qsa_wide.rows_cap()


def index_k2_on() -> bool:
    """``QWEN4_QSA_INDEX_K2`` (see the module docstring): explicit 1 / 0, else implied by ROWS8 / WIDE."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_wide

    return qsa_wide.k2_on()


def draft_scratch_on() -> bool:
    """``QWEN4_QSA_DRAFT_SCRATCH=1`` (default OFF; D-69 fix S): the draft passes 2 .. k of the MTP layer (``QsaShard.enable_passes`` / ``set_lane_pos_pass`` / ``mixer_lanes_pass``)
    write a per-user scratch KV row and no index state, so they never overwrite pass 1's true entries; off = the naive pass (same caches at positions + i, the known clobber).
    """
    return os.environ.get(ENV_DRAFT, "0") == "1"


def tailfuse_on() -> bool:
    return os.environ.get(ENV_TAILFUSE, "0") == "1"


def one_index_on() -> bool:
    return os.environ.get(ENV_ONE_INDEX, "0") == "1"


def check_rows_per_user(rpu: int, users: int, lane_cap: int) -> None:
    cap = max_rows_per_user()
    if rpu not in range(1, cap + 1) or users * rpu > lane_cap:
        names = "1|2" + ("|3|4" if cap > 2 else "") + ("|5|6|7|8" if cap > 4 else "")
        raise ValueError(f"rows_per_user {names} with at most {lane_cap} lanes, got {rpu} x {users}")
    if rpu > 2 and not index_k2_on():  # rpu >= 3: the shared 4-slot ring hazard (qsa_wide 'ring_pos_required'): fail at build, never run it
        raise ValueError(
            f"rows_per_user {rpu} > 2 needs the K2 index program ({ENV_K2}=1): the shared 4-slot index ring corrupts the next block-completion row after a rejection"
        )


def chain_options() -> dict:
    opts = {}
    if (
        os.environ.get(ENV, "1") == "1"
    ):  # coordinator: FAST set default ON (D-26, bit-identical, no new sync); QWEN4_QSA_FAST=0 = old chain
        opts.update(idx_tail=True, sel_pipe=True, post_tiles=2, seg_mask=True, mt_live=True)
    if ksplit_on():
        opts["ksplit"] = True
    if kv_fmt() != "bf16":
        opts["kv_fmt"] = kv_fmt()
    if tailfuse_on():
        opts["tail_fuse"] = True
    if one_index_on():
        opts["one_index"] = True
    if index_k2_on():
        opts["ring_pos"] = True
    if os.environ.get(ENV_FID):
        opts["fid_sdpa"] = os.environ[ENV_FID]
    return opts
