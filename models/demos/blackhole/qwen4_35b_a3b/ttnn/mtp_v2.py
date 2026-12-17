# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2b (MTP k=1, V2): PER-USER advance on the WP2 round machinery.  Python and stock ops only: no kernel, no new cross-core sync.

V1 (``mtp_rows``) shares three static scalars between the users of a round (QSA position, GDN conv-ring phase, PLE slot), so all users advance 1 or 2 positions
together (1 + alpha^B tokens per round).  Here every user has its own position and the three become per-lane DATA:

  QSA  lanes = (user, row) chain of b2-qsa WP3 (``QsaShard(rows_per_user=2)``): per-lane positions (``set_lane_pos``, host tables), both rows of every user in ONE chain,
       the users balanced over the two pairs.  Rollback = the user's position does not advance.  The compact carrier (x row lane u, d row lane B + u) goes through two
       exact 0/1 permutation matmuls around the chain (``V2Ctx.lane_perms``).
  GDN  the conv ring has ROLES instead of a rotation: ring[0..2] = history rows t-3, t-2, t-1, ring[3] = W1 (x row's), ``w2`` = W2 (d row's).  Step 1 reads (A, B, C) writes W1,
       step 2 reads (B, C, W1) writes W2 (+ the V1 state snapshot S1).  After the host knows the accept flags, ``commit`` moves every lane by 1 or 2 with ``ttnn.where`` (per-lane
       masks, in place): A' = m ? C : B, B' = m ? W1 : C, C' = m ? W2 : W1, state = m ? S2 : S1.  No trace variant depends on a phase.
  PLE  (one layer) the 9-slot ring is ONE stacked tensor [9,4,32,2048]; the three taps of every lane are gathered by one-hot slot masks (host: slot = (n_lane + call + 3 j) % 9),
       the two normalized rows are stashed and written to slot n % 9 (always) / (n + 1) % 9 (accepted) by the commit.
  Host per-user positions, accept flags, n-gram contexts, x / d tokens.  The trace variants are A | P | B + ONE commit trace (nothing depends on a position).

WP4 (the real 1x4 ring): the same round over ``Hooks`` = ``RingHooks`` (82 all-reduces + the candidate gather per round).  Every device runs the SAME program: the canonical-rows QSA chain
(``QsaShard`` under ``QSA_CANONICAL_ROWS``) with EQUAL live lanes per pair (balanced packing, B / 2 users x 2 rows each), the lane <-> compact permutations are per-device COMPOSITES (device d =
pair d // 2), the per-lane QSA step inputs are per-device host feeds (``mesh_slices.PerDevice``); GDN / PLE / masks are replicated.  The verdict / draft token rows come from the gathered head: every
round asserts they are IDENTICAL on all devices (``ChipMismatch``).

Device-side verdict advance (``QWEN4_VERDICT_ADVANCE`` = 1 | 2, env unset = OFF; ``model.apply_lever_defaults`` sets level 2 for the V2 ring round at k = 1 at B in ``model.VA_LIVE``, D-318, ``=0`` opts out; ``fused/verdict_advance``, VERDICT_ADVANCE_DESIGN.md): the commit trace gets P1 (acc flags, next ids4, next positions, PLE write mask 1) in front of
the GDN commit and, at level 2, P2 (the 7 PLE masks + the 8 QSA lane tables of the next round) behind the PLE ring commit; ``generate_mtp`` then feeds only the PLE rows of a round (a SEEDED round: the first round of a
generation, and every round after a host-committed one, is host-fed as before and writes ``pos_dev``).  Unsupported modes (``va_refusals``) fall back to the host path with a warning; ``QWEN4_VERDICT_ADVANCE_STRICT=1`` raises instead.

Prefill = forced-accept rounds over the prompt pairs (x = p[t], d = p[t+1], the MTP token row overridden by the true tokens so the draft KV is filled), one forced-reject round for an odd tail.
``generate_mtp(prefill="forced_traced")`` (B7 H5b): the forced pair rounds REPLAY a stage-B trace variant ``Bf`` whose draft reads the HOST-FED persistent ``forced_row`` instead of the
resolved token row (same ops, no mid-stage read, no new sync); only the last pair of an even prompt (its d-row draft needs the model's own verdict) stays eager.
``prefill="eager_bypass"`` = the legacy override rounds with the trace bypass (a captured trace is never replayed): the true-eager reference on a TRACED model after its first call (the plain
``prefill="eager"`` of a second call replays the captured stage-B trace and ignores the override, see B7_PLAN H5b item 9).
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn import (
    host_feed,
    moe_front_flag,
    page_cache,
    paged_idx,
    paged_kv,
    reset_fast,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import verdict_advance as va_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_chain import HcChain
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Qwen4Model, Seam, StepCtx
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp import MtpDraft
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import ROWS, RoundOut, RowShift, shift_matrices
from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import BlockMapTable
from models.demos.blackhole.qwen4_35b_a3b.ttnn.phase_log import phase

logger = logging.getLogger(__name__)
DRAM = ttnn.DRAM_MEMORY_CONFIG
SLOTS, STREAMS, HIDDEN, DIL = 9, 4, 2048, 3


def _dev(mesh, t: torch.Tensor, mc=DRAM):
    return ttnn.from_torch(
        t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mc
    )


def _upload(t: torch.Tensor, buf):
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(t.bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), buf
    )


def ple_tap_mem():
    """``QWEN4_PLE_TAP_L1=1`` (env unset = DRAM, the WP2b form; ``model.apply_lever_defaults`` sets it for the V2 ring round at k = 1, B = 4 | 8 | 16, D-310; ``=0`` opts out): the 4.7 MB ``multiply`` output of ``PleLaneRing.tap`` ([9,4,32,2048] bf16, ~43 KB per L1 bank on 110 banks, freed right after the
    ``sum``) goes to L1 instead of DRAM (D-301 / D-302 unit U1).  Read once per ``PleLaneRing`` construction (an eager pass and a capture of a stage must agree); the ``sum`` output stays in DRAM.
    """
    return ttnn.L1_MEMORY_CONFIG if os.environ.get("QWEN4_PLE_TAP_L1") == "1" else DRAM


def users_of_pair(pair: int, B: int, h: int) -> list[int]:
    """Users served by QSA ``pair``: ``[pair * h, min((pair + 1) * h, B))``."""
    return list(range(pair * h, min((pair + 1) * h, B)))


def lane_row(pair: int, k: int, r: int, canonical: bool = False) -> int:
    """Tile row of (user k of the pair, row r) in the lanes layout; ``canonical`` = the row0 = 0 chain of a mesh (``QSA_CANONICAL_ROWS``): rows ``2 k + r`` whatever the pair."""
    return 2 * k + r if canonical else 16 * pair + 2 * k + r


def lane_perm_matrix(B: int, h: int, pair: int, canonical: bool = False) -> torch.Tensor:
    """0/1 [32, 32]: ``(P @ x)[lane row] = x[compact row]`` with compact = user (x row) / B + user (d row); every other row zero."""
    P = torch.zeros(ROWS, ROWS)
    for k, u in enumerate(users_of_pair(pair, B, h)):
        for r in range(2):
            P[lane_row(pair, k, r, canonical), u + r * B] = 1
    return P


def lane_positions(pos, B: int, h: int) -> list[int]:
    """The 32 per-lane positions of the full tile for ``set_lane_pos``: user u (row 0) at pos[u], row 1 at pos[u] + 1, on both pairs."""
    lp = [0] * ROWS
    for pair in (0, 1):
        for k, u in enumerate(users_of_pair(pair, B, h)):
            for r in range(2):
                lp[lane_row(pair, k, r)] = int(pos[u]) + r
    return lp


def lane_shifts(shift, B: int, h: int, g: int = 2) -> list[int]:
    """The 32 per-lane rope shifts ``S`` of the full tile in the layout of ``lane_positions`` (user u: all ``g`` rows (2 = k 1; K + 1 of the k / wide rounds: lane ``16 pair + g i + j``) at ``shift[u]``; dead lanes 0): image requests (D-329), ``QsaShard.set_rope_shift``."""
    pl = 16 * max(
        1, -(-B * g // ROWS)
    )  # lanes per pair: 16 per 32-row tile (D-796: B = 8, g = 8 -> 32 lanes per pair, 64 in all)
    ls = [0] * (2 * pl)
    for pair in (0, 1):
        for k, u in enumerate(users_of_pair(pair, B, h)):
            for r in range(g):
                ls[pl * pair + g * k + r] = int(shift[u])
    return ls


# ---- WP5: dead rows that route like a live row -------------------------------------------------------------------------------------------------
# The rows 2B..31 of the carrier are dead (their outputs are never read).  After the PLE injection they are EXACTLY zero (``keep_x`` + ``down`` only carry the live rows), so from layer 1
# on every dead row has the same all-zero router input, whose top-k is a fixed set of ~7 experts in the id range 0..63: chip 0 works on ~6 more experts per layer than the others at
# B = 4 / 8 (WP4 section 13.6) and bounds the step.  Modes (env ``QWEN4_V2_DEAD_ROWS`` / ``ModelOptions.v2_dead_rows``, default moe (D-75; ``off`` = opt-out)):
#   ple: the PLE ``down`` matrix also copies row 0 of the second call into the dead rows (free: a constant, no op added); the dead rows then carry user 0's d row from layer 1 on, but their
#        attention output stays 0, so they drift away from it: the router sees "a live-like row" (one more expert set, spread over the chips, not all in 0..63).
#   moe: a 0/1 [32, 32] matmul (live rows identity, dead rows = row 0) on the MoE input of every layer incl. the MTP layer (41 small matmuls): the dead rows' router input IS live row 0's, so
#        their top-k is row 0's and NO extra expert is activated (the kernel works on the union of the rows' experts; <= 32 rows per expert).
#        ``QWEN4_MF_DEAD_FOLD=1`` (default off, needs the fused moe_front): the same effect without the matmuls: the front's token workers of the rows >= 2B read token 0's router logits
#        (``V2Ctx.fold_dead``, ``live_tokens`` of fused/moe_front), so idx / scores of the dead rows are row 0's bit for bit; their x rows / shared partial are not copies of row 0 (never read).
# Live rows are untouched either way (identity rows of an exact 0/1 matmul; dead rows never feed a live row: the QSA lane permutations and RowShift read only live rows, GDN / MoE are
# row-wise); the matmuls would carry a NaN / Inf of a dead row into the live rows (0 * Inf), the dead rows are finite copies of live rows.
DEAD_ROW_MODES = ("off", "ple", "moe")


def read0_cadence() -> int:
    """``QWEN4_V2_READ0=N`` (default 0 = off): read the verdict / draft rows of device 0 only; the 4-device identity check (``ChipMismatch``) runs on rounds 0..2, every N-th round and at the end."""
    n = int(os.environ.get("QWEN4_V2_READ0", "0"))
    if n < 0:
        raise ValueError(f"QWEN4_V2_READ0 must be >= 0 (the full-check cadence in rounds), got {n}")
    return n


def v2_absorb_on() -> bool:
    """``QWEN4_V2_ABSORB=1``: the V2 round's HC writes ride on the next HC read (``hc_chain.HcChain``) when ``QWEN4_HC_ABSORB`` is on too.  The raw flag is OFF; ``ModelOptions.best()`` / the demo turn it on for
    2 <= B <= 16 at k = 1 (``model.apply_lever_defaults``, D-226; ``QWEN4_V2_ABSORB=0`` opts out)."""
    return os.environ.get("QWEN4_V2_ABSORB", "0") == "1"


FEED_PIECES = ("c1", "c2", "c3", "c4")


def feed_levels() -> frozenset:
    """``QWEN4_V2_FEED_THREAD`` (default off, D-184): ``1`` = every piece, or a comma list of
      c1  the GDN commit's address check runs in the verdict wait instead of between the verdict and the commit launch (same check, every round);
      c2  the PLE n-gram hash + pread gather of the next round runs in a worker thread (numpy + ``os.preadv`` only), started right after ``commit`` returns, joined by the PLE feed;
      c3  the next round's QSA lane tables and PLE one-hot masks are built by the same worker (the ttnn feeds stay on the main thread);
      c4  the loop glue of ``generate_mtp`` without per-user tensor indexing.
    Bytes uploaded are identical to the serial path (host test); a worker failure or a join timeout aborts the round."""
    v = os.environ.get("QWEN4_V2_FEED_THREAD", "0")
    if v == "0":
        return frozenset()
    pieces = FEED_PIECES if v == "1" else tuple(v.split(","))
    if not pieces or any(x not in FEED_PIECES for x in pieces):
        raise ValueError(f"QWEN4_V2_FEED_THREAD must be 0, 1 or a comma list of {FEED_PIECES}, got {v!r}")
    return frozenset(pieces)


FEED_JOIN_TIMEOUT_S = (
    30.0  # a worker job that takes longer than this (a cold PLE table at worst) is a failure, not a wait
)


class FeedWorker:
    """Two worker threads for the host halves of the next round's feeds.  A job is numpy / torch / ``os.preadv`` only: NO ttnn call ever runs off the main thread."""

    def __init__(self):
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="v2feed")

    def submit(self, fn, *args):
        return self._pool.submit(fn, *args)

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)


def join_feed(fut, what: str):
    """The result of a worker job; its exception is re-raised here, a timeout is a RuntimeError (never a silent serial fallback)."""
    try:
        return fut.result(timeout=FEED_JOIN_TIMEOUT_S)
    except concurrent.futures.TimeoutError:
        raise RuntimeError(f"V2 feed worker: {what} not finished after {FEED_JOIN_TIMEOUT_S} s") from None


@dataclass
class FeedPrefetch:
    """The next round's worker jobs (``MtpV2Model.prefetch_feeds``); ``key`` = what they were built for."""

    key: tuple
    epoch: int | None = None  # ``PagedKV.snapshot`` taken before the worker job started (paged KV: host tables are stale once the epoch moved)
    lanes: object = None  # per layer: ``lane_pos_hosts`` or None
    taps: object = None  # (tap_hosts, write0_host)
    ple: object = None  # (rows, ctx_after)

    def futures(self):
        return [f for f in (self.lanes, self.taps, self.ple) if f is not None]


def effective_dead_rows(mode: str, B: int) -> str:
    """``mode`` validated; "off" when there are no dead rows (2 B == 32: B = 16)."""
    if mode not in DEAD_ROW_MODES:
        raise ValueError(f"v2_dead_rows must be one of {DEAD_ROW_MODES}, got {mode!r}")
    return mode if 2 * B < ROWS else "off"


def check_gate_rows(mode: str, B: int, warn: bool = True) -> None:
    """F-HC step 1 rule (D-130): ``QWEN4_HC_GATE_ROWS=1`` (row-limited HC read gate, ``model_build.gate_rows_on``) is validated with the default dead-row mode ``moe`` only.  With ``ple`` the
    dead rows are meant to be "live-like" (their own router input, spread over the chips) and the limited gate leaves them junk, which changes the expert load: ValueError.  ``off`` (dead rows
    zero) and B = 16 (``ple`` is then effectively ``off``: no dead rows) are not refused; ``off`` with dead rows (B < 16) logs a one-line warning (``warn``): perf only (D-130 follow-up).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model_build import gate_rows_on

    if not gate_rows_on():
        return
    eff = effective_dead_rows(mode, B)
    if eff == "ple":
        raise ValueError(
            "QWEN4_HC_GATE_ROWS=1 is not supported with v2_dead_rows='ple' (the row-limited HC gate leaves the dead rows junk, 'ple' needs them live-like): "
            "use v2_dead_rows='moe' (default, QWEN4_V2_DEAD_ROWS=moe) or unset QWEN4_HC_GATE_ROWS"
        )
    if eff == "off" and warn and 2 * B < ROWS:
        logger.warning(
            "QWEN4_HC_GATE_ROWS=1 with v2_dead_rows='off': the dead rows route junk through the MoE and may raise the busiest-chip expert count (perf only); use v2_dead_rows='moe'"
        )


def check_absorb_fits(chain_on: bool) -> None:
    """Audit-2 F1: the V2 round with the absorbed HC chain AND R' in L1 (``QWEN4_HC_R_L1=1``) fits only with ``QWEN4_GDN_DEPTH_IN_ITEMS=1``.  The L1 above the GDN step CBs has 2,112 B left in the V2
    round (133,184 B with DEPTH), one R' is 6,144 B per bank: without DEPTH the first GDN step after the first absorbed read throws a static-CB clash (loud, costs a window slot): ValueError at build.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_step import DEPTH_IN_ITEMS_ENV, depth_in_items_enabled

    if chain_on and model_build.r_mem() is not model_build.DRAM and not depth_in_items_enabled():
        raise ValueError(
            f"QWEN4_V2_ABSORB=1 with QWEN4_HC_R_L1=1 needs {DEPTH_IN_ITEMS_ENV}=1 (the V2 round leaves 2,112 B above the GDN step CBs, one R' is 6,144 B per bank: "
            f"static-CB clash at the first GDN step): set {DEPTH_IN_ITEMS_ENV}=1 or unset QWEN4_HC_R_L1"
        )


def dead_fill_matrices(B: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fill, down_fill)`` 0/1 [32, 32]: ``fill @ x`` = x on rows < 2B, row 0 on the dead rows 2B..31; ``down_fill @ x`` = ``RowShift.down`` (rows 0..B-1 -> B..2B-1) plus row 0 on the dead rows."""
    if not 1 <= B < ROWS // 2:
        raise ValueError(f"dead rows need B < 16, got {B}")
    fill = torch.zeros(ROWS, ROWS)
    fill[: 2 * B, : 2 * B] = torch.eye(2 * B)
    fill[2 * B :, 0] = 1
    down_fill = shift_matrices(B)[1].clone()
    down_fill[2 * B :, 0] = 1
    return fill, down_fill


class ChipMismatch(RuntimeError):
    """The devices of the ring disagree on a value that must be identical (the gathered head's verdict / draft rows): the accept decision would diverge."""


class V2Ctx:
    """Resources shared by every layer of one V2 model: the row shift, the per-lane accept masks (device, rewritten every round), the QSA lane permutations and the
    scratch GDN output.  ``pairs`` (1x4 mesh, canonical rows): the QSA pair of every device; the lane permutations are then per-device composites.
    """

    def __init__(self, mesh, B: int, h: int, shared: dict, pairs=None, dead_rows: str = "off"):
        self.mesh, self.B, self.h = mesh, B, h
        self.dead_rows = effective_dead_rows(dead_rows, B)
        check_gate_rows(dead_rows, B, warn=False)  # backstop: ``MtpV2Model`` already checks before it builds the layers
        self.pairs = None if pairs is None else [int(p) for p in pairs]
        self.pd = None
        if self.pairs is not None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mesh_slices import PerDevice

            self.pd = PerDevice(mesh)
        self.shift = RowShift(mesh, B)
        self.p_fill = self.p_dn_fill = None
        self.fold = False  # ``fold_dead``: the dead rows are routed inside moe_front, no fill matmul
        if self.dead_rows != "off":
            fill, down_fill = dead_fill_matrices(B)
            self.p_fill = _dev(mesh, fill.reshape(1, 1, ROWS, ROWS))
            self.p_dn_fill = _dev(mesh, down_fill.reshape(1, 1, ROWS, ROWS))
        out2 = shared.get("gdn_out2")
        if out2 is None:
            out2 = shared["gdn_out2"] = ttnn.from_torch(
                torch.zeros(1, 1, 32, D.VALUE_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )  # fmt: skip
        self.out2 = out2
        self.m_ring2 = _dev(mesh, torch.zeros(1, 1, B, 1))  # 1 = the lane advanced 2 (GDN ring roles)
        self.m_state1 = _dev(mesh, torch.zeros(1, B, 1, 1))  # 1 = the lane advanced 1 (GDN state back to the snapshot)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self._perms: dict = {}
        self.mutate_ring = False

    def lane_perms(self, pair: int, canonical: bool = False):
        key = "canonical" if canonical else pair
        if key not in self._perms:
            if (
                canonical
            ):  # one composite per device: compact rows of ITS pair's users -> canonical lane rows (and back)
                if self.pd is None:
                    raise ValueError("canonical lane permutations need the per-device pairs (V2Ctx(pairs=...))")
                Ps = [lane_perm_matrix(self.B, self.h, p, canonical=True).reshape(1, 1, ROWS, ROWS) for p in self.pairs]
                up = lambda ts: self.pd.upload(  # noqa: E731
                    [t.bfloat16().contiguous() for t in ts], ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM
                )
                self._perms[key] = (up(Ps), up([P.transpose(-1, -2) for P in Ps]), self.ckc)
            else:
                P = lane_perm_matrix(self.B, self.h, pair).reshape(1, 1, ROWS, ROWS)
                self._perms[key] = (_dev(self.mesh, P), _dev(self.mesh, P.transpose(-1, -2)), self.ckc)
        return self._perms[key]

    def fill_dead(self, block):
        """``moe`` mode: the MoE input with the dead rows replaced by live row 0 (a new tensor, the caller frees it unless it IS ``block``: after ``fold_dead`` the fill is
        inside moe_front and ``block`` itself is returned)."""
        return block if self.fold else self.shift._mm(self.p_fill, block)

    def fold_dead(self, layers) -> bool:
        """``QWEN4_MF_DEAD_FOLD=1`` (default off), ``moe`` mode: every layer's fused moe_front routes the rows >= 2B by token 0's logits (idx / scores = row 0's, bit for bit), so the
        0/1 fill matmul (one program per layer) is skipped.  All or nothing: a layer without the fused front keeps the matmul for all (the fold is undone).
        """
        self.fold = False
        if self.dead_rows != "moe" or not moe_front_flag.dead_fold_enabled():
            return False
        layers = list(layers)
        if all(getattr(layer, "set_dead_live", lambda n: False)(2 * self.B) for layer in layers):
            self.fold = True
        else:
            for layer in layers:
                getattr(layer, "set_dead_live", lambda n: False)(ROWS)
        return self.fold

    def down(self, x):
        """``RowShift.down`` of the PLE second call (``ple`` mode: also fills the dead rows with row 0)."""
        return self.shift._mm(self.p_dn_fill, x) if self.dead_rows == "ple" else self.shift.down(x)

    def set_accept(self, acc: np.ndarray):
        a = torch.as_tensor(acc, dtype=torch.float32)
        r = 1 - a if self.mutate_ring else a  # mutation sanity: the GDN ring roles move by the WRONG amount
        _upload(r.reshape(1, 1, self.B, 1), self.m_ring2)
        _upload((1 - a).reshape(1, self.B, 1, 1), self.m_state1)


class PleLaneRing:
    """The PLE conv ring with a per-lane slot: ``ring`` [9,4,32,2048], taps gathered by one-hot masks, writes by the commit (``PleDevice.lane_hook``)."""

    tap_mem = DRAM  # the k = 1 constructor below reads ``QWEN4_PLE_TAP_L1``; ``PleLaneRingK`` (k >= 2, not measured) does not call it and stays in DRAM

    def __init__(self, mesh, B: int):
        self.mesh, self.B = mesh, B
        self.tap_mem = ple_tap_mem()
        z = lambda s: _dev(mesh, torch.zeros(s))  # noqa: E731
        self.ring = z((SLOTS, STREAMS, ROWS, HIDDEN))
        self.stash_buf = [z((1, STREAMS, ROWS, HIDDEN)) for _ in range(2)]
        self.tap_masks = [[z((SLOTS, 1, ROWS, 1)) for _ in range(3)] for _ in range(2)]
        self.write_masks = [z((SLOTS, 1, ROWS, 1)) for _ in range(2)]
        self.call, self._tmp, self.slot_offset = 0, [], 0  # slot_offset != 0 = mutation sanity (a wrong per-lane slot)

    def _onehot(self, slots) -> torch.Tensor:
        """[9, 1, 32, 1] one-hot of ``slots[lane] % 9`` per lane (None = no slot: an all-zero column)."""
        s = np.array([-1 if x is None else int(x) % SLOTS for x in slots], dtype=np.int64)
        m = np.zeros((SLOTS, 1, ROWS, 1), dtype=np.float32)
        lanes = np.flatnonzero(s >= 0)
        m[s[lanes], 0, lanes, 0] = 1
        return torch.from_numpy(m)

    def reset(self):
        if reset_fast.device():  # QWEN4_RESET=device
            reset_fast.zero_(self.ring)
            return
        _upload(torch.zeros(SLOTS, STREAMS, ROWS, HIDDEN), self.ring)

    def tap_hosts(self, pos):
        """The host tensors of ``set_taps`` (numpy / torch only: a worker thread may build them)."""
        pos = np.asarray(pos, dtype=np.int64)
        return [[self._onehot(pos + (c + DIL * j + self.slot_offset)) for j in range(3)] for c in range(2)]

    def write0_host(self, pos):
        return self._onehot(np.asarray(pos, dtype=np.int64))

    def set_taps(self, pos, hosts=None):
        hosts = self.tap_hosts(pos) if hosts is None else hosts
        for c in range(2):
            for j in range(3):
                _upload(hosts[c][j], self.tap_masks[c][j])

    def set_write0(self, pos, host=None):
        """The commit's write mask of row 0 depends on the positions only: fed with the taps, before the stages, so it is off the critical path between the verdict and the commit."""
        _upload(self.write0_host(pos) if host is None else host, self.write_masks[0])

    def set_write1(self, pos, acc):
        _upload(self._onehot([int(p) + 1 if a else None for p, a in zip(pos, acc)]), self.write_masks[1])

    def set_writes(self, pos, acc):
        self.set_write0(pos)
        self.set_write1(pos, acc)

    # ---- PleDevice hooks
    def tap(self, j: int):
        prod = ttnn.multiply(self.ring, self.tap_masks[self.call][j], memory_config=self.tap_mem)
        g = ttnn.sum(prod, dim=0, keepdim=True, memory_config=DRAM)
        ttnn.deallocate(prod)
        self._tmp.append(g)
        return g

    def stash(self, xn):
        ttnn.copy(xn, self.stash_buf[self.call])
        for t in self._tmp:
            ttnn.deallocate(t)
        self._tmp.clear()

    def commit(self):
        for c in range(2):
            ttnn.where(self.write_masks[c], self.stash_buf[c], self.ring, output_tensor=self.ring)


def ple_two_v2(ple, hook: PleLaneRing, rows1, rows2, h, shift: RowShift, down=None):
    """``mtp_rows.ple_two`` on the lane ring: both calls read the pre-round ring (the taps are >= 2 positions back), nothing is written until ``commit``."""
    hook.call = 0
    h1, _ = ple.step(rows1, h)
    hook.call = 1
    hs = shift.up(h)
    h2s, _ = ple.step(rows2, hs)
    ttnn.deallocate(hs)
    lo = (down or shift.down)(h2s)
    ttnn.deallocate(h2s)
    top = shift.keep_x(h1)
    ttnn.deallocate(h1)
    out = ttnn.add(top, lo, memory_config=top.memory_config())
    ttnn.deallocate(top)
    ttnn.deallocate(lo)
    return out


class ExpertLog:
    """Per-layer router decisions of EAGER rounds, as per-device-range counts (the slice-0 +2 ms question: is the MoE cost the expert-id range or the hardware?).

    ``record(layer_index, layer)`` reads the persistent routed ids of the layer's fused MoE front on EVERY device (they must be identical: the router is replicated) right after the
    layer's MoE; ``ranges`` = the expert-id range ``[lo, lo + 64)`` of every device's experts.  An expert is ACTIVE on a device when at least one row routes to it (the kernel works on all
    32 rows, dead rows included); ``live_rows`` = the rows of real tokens (V2: 2 B, plain: B).  ``summary()`` -> per device: mean active experts per layer over all rows / live rows.
    """

    def __init__(self, parts, ranges, live_rows: int):
        self.parts, self.ranges, self.live_rows = parts, [(int(a), int(b)) for a, b in ranges], int(live_rows)
        self.rows: list = []  # (layer, ids [rows, 8] int64)

    def record(self, layer_index: int, layer) -> None:
        idx = layer.moe_shard.blk.front.idx
        t = self.parts.read_all(idx)  # [devices, ...]
        n = t.shape[0]
        ids = t.reshape(n, -1, 8).to(torch.int64)
        if not bool((ids == ids[0]).all()):
            raise ChipMismatch(f"layer {layer_index}: the router ids differ between the devices")
        self.rows.append((int(layer_index), ids[0].numpy()))

    @staticmethod
    def active(ids: np.ndarray, lo: int, hi: int) -> int:
        u = np.unique(ids)
        return int(((u >= lo) & (u < hi)).sum())

    def summary(self) -> dict:
        per = {}
        for layer, ids in self.rows:
            per.setdefault(layer, []).append(ids)
        out = dict(ranges=self.ranges, layers=len(per), calls=len(self.rows), live_rows=self.live_rows)
        for tag, sl in (("all_rows", slice(None)), ("live_rows", slice(0, self.live_rows))):
            mean = [
                [float(np.mean([self.active(i[sl], lo, hi) for i in v])) for lo, hi in self.ranges]
                for _, v in sorted(per.items())
            ]
            out[f"mean_active_per_layer_{tag}"] = [
                round(float(np.mean([m[d] for m in mean])), 3) for d in range(len(self.ranges))
            ]
            out[f"per_layer_{tag}"] = {int(k): [round(x, 2) for x in m] for (k, _), m in zip(sorted(per.items()), mean)}
            out[f"mean_busiest_chip_{tag}"] = round(
                float(np.mean([max(m) for m in mean])), 3
            )  # the busiest chip of every layer bounds the step
        return out


@dataclass
class V2Result:
    tokens: list  # per user: the generated ids (new_tokens of them)
    rounds: list  # per round: dict(pos [B], acc [B] bool)
    prefill_s: float
    rounds_s: float


class MtpV2Model(Qwen4Model):
    """``Qwen4Model`` whose step is the V2 round (needs ``opts.mtp_lanes``, ``B = opts.live <= 16`` real users).  Plain stepping is NOT available (use a plain model of the
    same options minus ``mtp_lanes`` for the reference: G1')."""

    RESET_DEFAULT = (
        "host"  # CPU-tested only: QWEN4_RESET=device must be set explicitly until a chip check (ttnn/reset_fast.py)
    )

    phase_s = (
        None  # WP7a: a dict {phase: [seconds]} turns on the per-phase host timing of ``round`` / ``commit`` (harness)
    )
    _prefetch = None  # ``FeedPrefetch`` of the next round (``QWEN4_V2_FEED_THREAD`` c2 / c3), consumed by its ``round``
    _worker = None  # ``FeedWorker``, created by the first prefetch
    _addr_checked = False  # this round's ``GdnCommit.check_addresses`` already ran in the verdict wait (``QWEN4_V2_FEED_THREAD=c1``): ``commit`` skips it
    va_level = 0  # QWEN4_VERDICT_ADVANCE actually in effect (0 = host path; refusals reset it)
    va_p1 = va_p2 = None  # ``verdict_advance.AdvanceP1`` / ``TablesP2`` (S2)
    va_refusal = ()  # why the flag was refused (empty = accepted or not requested)
    _va_owner = (
        va_rope
    ) = (
        va_cfg
    ) = None  # level 2: the QSA layer that owns the shared step inputs, the rope tables and the per-device pair row of P2 (``_va_p2_setup``)
    _va_active = False  # ``generate_mtp`` runs the device-advanced loop (no draft_hook)
    _va_seeded = False  # the device holds the NEXT round's feeds (the last commit was a device-advancing one)
    _va_warmed = False  # P1 / P2 ran once (program cache + DRAM kernel binaries) in round 0, BEFORE the first trace capture of the process (D-315)
    _cm_va = None  # the device-advancing commit trace (P1 | GDN commit | PLE ring commit | P2)
    _va_pos_expect = (
        None  # the host pos of the round being read: its verdict wait also reads ``pos_dev`` (identity check)
    )
    _pending = False  # a round ran and is not committed yet: ``commit`` is NOT idempotent (it rolls the GDN ring roles / flips ``sel``), see ``round`` / ``commit``
    rope_shifts = None  # image requests (D-329): int64 [B] per-user rope shift S (None = text only: every table is the text path's, byte for byte), see ``set_rope_shifts``

    def __init__(self, *a, draft_factory=None, **kw):
        """``draft_factory(build, parts) -> MtpDraft`` (default ``MtpDraft``; a mesh passes ``mesh_slices.draft_factory(ms)`` so the draft layer has per-device slice weights)."""
        phase("v2_init_start")
        o0 = kw.get("options")
        self.v2_absorb = (
            v2_absorb_on()
        )  # audit-2 F6: ONE read per model build (eager passes and captures of a stage must agree; an env flip mid-process changes nothing)
        if o0 is not None and o0.mtp_lanes:
            check_gate_rows(
                o0.v2_dead_rows, o0.live
            )  # before the layers are built (the gate flag is read at layer build)
            check_absorb_fits(o0.hc_absorb and self.v2_absorb)  # (F1) before the build as well
        super().__init__(*a, **kw)
        phase("v2_base_model_built")
        o = self.opts
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as _mb
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag

        phase(
            "v2_absorb_effective",
            chain=bool(o.hc_absorb and self.v2_absorb and all(hasattr(l, "hc_read_absorbed") for l in self.layers)),
            hc_absorb=bool(o.hc_absorb),
            v2_absorb=bool(self.v2_absorb),
            r_mem="DRAM" if _mb.r_mem() is _mb.DRAM else "L1",
            qsa_live_lanes=qsa_flag.live_lanes_on(),
        )  # what the stage traces are built with (D-226: the demo's lever defaults must reach the build)
        if not o.mtp_lanes:
            raise ValueError("MtpV2Model needs ModelOptions(mtp_lanes=True)")
        if o.device_feed or o.early_positions:
            raise ValueError("the MTP round feeds its ids from the host (device_feed / early_positions off)")
        B = o.live
        self.B, self.h = B, pair_users(B, o.mtp_pair_users)
        pairs = None
        if getattr(
            self.parts, "multi", False
        ):  # a real multi-device mesh: device d = converter chip mesh_chips[d]; both QSA pairs on it = canonical rows, per-device pair data
            if o.mesh_chips is None or len(o.mesh_chips) != int(self.mesh.get_num_devices()):
                raise ValueError("a multi-device mesh needs ModelOptions(mesh_chips=<converter chip of every device>)")
            pairs = [int(c) // 2 for c in o.mesh_chips]
            pairs = pairs if len(set(pairs)) > 1 else None
        self.pairs = pairs
        self.feed_pairs = (
            None  # mutation sanity: the pairs whose lane positions the devices are FED (a wrong pair-to-device map)
        )
        self.check_chips = bool(
            getattr(self.parts, "multi", False)
        )  # every round: the verdict / draft rows must be identical on all devices
        self.async_read = (
            os.environ.get("QWEN4_V2_ASYNC_READ", "1") == "1"
        )  # WP7a: one async D2H of both rows instead of two blocking reads (=0: the old reads)
        self.read0 = read0_cadence()
        self.v2 = V2Ctx(self.mesh, B, self.h, self.build.shared, pairs=pairs, dead_rows=o.v2_dead_rows)
        for layer in self.layers:
            layer.enable_v2(self.v2)
        phase("v2_enabled")
        self.committer = None  # F-GDN: ONE program commits every GDN layer's ring roles and state (QWEN4_GDN_COMMIT=1; unrun on a device)
        if gdn_commit.enabled():
            self.committer = gdn_commit.GdnCommit(
                [layer.mix for layer in self.layers if layer.kind == "gdn"], self.mesh
            )
            rep = (
                self.committer.boot_check()
            )  # first boot above 2 GiB per bank: the real addresses, the DRAM headroom and the table readback go to the arm log (a plain print like persist_trace: a window sets no logging level)
            print(f"INFO gdn_commit table layers={self.committer.layers} {rep}", flush=True)
            phase("gdn_commit_constructed", layers=self.committer.layers, **rep)
        self.draft = (draft_factory or MtpDraft)(self.build, self.parts)
        page_cache.drop_noted()  # QWEN4_DROP_WEIGHT_CACHE=1: the MTP layer's weight files too
        phase("v2_draft_built")
        self.draft.layer.enable_v2(self.v2)
        if self.v2.dead_rows == "moe":
            self.v2.fold_dead([*self.layers, self.draft.layer])
            self.draft.block_hook = self.v2.fill_dead
        self.paged = getattr(o, "paged", None)
        self.pidx = getattr(o, "pidx", None)  # IDX: the paged index pool (QWEN4_PAGED_IDX), wired with the block table
        if self.paged is not None:
            self._wire_paged()
        self.expert_log = None  # ``ExpertLog`` (eager rounds only)
        self.ple_rows2 = self.ple_lane = None
        if self.uses_ple:
            self.ple_rows2 = self.parts.alloc_ple_rows()
            self.ple_lane = PleLaneRing(self.mesh, B)
            phase("ple_tap_mem", mem="L1" if self.ple_lane.tap_mem == ttnn.L1_MEMORY_CONFIG else "DRAM")
            self.parts.ple.lane_hook = self.ple_lane
        self._cm = None  # the commit trace
        self._override = None  # prefill rounds (eager): (lane u tokens, lane B + u tokens | None) for the MTP token row
        self.forced_row = (
            self.parts.alloc_token_row()
        )  # H5b: host-fed draft input row of the traced forced prompt rounds (persistent, allocated before any capture)
        self._forced = False  # the current round runs the 'Bf' stage-B variant
        self._bypass = False  # the current round runs EAGER even if a trace of its stage exists (an eager override round must not replay)
        self.lane_mutation = 0  # mutation sanity: QSA lane positions of user 1 off by this much
        self._write0_pos = None  # positions of the round whose PLE write mask of row 0 is already on the device (``round`` feeds it, ``commit`` consumes it)
        self._init_va()

    paged = None  # ``paged_kv.PagedKV`` (ModelOptions.paged) or None = the static slab; a class default for host-test fakes built with ``__new__``
    pidx = None  # ``paged_idx.PagedIdx`` (ModelOptions.pidx) or None = the static per-lane index slab

    def _wire_paged(self):
        """P1: ONE block table per device (from the DP pair of the device) is allocated here, before any trace capture, and every QSA chain (the 10 trunk layers + the draft layer) holds it; the first ``round`` freezes the wiring
        (``PagedKV.freeze``: nothing may change after a capture)."""
        pg, qsa = self.paged, [layer.mix for layer in [*self.layers, self.draft.layer] if layer.kind == "qsa"]
        if self.pairs is None or self.v2.pd is None:
            raise ValueError("paged KV needs a mesh that spans both QSA pairs (the single-pair feeds are not paged)")
        if pg.h != self.h or any(m.paged is not pg for m in qsa):
            raise ValueError(
                f"paged KV: PagedKV(h={pg.h}) vs the model's pair users {self.h}, or a QSA layer built without it"
            )
        m0 = qsa[0]
        pidx = self.pidx
        if pidx is not None and any(m.chain.pidx is not pidx for m in qsa):
            raise ValueError("paged index: a QSA layer was built without the model's PagedIdx")
        if pidx is not None and len(pidx.pools) == len(qsa):
            pidx.layers = len(
                qsa
            )  # a truncated model (--layers N): the chain count is what was built, 11 only on the full model
        # the scorer's row is padded to whole S1 chunks: the block map covers those columns (masked top-k picks gather in range)
        width = m0.shape.block_rows if pidx is None else paged_idx.s1_width(m0.shape.block_rows)
        fold = (
            paged_kv.fold_enabled()
        )  # P5: the selection kernels read the u32 page table (a fused chain only: sel_pipe or K-split)
        if fold and not all(m.chain.sel_pipe or m.chain.ks for m in qsa):
            raise ValueError(
                f"{paged_kv.FOLD_ENV}=1 needs the fused selection (QWEN4_QSA_FAST=1 or QWEN4_QSA_KSPLIT=1) on every QSA layer"
            )
        BlockMapTable(self.mesh, pg, m0.row0, m0.rpu, width, pd=self.v2.pd, pairs=self.pairs, fold=fold)
        for m in qsa:
            pg.attach(m.chain)
        if pidx is not None:
            paged_idx.IdxTable(self.mesh, pidx, m0.row0, m0.rpu, m0.shape.block_rows, pd=self.v2.pd, pairs=self.pairs)
            for m in qsa:
                pidx.attach(m.chain)
            phase(
                "paged_idx_wired",
                layers=len(qsa),
                pages=pidx.n_pages,
                page_bytes=paged_idx.page_bytes(len(qsa)),
                table_width=pidx.table.width,
                s1_width=width,
            )
        phase("paged_kv_wired", layers=len(qsa), pages=pg.n_pages, pool_users=pg.pool_users, h=pg.h, pairs=pg.pairs)

    def _paged_round_start(self, pre):
        """Paged KV, start of every round: freeze the wiring (the first call), rewrite the device block table in place if a page moved, and drop the worker-built lane tables of an older epoch (the caller rebuilds them inline).
        Returns the prefetch to use."""
        pg = self.paged
        pg.freeze()
        pg.table.refresh()
        if self.pidx is not None:
            self.pidx.freeze()
            self.pidx.refresh()
        if pre is not None and pre.lanes is not None and pre.epoch != pg.snapshot():
            join_feed(pre.lanes, "the stale lane tables")  # no worker may still read the row maps
            pre.lanes = None
        return pre

    def set_expert_log(self, log) -> None:
        self.expert_log = log
        self.draft.moe_hook = None if log is None else log.record

    def set_rope_shifts(self, shifts) -> None:
        """Per-user rope shift ``S = -rope_delta >= 0`` of the batch's image requests (``vision.VisionPrompt.shift``; 0 for a text user); None / all zero = the text path.  The lane tables of the HOST feed
        read their RoPE rows at ``P - S`` (``host_lanes`` / ``LaneTables``); the device-fed verdict advance has no per-user offset, so a generation with a shifted user runs the host path
        (D-329 option B, ``_rope_shift_refusal``).  Call it at lane assignment, before the generation's first round; ``reset_state`` clears it.
        """
        B = self.B
        sh = np.zeros(B, dtype=np.int64) if shifts is None else np.asarray(shifts, dtype=np.int64).reshape(-1)
        if sh.shape != (B,) or (sh < 0).any():
            raise ValueError(f"rope shifts must be {B} non-negative ints, got {np.asarray(shifts).tolist()}")
        if sh.any() and self._va_active and self._va_seeded:
            raise RuntimeError(
                "rope shifts changed while a device-advanced generation is running (the lane tables are device-written)"
            )
        self.rope_shifts = sh.copy() if sh.any() else None
        ls = None if self.rope_shifts is None else lane_shifts(self.rope_shifts, B, self.h, getattr(self, "K", 1) + 1)
        for layer in [*self.layers, self.draft.layer]:
            layer.set_rope_shift(ls)
        self._drop_prefetch()  # worker-built tables carry the old shifts

    def _rope_shift_refusal(self):
        """The reason the verdict advance cannot serve this generation because of an image user (None = no shifted user): P2 reads the rope rows at ``pos_dev`` with no per-user offset."""
        if self.rope_shifts is None:
            return None
        return "rope shift: an image request has S != 0 and the device-fed P2 tables have no per-user rope offset (D-329 option B: host path)"

    def reset_state(self):
        self._drop_prefetch()
        super().reset_state()
        if self.rope_shifts is not None:
            self.set_rope_shifts(None)
        self._pending = False
        self._va_seeded = False  # the device-held next-round feeds belong to the state that was just reset
        self.draft.reset()
        if self.ple_lane is not None:
            self.ple_lane.reset()

    # ---- the round body ---------------------------------------------------------------------------------------------------------------
    def _ple(self, R):
        return ple_two_v2(self.parts.ple, self.ple_lane, self.ple_rows, self.ple_rows2, R, self.v2.shift, self.v2.down)

    def _stage_body(self, st, ctx):
        p = self.parts
        R = p.residual(self.ids4) if st.embed else self.R_buf
        if st.name == "P":
            R = self._ple(R)
        chain = HcChain(
            self.opts.hc_absorb and self.v2_absorb and all(hasattr(l, "hc_read_absorbed") for l in self.layers)
        )  # QWEN4_HC_ABSORB + QWEN4_V2_ABSORB (read once at construction): the write rides on the next read
        for i in st.layers:
            if st.name == "ALL" and st.ple and i in self.cfg.ple_layers:
                R = self._ple(chain.flush(R))
            layer = self.layers[self.layer_ids.index(i)]
            lc = StepCtx(0, 0, 0, i)
            block, coef, R = chain.read(layer, "attn", R)
            partial = layer.mixer_v2(block, lc)
            reduced = yield Seam("allreduce", i, "attn", partial)
            R = chain.write(layer, "attn", reduced, R, coef)
            block, coef, R = chain.read(layer, "mlp", R)
            if self.v2.dead_rows == "moe":
                moe_in = self.v2.fill_dead(block)
                partial = layer.moe(moe_in, lc)
                if moe_in is not block:
                    ttnn.deallocate(moe_in)
            else:
                partial = layer.moe(block, lc)
            if self.expert_log is not None:
                self.expert_log.record(i, layer)
            reduced = yield Seam("allreduce", i, "mlp", partial)
            R = chain.write(layer, "mlp", reduced, R, coef)
        R = chain.flush(R)
        if st.head:
            self.R_head = R
            logits = p.head_logits(R)
            cand = p.tail(logits)
            gathered = yield Seam("candidate_gather", -1, "", cand)
            self._cand = gathered
            if not p.can_resolve(gathered):
                raise RuntimeError(
                    "the MTP round needs the resolved token row (ring, or SliceGatherHooks in slice mode)"
                )
            p.resolve(gathered, into=self.token_row)
            if self._override is not None:  # eager prefill round: the draft sees the TRUE next tokens
                lane0, lane1 = self._override
                row = p.read_tokens(self.token_row, gathered, self.chip).clone()
                row[: self.B] = lane0
                if lane1 is not None:
                    row[self.B : 2 * self.B] = lane1
                p.upload_token_row(row, self.token_row)
            draft_in = self.forced_row if st.name == "Bf" else self.token_row
            yield from self.draft.body(R, draft_in, ctx, rows2=True, v2=True)
            return
        p.copy_into(R, self.R_buf)

    # ---- host feeds -------------------------------------------------------------------------------------------------------------------
    def _lane_pos_list(self, pos):
        lp = lane_positions(pos, self.B, self.h)
        if self.lane_mutation:
            lp[lane_row(0, 1, 0)] += self.lane_mutation
            lp[lane_row(0, 1, 1)] += self.lane_mutation
        return lp

    def _feed_positions(self, pos, prepared=None):
        """``prepared`` = ``_prep_lanes`` of the same positions (a worker built the host tables); else every layer builds inline."""
        lp = self._lane_pos_list(pos)
        pd, pairs = self.v2.pd, self.feed_pairs or self.pairs
        for i, layer in enumerate([*self.layers, self.draft.layer]):
            if prepared is None:
                layer.set_lane_pos(lp, pd, pairs)
            else:
                layer.set_lane_pos(lp, pd, pairs, hosts=prepared[i])

    def _prep_lanes(self, pos):
        """Worker job: the host half of ``_feed_positions`` (no ttnn call)."""
        lp = self._lane_pos_list(pos)
        pd, pairs = self.v2.pd, self.feed_pairs or self.pairs
        return [layer.lane_pos_hosts(lp, pd, pairs) for layer in [*self.layers, self.draft.layer]]

    @staticmethod
    def _ple_lookup(host, toks: np.ndarray, contexts: np.ndarray):
        """Worker job: n-gram ids + pread gather of the round's rows (``contexts`` is a private copy)."""
        return host.table.lookup_tokens_lanes(toks, contexts)

    def _feed_ple_round(self, x: torch.Tensor, d: torch.Tensor, looked=None) -> np.ndarray:
        """As ``MtpModel._feed_ple_round``: host rows of the x tokens (lane u) and the d tokens (lane u of the second call); returns the contexts after 0 / 1 / 2 tokens.
        ``looked`` = the ``_ple_lookup`` result of a worker (same tokens, same contexts)."""
        host, n = self.parts.ple_host, x.numel()
        if looked is None:
            toks = torch.stack([x, d], dim=1).numpy().astype(np.int64)
            looked = host.table.lookup_tokens_lanes(toks, host.contexts[:n])
        rows, ctx_after = looked
        for r, buf in enumerate((self.ple_rows, self.ple_rows2)):
            st = torch.zeros(self.opts.users, rows.shape[2], dtype=torch.int16)
            st[:n] = torch.from_numpy(np.ascontiguousarray(rows[:, r]))
            self.parts.upload_ple_rows(st.view(torch.bfloat16), buf)
        return ctx_after

    def _run_stage(self, st, ctx):
        if st.head and self._forced:
            if st.name != "B":
                raise NotImplementedError("traced forced rounds need the split A | P | B traces")
            st = replace(st, name="Bf")  # own trace variant (key ('Bf', ..)): the draft reads ``forced_row``
        if self._bypass:  # an eager override round: a captured trace of this stage would ignore the override
            self._drive(self._stage_body(st, ctx))
            self.stats["eager"] += 1
            return st.key(ctx), False
        return super()._run_stage(st, ctx)

    def _feed_forced(self, lane0: torch.Tensor, lane1: torch.Tensor):
        """Host-fed draft input row of a forced round: lanes 0..B-1 = x_{t+1} of every user, lanes B..2B-1 = x_{t+2} (in place, before the replay)."""
        row = torch.zeros(self.opts.users, dtype=torch.int64)
        row[: self.B], row[self.B : 2 * self.B] = lane0, lane1
        self.parts.upload_token_row(row, self.forced_row)

    def _feed_key(self, x, d, pos) -> tuple:
        n = len(x)
        ctx = self.parts.ple_host.contexts[:n].tobytes() if self.uses_ple else b""
        key = (np.asarray(x).tobytes(), np.asarray(d).tobytes(), np.asarray(pos, dtype=np.int64).tobytes(), ctx)
        return key if self.rope_shifts is None else key + (self.rope_shifts.tobytes(),)

    def prefetch_feeds(self, x: torch.Tensor, d: torch.Tensor, pos) -> None:
        """``QWEN4_V2_FEED_THREAD`` c2 / c3: start the worker jobs of the NEXT round ``round(x, d, pos)``.  Call it right after ``commit`` returned (the worker never runs while the commit
        trace is launched) and after the PLE contexts of that round are set; ``round`` joins the jobs and checks it is the round they were built for.
        """
        lv = feed_levels()
        if not lv & {"c2", "c3"}:
            return
        if self._prefetch is not None:
            raise RuntimeError("MtpV2Model.prefetch_feeds: the previous prefetch was not consumed")
        x, d, pos = torch.as_tensor(x).clone(), torch.as_tensor(d).clone(), np.asarray(pos, dtype=np.int64).copy()
        self._worker = self._worker or FeedWorker()
        w, pre = self._worker, FeedPrefetch(
            self._feed_key(x, d, pos), epoch=None if self.paged is None else self.paged.snapshot()
        )
        dev_tables = (
            self._va_active and self._va_seeded and self.va_level >= 2
        )  # P2 of the commit just launched writes the lane tables and the PLE masks: nothing to prefetch for them
        if "c3" in lv and not dev_tables:
            pre.lanes = w.submit(self._prep_lanes, pos)
        if "c2" in lv and self.uses_ple:
            host = self.parts.ple_host
            toks = torch.stack([x, d], dim=1).numpy().astype(np.int64)
            pre.ple = w.submit(self._ple_lookup, host, toks, host.contexts[: len(x)].copy())
        if "c3" in lv and self.uses_ple and not dev_tables:
            pre.taps = w.submit(lambda p: (self.ple_lane.tap_hosts(p), self.ple_lane.write0_host(p)), pos)
        self._prefetch = pre

    def _take_prefetch(self, x, d, pos):
        pre, self._prefetch = self._prefetch, None
        if pre is not None and pre.key != self._feed_key(x, d, pos):
            raise RuntimeError(
                "MtpV2Model.round: the prefetched feeds were built for another round (tokens, positions or PLE contexts differ)"
            )
        return pre

    def _drop_prefetch(self) -> None:
        """Forget the pending prefetch (the round it was for will not run); its jobs finish first so no worker touches the PLE table after this returns."""
        pre, self._prefetch = self._prefetch, None
        if pre is not None:
            concurrent.futures.wait(pre.futures(), timeout=FEED_JOIN_TIMEOUT_S)

    def _ph(self, name: str, t0: float) -> float:
        t1 = time.perf_counter()
        if self.phase_s is not None:
            self.phase_s.setdefault(name, []).append(t1 - t0)
        return t1

    def round(self, x: torch.Tensor, d: torch.Tensor, pos, forced=None, eager: bool = False):
        """One verify round: x [B] current tokens, d [B] drafts, pos [B] the position of every user's x.  Nothing is committed yet (``commit`` next).  Returns
        ``(RoundOut, ctx_after)``.  ``forced = (lane0, lane1)``: traced forced prompt round (the ``Bf`` variant, the draft reads these host tokens); ``eager``: run the
        stages eagerly even when traces exist (the override rounds of ``generate_mtp(prefill="forced_traced")``)."""
        t0 = time.perf_counter()
        if getattr(self, "stats", {}).get("steps", 3) < 3:  # (host tests build the model with __new__)
            phase("round_start", n=self.stats["steps"])
        if (
            self._pending
        ):  # audit 3 (Q8): exactly one commit per round, enforced here because a replayed trace never runs Python
            raise RuntimeError(
                "MtpV2Model.round: the previous round was not committed (one commit per round, in order)"
            )
        n, users, B = x.numel(), self.opts.users, self.B
        if n != B:
            raise ValueError(f"V2 rounds need all {B} users, got {n}")
        pos = np.asarray(pos, dtype=np.int64)
        if int(pos.max()) + 2 > self.opts.context:
            raise ValueError(f"position {int(pos.max())} + 2 exceeds the context {self.opts.context}")
        pre = self._take_prefetch(x, d, pos)
        if self.paged is not None:
            pre = self._paged_round_start(pre)
        tp = time.perf_counter()
        dev_fed = (
            self._va_active and self._va_seeded
        )  # the last commit was a device-advancing one: ids4 (and at level 2 the lane tables / PLE masks) are on the device
        dev_tables = dev_fed and self.va_level >= 2
        if dev_fed:
            if self.lane_mutation or self.feed_pairs is not None:
                raise RuntimeError("QWEN4_VERDICT_ADVANCE: a mutation-sanity knob was set after the loop was seeded")
        else:
            if self._va_active and not self._va_warmed:
                # dry P1 (audit va_audit_1 10.2): the program-cache entry and its DRAM kernel-binary buffer must exist before the first capture (D-177 class); its
                # writes (ids4, pos_dev, flags, PLE write mask 1) are overwritten by ``upload_ids`` / ``seed`` below and by the commit's own P1
                self.va_p1.run()
            ids = torch.zeros(users, dtype=torch.int64)
            ids[:n], ids[B : B + n] = x, d
            self.parts.upload_ids(ids, self.ids4)
            if (
                self._va_active
            ):  # the SEED: pos_dev <- the positions of this round (the commit trace's P1 advances it from here)
                self.va_p1.seed(pos)
        self._va_pos_expect = pos[:B].copy() if self._va_active else None
        tp = self._ph("ids", tp)
        if dev_tables:
            pass  # P2 of the previous commit wrote the 8 lane tables
        elif pre is None or pre.lanes is None:
            self._feed_positions(pos)
        else:
            self._feed_positions(pos, join_feed(pre.lanes, "the lane tables"))
        tp = self._ph("lane_pos", tp)
        if self._va_active and not dev_fed and self.va_level >= 2:
            self._va_prepare_p2()  # after the first host feed created the step-input tensors
            if not self._va_warmed:
                # dry P2 on the real tensors (pos_dev = this round's positions, just seeded): the 8 tables get the bytes the host just fed, the 7 PLE masks are re-fed below
                self.va_p2.run()
        if self._va_active and not dev_fed:
            self._va_warmed = True
        ctx_after = None
        if self.uses_ple:
            if pre is None or pre.ple is None:
                ctx_after = self._feed_ple_round(x, d)
            else:
                ctx_after = self._feed_ple_round(x, d, join_feed(pre.ple, "the PLE rows"))
            tp = self._ph("ple_rows", tp)
            if dev_tables:
                self._write0_pos = None  # write0 and the 6 tap masks: P2 of the previous commit
            elif pre is None or pre.taps is None:
                self.ple_lane.set_taps(pos)
                self.ple_lane.set_write0(pos)
                self._write0_pos = pos.copy()
            else:
                taps, write0 = join_feed(pre.taps, "the PLE masks")
                self.ple_lane.set_taps(pos, taps)
                self.ple_lane.set_write0(pos, write0)
                self._write0_pos = pos.copy()
            tp = self._ph("ple_taps", tp)
        ctx = StepCtx(0, 0, 0)  # no variant depends on a position
        if forced is not None:
            self._feed_forced(*forced)
        self._forced, self._bypass = forced is not None, eager
        try:
            flags = [self._run_stage(st, ctx)[1] for st in self.stages]
        finally:
            self._forced = self._bypass = False
        tp = self._ph("stages_launch", tp)
        self._addr_checked = False
        if (
            self.committer is not None and "c1" in feed_levels()
        ):  # the host idles until the verdict: the ~210 address reads of the GDN commit run now (counted in read_wait)
            self.committer.check_addresses()
            self._addr_checked = True
        y, dd = self._read_verdict_rows()
        self._ph("read_wait", tp)
        self.stats["steps"] += 1
        self._pending = True
        if self.stats["steps"] <= 3:
            phase("round_done", n=self.stats["steps"] - 1, wall_ms=round((time.perf_counter() - t0) * 1e3, 1))
        return RoundOut(y[:B], y[B : 2 * B], dd[:B], dd[B : 2 * B], time.perf_counter() - t0, all(flags)), ctx_after

    def _read_verdict_rows(self):
        """The round's verdict + draft rows on the host: every device's copy compared (``ChipMismatch``), or device 0's only on the ``QWEN4_V2_READ0`` rounds in between."""
        y = None
        if (
            self.check_chips and not self._full_check_round()
        ):  # QWEN4_V2_READ0: device 0's rows only, the 4-device identity check runs every N-th round
            try:
                y, dd = self.parts.read_dev0_finish(self.parts.read_dev0_async((self.token_row, self.draft.draft_row)))
            except (
                Exception
            ) as e:  # noqa: BLE001 - an API problem must not cost the round: back to the full check for good
                self.read0, y = 0, None
                logger.warning("QWEN4_V2_READ0: device-0 read unavailable (%s: %s): full reads", type(e).__name__, e)
        if y is None:
            pending = None
            extra = (
                (self.va_p1.pos_dev,) if self._va_pos_expect is not None else ()
            )  # VA: pos_dev joins the identity check (A5)
            if (
                self.check_chips and self.async_read
            ):  # the D2H of both rows queues behind the stage launches: one wake-up instead of two blocking reads
                try:
                    pending = self.parts.read_all_async((self.token_row, self.draft.draft_row, *extra))
                except (
                    Exception
                ) as e:  # noqa: BLE001 - an API problem must not cost the round: fall back to the blocking reads for good
                    self.async_read = False
                    logger.warning("async verdict read unavailable (%s: %s): blocking reads", type(e).__name__, e)
            if self.check_chips:
                y, dd = self._read_rows_checked(pending, with_pos=bool(extra))
            else:
                y = self.parts.read_tokens(self.token_row, self._cand, self.chip)
                dd = self.draft.read_rows(self.chip)
        return y, self.draft.ids_of(dd)  # K5: a pruned draft head resolves PRUNED rows (identity without QWEN4_K5_SET)

    read0 = (
        0  # QWEN4_V2_READ0 cadence N (0 = off); a class default: the Vk subclass and host-test fakes never run __init__
    )

    def _full_check_round(self) -> bool:
        """True when this round reads (and compares) the rows of every device: always without ``QWEN4_V2_READ0``, else rounds 0..2 and every N-th."""
        steps = self.stats["steps"]
        return not self.read0 or steps < 3 or steps % self.read0 == 0

    def final_chip_check(self):
        """One full identity check of the last verdict / draft rows (``QWEN4_V2_READ0``: the rounds in between read device 0 only); the rows survive the commit."""
        if getattr(self, "check_chips", False) and self.read0:  # (host tests drive generate_mtp on fakes)
            self._read_rows_checked(None)

    def _read_rows_checked(self, pending=None, with_pos=False):
        """The verdict (``token_row``) and draft (``draft_row``) rows of every device: they come from the gathered head, so all devices must hold the same ids, else
        the host's accept flags (read from device 0) would not describe the other devices' state.  Fails loudly.  ``pending`` = ``parts.read_all_async`` of both rows.
        """
        out = []
        rows = (("verdict", self.token_row), ("draft", self.draft.draft_row))
        got = self.parts.read_all_finish(pending) if pending is not None else None
        for i, (name, row) in enumerate(rows):
            a = got[i] if got is not None else self.parts.read_tokens_all(row)  # [devices, users]
            bad = (a != a[0]).any(dim=1).nonzero().flatten().tolist()
            if bad:
                raise ChipMismatch(
                    f"{name} row differs on device(s) {bad} vs device 0 (round {self.stats['steps']}): "
                    f"d0 {a[0][: 2 * self.B].tolist()} vs {[a[d][: 2 * self.B].tolist() for d in bad]}"
                )
            out.append(a[0])
        if with_pos:  # VA: ``pos_dev`` of every device == the host's positions of this round, overflow word 0
            a = got[2] if got is not None else self.parts.read_tokens_all(self.va_p1.pos_dev)
            bad = (a != a[0]).any(dim=1).nonzero().flatten().tolist()
            if bad:
                raise ChipMismatch(f"pos_dev differs on device(s) {bad} vs device 0 (round {self.stats['steps']})")
            want = torch.as_tensor(self._va_pos_expect, dtype=torch.int64)
            if not torch.equal(a[0][: self.B], want) or int(a[0][31]) != 0:
                raise va_mod.VerdictAdvanceMismatch(
                    f"pos_dev {a[0][: self.B].tolist()} (overflow word {int(a[0][31])}) != the host positions {want.tolist()} (round {self.stats['steps']})"
                )
        y, dd = out
        return y, dd

    # ---- commit ---------------------------------------------------------------------------------------------------------------------------
    def _commit_body(self):
        if self.committer is not None:
            self.committer.run()
        else:
            for layer in self.layers:
                layer.commit_v2()
        if self.ple_lane is not None:
            self.ple_lane.commit()

    def commit(self, pos, acc, advance=False):
        """Per-lane commit of the round just run: ``acc`` [B] bool (advanced 2), ``pos`` [B] = the round's positions.  One trace once traces are on.
        Exactly once per round (audit 3, Q8): a second commit would roll the ring roles / flip ``sel`` again.
        ``advance`` (``generate_mtp`` under ``QWEN4_VERDICT_ADVANCE``): the DEVICE derives acc / ids / positions (and at level 2 the masks and lane tables of the next round) from its own verdict rows in the
        commit trace; the host uploads nothing (``acc`` / ``pos`` are only the host mirror)."""
        tp = time.perf_counter()
        if not self._pending:
            raise RuntimeError("MtpV2Model.commit: no uncommitted round (a commit is not idempotent)")
        self._pending = False
        if advance:
            self._commit_va(pos, acc, tp)
            return
        self._va_seeded = False  # a host-committed round: the device does not hold the next round's feeds
        steps = getattr(self, "stats", {}).get("steps", 0)  # (host tests build the model with __new__)
        if steps <= 3:
            phase("commit_start", n=steps - 1, committer=self.committer is not None)
        if self.committer is None:
            self.v2.set_accept(np.asarray(acc))
        else:
            if self.v2.mutate_ring:
                raise ValueError("the ring mutation sanity needs the per-layer commit (unset QWEN4_GDN_COMMIT)")
            if self._addr_checked:  # checked in this round's verdict wait (c1)
                self.committer.set_accept(acc, check=False)
            else:
                self.committer.set_accept(acc)
            self._addr_checked = False
            if steps <= 3:
                phase("commit_accept_uploaded", n=steps - 1)
        if self.ple_lane is not None:
            if self._write0_pos is None or not np.array_equal(
                self._write0_pos, np.asarray(pos)
            ):  # the round of these positions did not feed it
                self.ple_lane.set_write0(pos)
            self.ple_lane.set_write1(pos, acc)
            self._write0_pos = None
        tp = self._ph("accept_masks", tp)
        if self.opts.use_trace and self.driver is not None:
            if self._cm is None:
                phase("commit_eager_start")
                self._commit_body()  # eager (compile), a real commit
                self.driver.sync()
                phase("commit_eager_done")
                self._cm, _ = self.driver.capture(self._commit_body)  # records only
                phase("commit_captured")
            else:
                self.driver.replay(self._cm, blocking=False)
                self._ph("commit_launch", tp)
        else:
            self._commit_body()

    # ---- device-side verdict advance (QWEN4_VERDICT_ADVANCE, fused/verdict_advance) -------------------------------------------------------------------------
    def va_refusals(self) -> list:
        """Why the verdict advance cannot run on this model (empty = it can): every mode whose host feed the device programs do not reproduce bit for bit."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag

        why = []
        if getattr(self.opts, "mtp_k", 1) != 1:
            why.append(f"MTP k = {self.opts.mtp_k} (k = 1 only)")
        if self.committer is None:
            why.append("QWEN4_GDN_COMMIT is off (the accept flags live in the GDN commit table)")
        elif self.committer.rows != self.B:
            why.append(f"the GDN commit has {self.committer.rows} lanes, the round {self.B} users")
        if getattr(self.draft, "prune", None) is not None:
            why.append("K5 pruned draft head (QWEN4_K5_SET): the draft row is not in token ids")
        if qsa_flag.one_index_on():
            why.append("K1 (QWEN4_QSA_ONE_INDEX=1)")
        if self.lane_mutation or self.feed_pairs is not None or self.v2.mutate_ring:
            why.append("a mutation-sanity knob is set (lane_mutation / feed_pairs / mutate_ring)")
        if not 1 <= self.B <= 16:
            why.append(f"B = {self.B} (1..16)")
        if self._rope_shift_refusal():
            why.append(self._rope_shift_refusal())
        if self.va_level >= 2:
            if self.pairs is None or self.v2.pd is None:
                why.append("S2 needs the 1x4 ring with per-device QSA pairs")
            if not self.uses_ple or self.ple_lane is None:
                why.append("S2 needs the PLE lane ring")
        return why

    def _va_refuse(self, why) -> None:
        msg = f"QWEN4_VERDICT_ADVANCE={self.va_level} refused: " + "; ".join(why)
        if va_mod.strict():
            raise ValueError(msg)
        logger.warning("%s (host path)", msg)
        phase("va_refused", reasons=list(why))
        self.va_level, self.va_refusal, self.va_p1, self.va_p2 = 0, tuple(why), None, None

    def _init_va(self) -> None:
        self.va_level = va_mod.level()
        self.va_p1 = self.va_p2 = None
        self.va_refusal = ()
        self._va_active = self._va_seeded = False
        if not self.va_level:
            return
        why = self.va_refusals()
        if not why and self.va_level >= 2:
            why = self._va_p2_setup()
        if why:
            self._va_refuse(why)
            return
        self.va_p1 = va_mod.AdvanceP1(
            self.mesh, self.B, self.committer.rows, self.opts.context, self.token_row, self.draft.draft_row, self.ids4,
            self.committer.table, self.ple_lane.write_masks[1] if self.ple_lane is not None else None,
        )  # fmt: skip
        phase("va_init", level=self.va_level, p1_l1_bytes=va_mod.l1_bytes())

    def _va_p2_setup(self) -> list:
        """Level 2: the structural conditions P2 needs on the built model (empty list = ok), then the persistent device inputs of P2 (rope tables, the per-device pair row), allocated HERE, before any trace capture."""
        why = []
        if type(self.ple_lane) is not PleLaneRing or self.ple_lane.slot_offset:
            why.append("S2 needs the plain PleLaneRing without the slot_offset mutation")
        if self.B % 2 or self.B != 2 * self.h:
            why.append(f"S2 needs an even B split evenly over the 2 pairs (B = {self.B}, users per pair {self.h})")
        qsa = [l for l in [*self.layers, self.draft.layer] if getattr(l, "kind", None) == "qsa"]
        owners = [l for l in qsa if l.owns_inputs]
        if len(owners) != 1 or any(l.mix.chain.inp is not owners[0].mix.chain.inp for l in qsa):
            why.append("S2 needs ONE shared step-input dict of the QSA layers (share_qsa_inputs)")
        if why:
            return why
        owner = owners[0]
        chain, rpu = owner.mix.chain, owner.mix.rpu
        names = host_feed.used_inputs(chain)
        if names is None or set(names) != set(va_mod.P2_NAMES):
            why.append(f"the QSA chain reads {None if names is None else sorted(names)}, not the 8 tables of P2")
        if rpu != 2 or owner.mix.live * rpu != self.h * 2 or owner.mix.perm_in is None:
            why.append(f"S2 needs the canonical-rows lanes chain with 2 rows per user and {self.h} live users per pair")
        if chain.s.sel_width != chain.s.ratio * chain.s.topk + 64:
            why.append(
                f"selection width {chain.s.sel_width} != the K = 1 table width {chain.s.ratio * chain.s.topk + 64}"
            )
        if chain.ks is not None and chain.ks.lanes != self.h * 2:
            why.append("the K-split chain has dead pool lanes")
        if why:
            return why
        self._va_owner = owner
        self.va_rope = (va_mod.upload_rope(self.mesh, owner.cos), va_mod.upload_rope(self.mesh, owner.sin))
        self.va_cfg = va_mod.upload_cfg(self.mesh, self.pairs, self.v2.pd)
        return []

    def _va_masks(self) -> list:
        """The 7 PLE masks P2 writes: write mask 0, then the tap masks (c, j) = (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)."""
        r = self.ple_lane
        return [r.write_masks[0]] + [r.tap_masks[c][j] for c in range(2) for j in range(3)]

    def _va_prepare_p2(self) -> None:
        """Level 2: build P2 once, after the first host feed created the step-input tensors it writes (idempotent; the P2 persistent inputs were allocated at build)."""
        if self.va_p2 is not None or self.va_level < 2:
            return
        owner = self._va_owner
        chain, rpu = owner.mix.chain, owner.mix.rpu
        s = chain.s
        if s.rm.paged:  # tables.cpp builds fill / mt_row on device as user * ctx + pos: no page-table path yet
            raise ValueError(
                f"{va_mod.ENV}=2 builds the QSA lane tables on device with static user * ctx rows; paged KV needs {va_mod.ENV} 0 or 1"
            )
        self.va_p2 = va_mod.TablesP2(
            self.mesh, B=self.B, h=self.h, rpu=rpu, pool_lanes=s.users * rpu, ratio=s.ratio, topk=s.topk, ctx=s.ctx, pos_dev=self.va_p1.pos_dev,
            cfg=self.va_cfg, masks=self._va_masks(), inp=chain.inp, rope=self.va_rope, ks=chain.ks,
        )  # fmt: skip
        phase(
            "va_p2_built",
            jobs=self.va_p2.n_jobs,
            cores=self.va_p2.cores,
            l1_bytes=va_mod.p2_l1_bytes(),
            ks=chain.ks is not None,
        )

    def _commit_body_va(self):
        """The device-advancing commit trace: P1 (flags, next ids4 / pos_dev, write mask 1) | GDN commit | PLE ring commit | P2 (level 2: masks + lane tables of the next round)."""
        self.va_p1.run()
        self.committer.run()
        if self.ple_lane is not None:
            self.ple_lane.commit()
        if self.va_p2 is not None:
            self.va_p2.run()

    def _commit_va(self, pos, acc, tp) -> None:
        if not (self._va_active and self.va_p1 is not None):
            raise RuntimeError("MtpV2Model.commit(advance=True) outside a QWEN4_VERDICT_ADVANCE generation")
        if self._addr_checked:  # checked in this round's verdict wait (c1)
            self._addr_checked = False
        else:
            self.committer.check_addresses()  # audit M2: every round, as ``set_accept`` does on the host path
        self.committer._host[: self.committer.rows] = (np.asarray(acc) != 0).astype(
            np.int32
        )  # the host mirror of the table words (the device wrote them)
        self._write0_pos = None
        tp = self._ph("accept_masks", tp)  # nothing is built or uploaded: ~0
        if self.opts.use_trace and self.driver is not None:
            if self._cm_va is None:
                phase("commit_va_eager_start")
                self._commit_body_va()  # eager (compile), a real commit
                self.driver.sync()
                phase("commit_va_eager_done")
                self._cm_va, _ = self.driver.capture(self._commit_body_va)  # records only
                phase("commit_va_captured")
            else:
                self.driver.replay(self._cm_va, blocking=False)
                self._ph("commit_launch", tp)
        else:
            self._commit_body_va()
        self._va_seeded = True

    def _va_check(self, pos, acc, nx, nd, npos) -> None:
        """``QWEN4_VERDICT_ADVANCE_CHECK=1``: after the commit, every device-written buffer of every device == the bytes the host path would have uploaded for the next round (``VerdictAdvanceMismatch``).
        Slow (a device sync + readbacks every round): the silicon CHECK cell, never a timing cell."""
        if self.driver is not None:
            self.driver.sync()
        B, bad = self.B, []
        n = lambda t: self.parts.read_all(t)  # noqa: E731  [devices, *shape]
        want_ids = torch.from_numpy(va_mod.host_ids_row(nx, nd, B).astype(np.int64))
        for dev, a in enumerate(n(self.ids4).to(torch.int64) & 0xFFFFFFFF):
            if not torch.equal(a.reshape(4, -1), want_ids.reshape(1, -1).expand(4, -1)):
                bad.append(f"ids4 dev {dev}")
        want_pos = torch.zeros(32, dtype=torch.int64)
        want_pos[:B] = torch.as_tensor(np.asarray(npos), dtype=torch.int64)
        for dev, a in enumerate(n(self.va_p1.pos_dev).to(torch.int64) & 0xFFFFFFFF):
            if not torch.equal(a.reshape(32), want_pos):
                bad.append(f"pos_dev dev {dev}")
        want_flags = torch.zeros(va_mod.FLAG_WORDS, dtype=torch.int64)
        want_flags[:B] = torch.as_tensor((np.asarray(acc) != 0).astype(np.int64))
        for dev, a in enumerate(n(self.committer.table).to(torch.int64) & 0xFFFFFFFF):
            if not torch.equal(a.reshape(-1)[: va_mod.FLAG_WORDS], want_flags):
                bad.append(f"commit flags dev {dev}")
        if self.ple_lane is not None:
            want = self.ple_lane._onehot([int(p) + 1 if a else None for p, a in zip(pos, acc)]).bfloat16()
            for dev, a in enumerate(n(self.ple_lane.write_masks[1])):
                if not torch.equal(a.reshape(want.shape).view(torch.int16), want.view(torch.int16)):
                    bad.append(f"PLE write mask 1 dev {dev}")
        if self.va_p2 is not None:
            bad += self.va_p2.check(self, npos)
        if bad:
            raise va_mod.VerdictAdvanceMismatch(
                f"round {self.stats['steps']}: the device-written feeds differ from the host build: {bad}"
            )

    def round_us(self, reps: int = 20, windows: int = 5, with_min: bool = False):
        """Replay-only microseconds of (the stage traces back to back, the commit trace); both must have been captured.  Median over the windows; ``with_min`` appends the two minima."""

        def timed(fn):
            wins = []
            for _ in range(windows):
                self.driver.sync()
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                self.driver.sync()
                wins.append((time.perf_counter() - t0) / reps * 1e6)
            wins.sort()
            return wins[len(wins) // 2], wins[0]

        handles = [self._traces[st.key(StepCtx(0, 0, 0))][0] for st in self.stages]
        rnd, rnd_min = timed(lambda: [self.driver.replay(h, blocking=False) for h in handles])
        cm = (
            self._cm_va if self._cm_va is not None else self._cm
        )  # VA: the loop's commit trace (replays advance pos_dev: timing only)
        com, com_min = timed(lambda: self.driver.replay(cm, blocking=False))
        return (rnd, com, rnd_min, com_min) if with_min else (rnd, com)

    def close(self):
        self._drop_prefetch()
        if self._worker is not None:
            self._worker.close()
            self._worker = None
        if self._cm is not None:
            self.driver.release(self._cm)
            self._cm = None
        if self._cm_va is not None:
            self.driver.release(self._cm_va)
            self._cm_va = None
        for handle, _ in self._traces.values():
            self.driver.release(handle)
        self._traces.clear()
        super().close()

    # ---- prefill + rounds -----------------------------------------------------------------------------------------------------------------
    def feed_prompts(self, prompts, *, prefill: str = "eager"):
        """The prompt feed of ``generate_mtp``: ``reset_state`` + forced-accept rounds over the position pairs (one forced-reject round for an odd tail) of B prompts of ONE length.
        Returns ``(x [B], d [B], pos [B] int64, prefill_s)``: the first round's current tokens / drafts and the users' positions.  (WP0b: the V2 oracle state of an SP4 hand-off check.)
        """
        B, host = self.B, (self.parts.ple_host if self.uses_ple else None)
        if len(prompts) != B or len({len(p) for p in prompts}) != 1:
            raise ValueError(f"{B} prompts of one length")
        P = len(prompts[0])
        if prefill not in ("eager", "forced_traced", "eager_bypass"):
            raise ValueError(f"prefill must be 'eager' | 'forced_traced' | 'eager_bypass', got {prefill!r}")
        tp = time.perf_counter()
        traced = self.opts.use_trace
        fast = prefill == "forced_traced" and bool(
            traced
        )  # H5b: the forced pair rounds replay the 'Bf' variant (the legacy eager prefill is unchanged)
        if not fast:
            self.opts.use_trace = False  # prefill is eager (the token-row override)
        try:
            self.reset_state()
            pr = torch.as_tensor(prompts, dtype=torch.int64)
            pos = np.zeros(B, dtype=np.int64)
            t = 0
            ones, zeros = np.ones(B, dtype=bool), np.zeros(B, dtype=bool)
            while t + 1 < P:  # forced-accept rounds over the pairs (t, t + 1)
                nxt2 = pr[:, t + 2] if t + 2 < P else None
                if fast and nxt2 is not None:  # traced forced round: no mid-stage read, the draft's tokens are host-fed
                    ro, ctx_after = self.round(pr[:, t].clone(), pr[:, t + 1].clone(), pos, forced=(pr[:, t + 1], nxt2))
                else:  # eager override round (the d row's draft needs the model's own verdict when there is no t + 2)
                    self._override = (pr[:, t + 1], nxt2)
                    ro, ctx_after = (
                        self.round(pr[:, t].clone(), pr[:, t + 1].clone(), pos, eager=True)
                        if fast or prefill == "eager_bypass"
                        else self.round(pr[:, t].clone(), pr[:, t + 1].clone(), pos)
                    )
                self.commit(pos, ones)
                if host is not None:
                    host.contexts[:B] = ctx_after[:, 2]
                pos += 2
                t += 2
            self._override = None
            if t < P:  # odd tail: one position, forced reject
                ro, ctx_after = self.round(pr[:, t].clone(), torch.zeros(B, dtype=torch.int64), pos)
                self.commit(pos, zeros)
                if host is not None:
                    host.contexts[:B] = ctx_after[:, 1]
                pos += 1
                x, d = ro.y0.clone(), ro.d0.clone()
            else:
                x, d = ro.y1.clone(), ro.d1.clone()
        finally:
            self.opts.use_trace = traced
        return x, d, pos, time.perf_counter() - tp

    def generate_mtp(
        self, prompts, new_tokens: int, *, draft_hook=None, on_round=None, prefill: str = "eager", prefilled=None
    ) -> V2Result:
        """Greedy decode of B equal-length prompts with per-user advance.  ``draft_hook(round, emitted, d) -> d`` replaces the drafts (tests: an independent random
        accept / reject per user and round).  The emitted ids equal the plain greedy ids of the same build (the gate G1').
        ``prefilled`` (``prefill.entry.Prefilled`` of ``prefill_batch``: the state is filled, x / d / pos given; the prompts may differ in length) replaces ``feed_prompts``.
        """
        B, host = self.B, (self.parts.ple_host if self.uses_ple else None)
        if len(prompts) != B or (prefilled is None and len({len(p) for p in prompts}) != 1):
            raise ValueError(f"{B} prompts of one length")
        if max(len(p) for p in prompts) + new_tokens + 2 > self.opts.context:
            raise ValueError("context too small")
        if (
            getattr(prefilled, "rope_shift", None) is not None
        ):  # image users of the batch (``prefill_batch(vision=)``; its ``reset_state`` cleared the previous batch's shifts)
            self.set_rope_shifts(prefilled.rope_shift)
        if prefilled is not None:
            x, d, pos, prefill_s = (
                prefilled.x.clone(),
                prefilled.d.clone(),
                np.array(prefilled.pos, dtype=np.int64),
                prefilled.prefill_s,
            )
        else:
            x, d, pos, prefill_s = self.feed_prompts(prompts, prefill=prefill)
        emitted = [[int(x[u])] for u in range(B)]
        tr = time.perf_counter()
        rounds = []
        glue4 = "c4" in feed_levels()  # QWEN4_V2_FEED_THREAD c4: one tolist per row instead of 4 tensor reads per user
        more = lambda: min(len(e) for e in emitted) < new_tokens  # noqa: E731
        use_va = self.va_level > 0 and self.va_p1 is not None
        if use_va and draft_hook is not None:  # the hook replaces d with a value the device cannot know: the host path
            if va_mod.strict():
                raise ValueError("QWEN4_VERDICT_ADVANCE with a draft_hook (the hook's drafts are host values)")
            logger.warning("QWEN4_VERDICT_ADVANCE: draft_hook given, this generation runs the host path")
            use_va = False
        if (
            use_va and self._rope_shift_refusal()
        ):  # an image user: the device-fed P2 has no per-user rope offset (D-329 option B)
            if va_mod.strict():
                raise ValueError("QWEN4_VERDICT_ADVANCE: " + self._rope_shift_refusal())
            logger.warning("QWEN4_VERDICT_ADVANCE: %s; this generation runs the host path", self._rope_shift_refusal())
            use_va = False
        self._va_active, self._va_seeded = use_va, False  # the first round of the generation is host-fed (the seed)
        try:
            return self._generate_loop(
                B,
                host,
                x,
                d,
                pos,
                emitted,
                rounds,
                glue4,
                more,
                tr,
                prefill_s,
                new_tokens,
                draft_hook,
                on_round,
                use_va,
            )
        finally:
            self._va_active = self._va_seeded = False
            self._va_pos_expect = None

    def _generate_loop(
        self, B, host, x, d, pos, emitted, rounds, glue4, more, tr, prefill_s, new_tokens, draft_hook, on_round, use_va
    ):
        if (
            draft_hook is not None and more()
        ):  # (the hook runs once per round that runs, at the end of the previous round: the prefetch needs the final d)
            d = draft_hook(0, emitted, d)
        check = use_va and va_mod.check_enabled()
        while more():
            ro, ctx_after = self.round(x, d, pos)
            acc = (ro.y0 == d).numpy()
            adv = 1 + acc.astype(np.int64)
            at = torch.as_tensor(acc)
            nx, nd, npos = torch.where(at, ro.y1, ro.y0), torch.where(at, ro.d1, ro.d0), pos + adv
            if host is not None:
                host.contexts[:B] = ctx_after[np.arange(B), adv]
            if use_va:
                self.commit(pos, acc, advance=True)
            else:
                self.commit(
                    pos, acc
                )  # (the flag-off call is unchanged: test fakes / harness wrappers keep their signature)
            if check:
                self._va_check(pos, acc, nx, nd, npos)
            if draft_hook is None:  # (with a hook the prefetch follows it, below)
                self.prefetch_feeds(nx, nd, npos)  # c2 / c3: after the commit launch; no-op without the flag
            if glue4:
                y0l, y1l, accl = ro.y0.tolist(), ro.y1.tolist(), acc.tolist()
                for u in range(B):
                    emitted[u].extend((y0l[u], y1l[u]) if accl[u] else (y0l[u],))
                rounds.append(dict(pos=pos.tolist(), acc=accl))
            else:
                for u in range(B):
                    emitted[u].extend((int(ro.y0[u]), int(ro.y1[u])) if acc[u] else (int(ro.y0[u]),))
                rounds.append(dict(pos=pos.tolist(), acc=acc.tolist()))
            if on_round is not None:
                on_round(rounds[-1], ro)
            x, d, pos = nx, nd, npos
            if draft_hook is not None and more():
                d = draft_hook(len(rounds), emitted, d)
                self.prefetch_feeds(x, d, pos)
        self._drop_prefetch()  # the round after the last one will not run
        self.final_chip_check()
        return V2Result([e[:new_tokens] for e in emitted], rounds, prefill_s, time.perf_counter() - tr)
