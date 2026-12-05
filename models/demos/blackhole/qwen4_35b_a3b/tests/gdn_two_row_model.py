# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host model of the WP1 serial 2-row ``gdn_step`` contract (b2-gdn/WP1_DESIGN.md): the per-lane protocol the device kernel
and the ops around it implement, in torch, on top of ``gdn_step.reference_step`` (= ``reference.gated_delta_recurrent`` plus
the kernel's conv / gate arithmetic).

One step takes two tokens per lane (row A = the committed token, row B = the draft) and
  * reads S0 from state slot ``sel[lane]`` (the double-slot state ``slots[2, lane]``), only that slot,
  * chains row A then row B in L1:  S0 -> S1 (row A), S1 -> S2 (row B),
  * writes S1 to slot ``sel`` (in place over S0) and S2 to slot ``1 - sel``,
  * stages the two q/k/v rows (``stage_a``, ``stage_b``) next to the ring, which it does not modify,
  * returns the gated outputs of both rows.
``commit(accept)`` is what runs after the verify (stock ops, once per step): ``sel ^= accept`` (accepted lane: S2 is the
committed state, rejected: S1) and the ring fix-up from the canonical three older rows ``[R0, R1, R2]`` (oldest first)
    accept:  [R2, A, B]        reject:  [R1, R2, A]
(``ring_commit`` = where(accept, ...), bit exact).  Row B's conv window is ``[R1, R2, A, B]``.

``mutant`` injects one protocol bug (see ``MUTANTS``); the test suite requires the oracle comparison to catch every one.
"""

from __future__ import annotations

import torch

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_step import reference_step

MUTANTS = (
    "sel_no_flip",  # accepted lanes keep reading the stale slot (S1 instead of S2)
    "s1_not_written",  # slot sel keeps S0: a rejected lane commits the previous state
    "slots_swapped",  # S1 goes to 1 - sel and S2 to sel, commit unchanged
    "ring_ignores_accept",  # ring fix-up always takes the accept variant
    "b_window_unshifted",  # row B convolves [R0, R1, R2, B] instead of [R1, R2, A, B]
    "stage_swapped",  # stage_a / stage_b exchanged
    "b_from_s0",  # row B chains from S0 instead of S1
    "reads_other_slot",  # S0 is read from slot 1 - sel
)


class TwoRowShard:
    """One head shard of one GDN layer at ``rows`` lanes: double-slot state, ``sel``, canonical ring, staging rows."""

    def __init__(self, weights, shard: int, rows: int, mutant: str | None = None):
        assert mutant is None or mutant in MUTANTS, mutant
        self.rows, self.mutant = rows, mutant
        self.taps, self.dt_bias, self.neg_exp_a, self.norm, _ = H.shard_constants(weights, shard)
        self.slots = torch.zeros(2, rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        self.sel = torch.zeros(rows, dtype=torch.long)
        self.ring = [torch.zeros(rows, D.QKV_WIDTH, dtype=torch.bfloat16) for _ in range(3)]  # R0 (oldest), R1, R2
        self.stage_a = torch.zeros(rows, D.QKV_WIDTH, dtype=torch.bfloat16)
        self.stage_b = torch.zeros(rows, D.QKV_WIDTH, dtype=torch.bfloat16)

    def _lane_state(self, slot_of_lane: torch.Tensor) -> torch.Tensor:
        lanes = torch.arange(self.rows)
        return self.slots[slot_of_lane, lanes]

    def committed_state(self) -> torch.Tensor:
        return self._lane_state(self.sel)

    def step(self, proj_a: torch.Tensor, proj_b: torch.Tensor):
        """The kernel: returns (gated_a, gated_b) [rows, 1024] bf16."""

        m, lanes = self.mutant, torch.arange(self.rows)
        s0 = self._lane_state(1 - self.sel if m == "reads_other_slot" else self.sel)
        a_qkv, b_qkv = proj_a[:, : D.QKV_WIDTH], proj_b[:, : D.QKV_WIDTH]
        s1, gated_a, *_ = reference_step(
            proj_a, list(self.ring), list(self.taps), self.dt_bias, self.neg_exp_a, self.norm, s0
        )
        older_b = list(self.ring) if m == "b_window_unshifted" else [self.ring[1], self.ring[2], a_qkv]
        s2, gated_b, *_ = reference_step(
            proj_b, older_b, list(self.taps), self.dt_bias, self.neg_exp_a, self.norm, s0 if m == "b_from_s0" else s1
        )
        first, second = (1 - self.sel, self.sel) if m == "slots_swapped" else (self.sel, 1 - self.sel)
        if m != "s1_not_written":
            self.slots[first, lanes] = s1
        self.slots[second, lanes] = s2
        self.stage_a, self.stage_b = (
            (b_qkv.clone(), a_qkv.clone()) if m == "stage_swapped" else (a_qkv.clone(), b_qkv.clone())
        )
        return gated_a, gated_b

    def commit(self, accept: torch.Tensor):
        """After the verify: ``accept`` [rows] bool. sel flip + ring fix-up (bit exact selects)."""

        if self.mutant == "ring_ignores_accept":
            acc = torch.ones(self.rows, dtype=torch.bool)
        else:
            acc = accept
        flip = torch.zeros(self.rows, dtype=torch.long) if self.mutant == "sel_no_flip" else accept.long()
        self.sel = self.sel ^ flip
        r0, r1, r2 = self.ring
        w = acc[:, None]
        self.ring = [
            torch.where(w, r2, r1),
            torch.where(w, self.stage_a, r2),
            torch.where(w, self.stage_b, self.stage_a),
        ]


class OneRowOracle:
    """Ground truth: every lane processes its COMMITTED token sequence one token at a time with the 1-row reference."""

    def __init__(self, weights, shard: int, rows: int):
        self.rows = rows
        self.taps, self.dt_bias, self.neg_exp_a, self.norm, _ = H.shard_constants(weights, shard)
        self.state = [torch.zeros(1, D.HEADS, D.HEAD_DIM, D.HEAD_DIM) for _ in range(rows)]
        self.ring = [[torch.zeros(1, D.QKV_WIDTH, dtype=torch.bfloat16) for _ in range(3)] for _ in range(rows)]

    def token(self, lane: int, proj: torch.Tensor, commit: bool = True) -> torch.Tensor:
        """Feed one token (a [1, 3136] projection row) to ``lane``; returns its gated output [1, 1024]. ``commit=False``
        evaluates the token without advancing the lane (the draft row of a rejected lane)."""

        new_state, gated, *_ = reference_step(
            proj, self.ring[lane], list(self.taps), self.dt_bias, self.neg_exp_a, self.norm, self.state[lane]
        )
        if commit:
            self.state[lane] = new_state
            self.ring[lane] = [*self.ring[lane][1:], proj[:, : D.QKV_WIDTH].clone()]
        return gated


def run_scenario(
    weights, rows: int, accepts: list[list[bool]], seed: int = 5, mutant: str | None = None, shard: int = 0
):
    """Drive ``TwoRowShard`` and ``OneRowOracle`` over ``len(accepts)`` steps with the per-step per-lane accept flags;
    returns a list of per-step dicts of the comparisons (committed state / ring / outputs of both rows)."""

    dev, oracle = TwoRowShard(weights, shard, rows, mutant), OneRowOracle(weights, shard, rows)
    steps = len(accepts)
    xa, xb = H.step_inputs(seed, steps, users=rows), H.step_inputs(seed + 100, steps, users=rows)
    report = []
    for t in range(steps):
        proj_a, proj_b = H.shard_rows(weights, shard, xa[t]), H.shard_rows(weights, shard, xb[t])
        gated_a, gated_b = dev.step(proj_a, proj_b)
        want_a = torch.cat([oracle.token(u, proj_a[u : u + 1]) for u in range(rows)])
        want_b = torch.cat([oracle.token(u, proj_b[u : u + 1], commit=accepts[t][u]) for u in range(rows)])
        dev.commit(torch.tensor(accepts[t], dtype=torch.bool))
        committed = dev.committed_state()
        report.append(
            dict(
                step=t,
                gated_a=H.pcc(gated_a, want_a),
                gated_b=H.pcc(gated_b, want_b),
                state=[H.pcc(committed[u], oracle.state[u][0]) for u in range(rows)],
                ring_equal=all(
                    torch.equal(dev.ring[i][u], oracle.ring[u][i][0]) for i in range(3) for u in range(rows)
                ),
            )
        )
    return report
