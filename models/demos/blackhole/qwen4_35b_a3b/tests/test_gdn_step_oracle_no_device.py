# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""S0 (no device): the per-shard kernel arithmetic (``gdn_step.reference_step``) stitched over the four head shards
reproduces the config-driven oracle layer (main tt/gdn.py) over consecutive steps with carried state: validates the
shard packing, tap order, a/b tiles, ring history and GQA mapping the device tests rely on."""

import torch

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_step import reference_step

STEPS = 10


def test_reference_step_matches_oracle_over_steps():
    weights = H.make_layer(7)
    xs = H.step_inputs(11, STEPS)
    oracle = H.OracleRun(weights)
    consts = [H.shard_constants(weights, d) for d in range(D.TP)]
    rings = [H.HostRing() for _ in range(D.TP)]
    states = [torch.zeros(D.USERS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM) for _ in range(D.TP)]
    for step, x in enumerate(xs):
        expected = oracle.step(x)
        total = torch.zeros(D.USERS, D.HIDDEN)
        for d in range(D.TP):
            taps, dt_bias, neg_exp_a, norm, out_w = consts[d]
            projected = H.shard_rows(weights, d, x)
            older = rings[d].push(projected)
            states[d], gated, *_ = reference_step(projected, older, list(taps), dt_bias, neg_exp_a, norm, states[d])
            total += gated.float() @ out_w.float().t()
        pcc = H.pcc(total, expected)
        state_pcc = H.pcc(torch.cat(states, dim=1), oracle.state.recurrent)
        assert pcc >= 0.999, f"step {step}: layer output PCC {pcc}"
        assert state_pcc >= 0.9999, f"step {step}: state PCC {state_pcc}"
