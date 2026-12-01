# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The flat routed expert's preload inside the MoE block's dispatch: head -> sparse_dispatch_2d_preload_experts (the
dispatch's program also reads the first `loads` expert loads' weights into the flat expert's rings in the call's
arena, on every flat core but the dispatch's own port cores) -> routed_experts_combine(..., preloaded=loads). Its y_own
must be bit-identical to the plain sequence's (head -> sparse_dispatch_2d -> routed_experts_combine), twice (the second
call on the program cache).

PRELOAD_SEQUENCE_CALLS=n (env): then n plain and n preloaded sequences back to back with no host sync, for the device
profiler (on-device dispatch / RE+combine times; the preloaded ones are the last n)."""

import os
import sys
from pathlib import Path

import pytest
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from block_stages import CASES, ROUTINGS, BlockStages, host_weights, _params, ARGS, INDIRECT  # noqa: E402,F401

CALLS = int(os.environ.get("PRELOAD_SEQUENCE_CALLS", "0"))
mb = ttnn.experimental.moe_block
mb_cpp = ttnn._ttnn.operations.experimental.moe_block  # (sparse_dispatch_2d_preload_experts, CombineConfig)


def _sequence(op, routing, mesh_device, loads):
    """One head -> dispatch -> routed experts + combine sequence on its own arena (as MoEBlock's forward); loads > 0:
    the dispatch preloads the first `loads` expert loads and the experts start from them."""
    blk, ex = op.block, op.experts
    arena = ttnn.allocate_tensor_on_device(blk.arena_spec, mesh_device)
    head = mb.moe_head(
        op.x, op.head_w[routing], resources=op.res, dtypes=op.dtypes, accumulators=blk.accumulators, arena=arena
    )
    kw = blk.expert_kw
    if loads:
        xg = mb_cpp.sparse_dispatch_2d_preload_experts(
            head.dispatch_buffer, head.route_words, op.res, arena=arena, counts=head.counts, regions=head.regions,
            token_index=head.token_index, table=head.table, global_expert_ids=ex.gidx, gate_up_weights=ex.w_gu,
            down_weights=ex.w_d, max_tokens_per_expert=kw["max_tokens_per_expert"], layout=kw["layout"],
            combine=kw.get("combine", mb_cpp.CombineConfig()), loads=loads,
        )  # fmt: skip
    else:
        xg = mb.sparse_dispatch_2d(head.dispatch_buffer, head.route_words, op.res, arena=arena)
    y = mb.routed_experts_combine(
        xg, head.counts, head.regions, head.token_index, head.table, head.plan, ex.gidx, ex.w_gu, ex.w_d, op.res,
        arena=arena, preloaded=loads, **kw,
    )  # fmt: skip
    ttnn.deallocate(arena)
    return y


def _host(y):
    return torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(y)])


# (the QuietBox stand-ins: 16 experts a chip, as the GLM-5.3 4x4 Galaxy stage)
PRELOAD_CASES = [c for c in CASES if c.model == "glm53_e64"]


@pytest.mark.parametrize("loads", [1, 2])
@pytest.mark.parametrize(ARGS, _params(ROUTINGS[:2], PRELOAD_CASES), indirect=INDIRECT)
@pytest.mark.timeout(1800)
def test_preload_in_dispatch(loads, case, routing, mesh_device, device_params, host_weights):
    op = BlockStages(mesh_device, case, host_weights)
    try:
        op.route(routing)  # (the head's weights for this routing, and a first run of head + dispatch)
        ref = _host(_sequence(op, routing, mesh_device, 0))
        for i in range(2):
            got = _host(_sequence(op, routing, mesh_device, loads))
            assert torch.equal(ref, got), f"preload {loads}, call {i}: y_own differs from the plain sequence's"
        for _ in range(CALLS):
            _sequence(op, routing, mesh_device, 0)
        for _ in range(CALLS):
            _sequence(op, routing, mesh_device, loads)
        ttnn.synchronize_device(mesh_device)
    finally:
        op.close()
