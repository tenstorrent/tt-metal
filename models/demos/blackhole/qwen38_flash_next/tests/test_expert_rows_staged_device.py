# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""One user's four rows on ``expert_rows``' staged form (hidden rows, router and guessed experts in L1, as ``gr_span`` leaves
them) and ``split_routed`` against the float formula on layer 0's real weights as the device holds them: the packed partial
for unions of 10 to 40 experts, with a guess that holds none, some and all of them, and the same bits again after
``forget``. Prints RESULT lines."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_split_routed_staged_device import _upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_rows, gr_span, halfprog
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl, split_routed

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-die mesh")

ROWS = split_routed.SHORT_ROWS


def _columns(blocked, runs, banks, run):
    """``bf4.bank_block_gate_up`` / ``split_routed.bank_block_columns`` undone for one expert: [runs x banks pieces of ``run``
    K tiles] -> [2560, 32 columns]."""

    tiles = blocked.reshape(runs, 32, banks, run, 32).permute(0, 2, 3, 1, 4)  # [bank row][bank][K tile]
    pieces = tiles.reshape(runs * banks, run * 32, 32)
    quarters = 80 // run
    count = runs * banks // quarters
    return torch.cat([pieces[quarters * c : quarters * (c + 1)].reshape(2560, 32) for c in range(count)], dim=1)


def _down(blocked, runs, banks):
    """``bf4.bank_block_down`` undone for one expert: -> [160, 2560]."""

    tiles = blocked.reshape(runs, 32, banks, 5, 32).permute(0, 2, 3, 1, 4).reshape(runs * banks, 5 * 32, 32)
    return torch.cat(list(tiles), dim=1)


def _reference(rows, weights, gate_up, down, banks):
    """Device 0's partial of ``rows`` [R, 2560] in float, from the weights as its DRAM holds them."""

    first = lambda t: ttnn.get_device_tensors(t)[0]  # noqa: E731
    plan = weights.split_router_plan
    pieces = ttnn.to_torch(first(weights.split_router)).float().reshape(-1, 32, banks, 20, 32)
    router = torch.zeros(2560, 512)
    for h, (bank, row) in enumerate(plan):
        column, quarter = h % 16, h // 16
        router[640 * quarter : 640 * (quarter + 1), 32 * column : 32 * (column + 1)] = (
            pieces[row, :, bank].permute(1, 0, 2).reshape(640, 32)
        )
    values, experts = (rows @ router).topk(10, dim=-1)
    shares = values.softmax(-1)
    act = lambda x, w, n: torch.nn.functional.silu(x @ w[:, :n]) * (x @ w[:, n : 2 * n])  # noqa: E731
    up_runs, down_runs = (int(t.shape[2]) // 32 // 512 for t in (gate_up, down))
    out = torch.zeros(len(rows), 2560)
    for e in experts.unique().tolist():
        cut = lambda t, runs: ttnn.to_torch(  # noqa: E731, B023
            ttnn.slice(first(t), (0, 0, e * runs * 32, 0), (1, 1, (e + 1) * runs * 32, int(t.shape[3])))
        ).float()
        w = _columns(cut(gate_up, up_runs), up_runs, banks, 20)
        part = act(rows, w, 160) @ _down(cut(down, down_runs), down_runs, banks)
        out += part * (shares * (experts == e)).sum(-1, keepdim=True)
    held = ttnn.to_torch(first(weights.split_shared_gate_up)).float()
    w = _columns(held, held.shape[2] // 32, banks, 20)
    held = ttnn.to_torch(first(weights.split_shared_down)).float()
    return out + act(rows, w, 160) @ _down(held, held.shape[2] // 32, banks) * torch.sigmoid(rows @ w[:, 320:321])


@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 64 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_expert_rows_staged(tp_harness):
    mesh = tp_harness.mesh_device
    row_ccl.reserve_rows(ROWS)
    row_ccl.prepare(mesh)
    packed = row_ccl.packed_partial(mesh)
    builder, layer = tp_harness.build_layer(0)
    weights, banks = layer.mlp.weights, layer.mlp.split_banks
    res = gr_span.resources(mesh)
    stage, router = res.stage.tensor, res.reserve_preload(split_routed.ROUTER_RUN_BYTES)
    staged = split_routed.Staged(stage, router)
    run = lambda c: split_routed.router_run(c, weights.split_router_plan)
    preload = gr_span.Preload(weights.split_router, split_routed.ROUTER_RUN_BYTES, run)
    guess = expert_rows.first_guess(mesh)
    vectors = torch.randn((ROWS, HIDDEN_SIZE), generator=torch.Generator().manual_seed(4200))
    common = dict(banks=banks, router_plan=weights.split_router_plan, packed=packed, staged=staged, rows=ROWS)
    shared = weights.split_shared_gate_up, weights.split_shared_down

    def read():
        got = [ttnn.to_torch(t).float().reshape(80, 2, ROWS, 16) for t in ttnn.get_device_tensors(packed)]
        return [g.permute(2, 0, 1, 3).reshape(ROWS, HIDDEN_SIZE) for g in got]

    with builder.expert_streamer.layer(0) as (gate_up, down):

        def load(loading):
            """What the boundary program before does for the MoE."""

            args = lambda core: preload.args(core, router)  # noqa: E731
            others = [(x, y) for y in range(8) for x in range(8)]
            kernels = []
            if loading is not None:
                kernels += loading.build(args)
                others = [c for c in others if c not in set(loading.cores)]
            runs = [(ttnn.CoreCoord(*c), args(c)) for c in others]
            kernels.append(fp.reader_kernel(gr_span.KERNELS["preload"], halfprog.core_set(others), [], runs))
            io = [weights.split_router, router, *([] if loading is None else loading.io)]
            fp.run_program(io, fp.program_descriptor(kernels))

        def experts():
            loading = expert_rows.preload(gate_up, down, guess, res.beside, ROWS)
            load(loading)
            expert_rows.expert_rows(
                None, weights.split_router, gate_up, down, *shared, guess=guess, tile_output=False, loaded=loading, **common
            )
            ttnn.deallocate(loading.up)
            ttnn.deallocate(loading.down)
            return read()

        for distinct in (1, 2, 4):
            host = vectors[[r % distinct for r in range(ROWS)]]
            tiles = host.reshape(ROWS, 80, 2, 16).permute(1, 2, 0, 3).reshape(1, 1, 1, -1)
            tiles = torch.nn.functional.pad(tiles, (0, stage.shape[3] - tiles.shape[-1]))
            tiles = tiles.expand(1, 1, stage.shape[2], -1).contiguous()
            source = _upload(mesh, tiles, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=stage.memory_config())
            ttnn.copy(source, stage)
            ttnn.deallocate(source)
            load(None)
            split_routed.split_routed(None, weights.split_router, gate_up, down, *shared, **common)
            want = _reference(host.to(torch.bfloat16).float(), weights, gate_up, down, banks)
            off = lambda got: float((got[0] - want).norm() / want.norm())  # noqa: E731, B023
            before = off(read())
            expert_rows.forget([guess])
            first = None
            for call in range(3):  # no expert of the guess, then those of the last call
                got = experts()
                logger.info(f"RESULT {distinct} distinct rows, call {call}: error {off(got):.2e}, split_routed's {before:.2e}")
                assert off(got) < max(1.3 * before, 5e-3)
                first = got if first is None else first
            expert_rows.forget([guess])
            assert all(torch.equal(a, b) for a, b in zip(experts(), first)), "the same request gives other bits"
