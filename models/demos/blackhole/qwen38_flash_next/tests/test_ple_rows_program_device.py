# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``ple_rows`` (the verify's PLE injection as one program) and the op chain it replaces against the float formula on the
checkpoint's PLE layer, over passes with new histories: the injected residual and the normalized rows; then both traced.
Prints RESULT lines."""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, upload
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _host
from models.demos.blackhole.qwen38_flash_next.tests.test_lanes_head_device import traced_us
from models.demos.blackhole.qwen38_flash_next.tests.test_ple_rows_fused_device import _prepared, _seed_history
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import ple_rows
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

R, B, H = 4, 4, HIDDEN_SIZE


def _whole(tensor):
    return torch.cat([h.float() for h in _host(tensor)], dim=-1)


def _formula(weights, x, e, history):
    """(injection [R, B, H], normalized rows [R, B, H]) for the residual ``x`` [B, R, H] and the embedding rows ``e`` [R, H]."""

    x, e = x.permute(1, 0, 2).double(), e.double()
    key = torch.cat([k.double()[0, 0].reshape(H, B, -1) for k in _host(weights.key)], dim=-1)  # [K][branch][H]
    gammas = [_whole(t)[0, 0].double() for t in (weights.norm_key, weights.norm_query, weights.norm_conv)]
    rms = lambda v: torch.rsqrt((v * v).mean(-1, keepdim=True) + 1e-6)  # noqa: E731
    k, v = torch.einsum("rk,kbh->rbh", e, key), (e @ _whole(weights.value)[0, 0].double())[:, None]
    gate = (k * rms(k) * gammas[0] * x * rms(x) * gammas[1]).sum(-1, keepdim=True) * H**-0.5
    gated = v * torch.sigmoid(gate.abs().clamp(min=1e-6).sqrt() * gate.sign())
    normalized = gated * rms(gated) * gammas[2]
    window = torch.cat([history.double(), normalized])
    conv = sum(window[3 * t : 3 * t + R] * _whole(tap)[0, 0].double() for t, tap in enumerate(weights.conv_taps))
    return gated + torch.nn.functional.silu(conv), normalized


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 32 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_ple_rows(tp_harness):
    harness, mesh = tp_harness, tp_harness.mesh_device
    row_ccl.reserve_rows(R)
    row_ccl.prepare(mesh)
    module = harness.build_builder()._build_ple()
    program = ple_rows.Program(module)
    # leftovers in the L1 where the circular buffers will lie: what a program does not write must not count
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9))])

    def soil():
        cb = fp.cb_descriptor(0, ttnn.float32, 4096, 200, grid)
        kernel = fp.reader_kernel(str(Path(__file__).parent / "kernels" / "soil_l1.cpp"), grid, [200 * 1024], [])
        fp.run_program([program.weights, program.constants], fp.program_descriptor([kernel], cbs=[cb]))

    generator = torch.Generator().manual_seed(1116)
    chain, state = module.allocate_rows_state(R), module.allocate_rows_state(R)
    off = lambda got, want: float((got.double() - want).norm() / want.norm())  # noqa: E731
    for index in range(4):
        _seed_history(harness, generator, (chain, state))
        prepared = _prepared(mesh, generator, R)
        rows = _whole(prepared.embedding_rows)[0, 0]
        # small against the injection: BF16 rounding of a large residual would hide the injection's own error
        x = (torch.randn((1, B, R, H), generator=generator) * 0.1).to(torch.bfloat16)
        tile = torch.nn.functional.pad(x, (0, 0, 0, 32 - R))
        want, normalized = _formula(module.weights, x[0].float(), rows, _whole(state.history)[0])
        want = want.permute(1, 0, 2) + x[0].double()
        old = module.inject_rows(upload(mesh, x, ttnn.bfloat16, shard_dim=3), prepared, chain)
        residual = upload(mesh, tile, ttnn.bfloat16, shard_dim=3)
        soil()
        program(residual, prepared.embedding_rows, state.history, state.normalized)
        got = _whole(residual)[0]
        errors = off(got[:, :R], want), off(_whole(state.normalized)[0], normalized)
        before = off(_whole(old)[0], want), off(_whole(chain.normalized)[0], normalized)
        logger.info(
            f"RESULT pass {index}: errors {errors[0]:.2e} {errors[1]:.2e}, the chain's {before[0]:.2e} {before[1]:.2e}"
        )
        # a gate near zero goes through a square root: the injection is as sharp as the dot product there, in both forms
        assert errors[0] < max(8e-3, 1.2 * before[0]) and errors[1] < max(5e-3, 1.2 * before[1])
        assert not got[:, R:].any()
        ttnn.deallocate(old)

    def ops():
        head = ttnn.slice(residual, (0, 0, 0, 0), (1, B, R, H // 4), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        head.update_tensor_topology(residual.tensor_topology())
        ttnn.deallocate(module.inject_rows(head, prepared, chain))

    one = traced_us(mesh, lambda: program(residual, prepared.embedding_rows, state.history, state.normalized))
    logger.info(f"RESULT {one:.1f} us, the chain {traced_us(mesh, ops):.1f} us")
