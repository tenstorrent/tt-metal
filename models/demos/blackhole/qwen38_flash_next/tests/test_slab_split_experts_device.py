# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A prefill slab's routed experts on the split BF4 layout against torch: ``slab_moe.routing_rows``'s ids and masks, then
``slab_routed.routed_sum`` (the weighted experts plus the gated shared partial), from checkpoint layer 0's weights as they lie on
the device, for random routing, for rows that all choose the same ten experts and for experts of every size in between.

Run: QWEN38_FUSED_DEVICE_TEST=1 QWEN38_CACHE_ROOT=<root with caches/bf4-experts> pytest <this file> -s"""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import slab_experts, slab_moe, slab_routed

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1",
    reason="a device test: set QWEN38_FUSED_DEVICE_TEST=1 on a held four-chip line",
)
TOP_K, EXPERTS, BANKS, HALF = slab_moe.TOP_K, slab_experts.SPLIT_EXPERTS, slab_experts.BANKS, 160


def _routing(rows, kind):
    """Ten distinct experts per row. ``popular``: some far more popular than others (chained jobs), some unused; ``same``: every row
    the same ten; ``groups``: rows in runs of 700 that share theirs."""

    generator = torch.Generator().manual_seed(7)
    popularity = torch.rand(EXPERTS, generator=generator).pow(3)
    popularity[::17] = 0
    draw = lambda count: torch.multinomial(popularity.expand(count, -1), TOP_K, generator=generator)
    ids = {
        "popular": lambda: draw(rows),
        "same": lambda: draw(1).expand(rows, -1).contiguous(),
        "groups": lambda: draw(-(-rows // 700)).repeat_interleave(700, dim=0)[:rows],
    }[kind]()
    return ids, torch.randn(rows, TOP_K, generator=generator).sort(dim=-1, descending=True).values


def _weights(w0_w1, w2):
    """One device's ``[E, 2560, 320]`` gate | up and ``[E, 160, 2560]`` down, undoing ``bf4.bank_block_gate_up`` / ``_down``."""

    gu = ttnn.to_torch(w0_w1).float().reshape(EXPERTS, 5, 32, BANKS, 20, 32)
    pieces = [gu[:, q // BANKS, :, q % BANKS].permute(0, 2, 1, 3).reshape(EXPERTS, 640, 32) for q in range(40)]
    gate_up = torch.cat([torch.cat(pieces[4 * c : 4 * c + 4], dim=1) for c in range(10)], dim=2)
    d = ttnn.to_torch(w2).float().reshape(EXPERTS, 10, 32, BANKS, 5, 32)
    down = torch.cat(
        [d[:, m // BANKS, :, m % BANKS].permute(0, 2, 1, 3).reshape(EXPERTS, HALF, 32) for m in range(80)], dim=2
    )
    return gate_up, down


@run_for_blackhole()
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_routed_sum(tp_harness):
    mesh, cache = tp_harness.mesh_device, tp_harness.build_builder().bf4_cache
    if cache.verify_layer("backbone", 0) is None:
        pytest.skip("BF4 expert layer 0 is not in the cache")
    w0_w1, w2 = cache.load_layer(mesh, layer_index=0)
    gate_up, down = _weights(ttnn.get_device_tensors(w0_w1)[0], ttnn.get_device_tensors(w2)[0])
    failed = []
    for case in os.environ.get("SLAB_CASES", "2048-popular,8192-popular,8192-same,8192-groups,2048-same").split(","):
        rows, kind = int(case.split("-")[0]), case.split("-")[1]
        ids, logits = _routing(rows, kind)
        generator = torch.Generator().manual_seed(rows)
        random = lambda *shape: torch.randn(*shape, generator=generator).to(torch.bfloat16)
        hidden, gate = random(rows, HIDDEN_SIZE), random(rows, 1).float().sigmoid().to(torch.bfloat16)
        shared = random(rows, HIDDEN_SIZE) / 32  # of the routed sums' size: the output is block floating point
        scores_rm, ids_rm, masks = slab_moe.routing_rows(
            upload(mesh, logits[None, None], ttnn.bfloat16), upload(mesh, ids[None, None], ttnn.uint32),
            experts_per_device=EXPERTS, split=True,
        )  # fmt: skip
        routed = torch.zeros(EXPERTS, rows, dtype=torch.bool)
        routed[ids, torch.arange(rows)[:, None]] = True
        words = ttnn.to_torch(ttnn.get_device_tensors(masks)[0]).reshape(EXPERTS, rows // 32).to(torch.int64)
        assert torch.equal((words[..., None] >> torch.arange(32) & 1).bool().reshape(EXPERTS, rows), routed), "masks"
        assert torch.equal(
            ttnn.to_torch(ttnn.get_device_tensors(ids_rm)[0]).reshape(rows, TOP_K).to(torch.int64), ids
        ), "ids"
        weight = ttnn.to_torch(ttnn.get_device_tensors(scores_rm)[0]).float().reshape(rows, TOP_K)
        inputs = (
            upload(mesh, hidden[None, None], ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT),
            ids_rm,
            scores_rm,
            masks,
            w0_w1,
            w2,
        )
        partial = (upload(mesh, shared[None, None], ttnn.bfloat16), upload(mesh, gate[None, None], ttnn.bfloat16))
        out = slab_routed.routed_sum(*inputs, *partial)
        got = (
            ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(rows, HIDDEN_SIZE)
            - gate.float() * shared.float()
        )
        ttnn.deallocate(out)
        repeats = int(os.environ.get("SLAB_REPEATS", "20"))
        ttnn.synchronize_device(mesh)
        started = time.perf_counter()
        for _ in range(repeats):
            ttnn.deallocate(slab_routed.routed_sum(*inputs, *partial))
        ttnn.synchronize_device(mesh)
        took = (time.perf_counter() - started) * 1000 / max(repeats, 1)
        want = torch.zeros(rows, HIDDEN_SIZE)
        for e in range(EXPERTS):
            token, k = (ids == e).nonzero(as_tuple=True)
            if len(token):
                g, up = (hidden[token].float() @ gate_up[e]).split(HALF, dim=-1)
                want.index_add_(0, token, weight[token, k][:, None] * ((torch.nn.functional.silu(g) * up) @ down[e]))
        error = (got - want).norm(dim=1) / want.norm(dim=1)
        bad = ~(error < 0.2)  # LoFi on random rows: about 0.065
        logger.info(
            f"SLAB routed {case}: {int(bad.sum())} of {rows} rows wrong; median error {error.nanmedian():.4f}, worst "
            f"{error.nan_to_num(9e9).max():.4g}; {took:.3f} ms a call; first wrong {bad.nonzero().flatten()[:8].tolist()}"
        )
        if bad.any():
            failed.append(case)
        for tensor in (*inputs[:4], *partial):
            ttnn.deallocate(tensor)
    assert not failed, f"wrong rows: {failed}"
