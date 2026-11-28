# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""``ttnn.experimental.deepseek.moe.route_decode``: the persistent MoE's router on a requester's chips.

Random V4.1-shaped rows, gate and bias on one TP4 requester row of the Galaxy (the op runs replicated on every chip):
the op's top-k against torch's on the same bf16 inputs (any order of a near-tie accepted), its scores against torch's,
and every chip's page the same. Then its latency, traced and replayed back to back.

    pytest models/experimental/deepseek_v41_flash/tests/decode/test_route_decode.py
"""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.deepseek_v41_flash.tt.decode.persistent_moe import (
    ROUTING_K,
    ROUTING_VALID,
    route_gate_cache_config,
)

D, E, K = 5120, 384, 6
# Ranking values within this of the k-th one are a tie the device's bf16 router may break either way.
TIE = 0.02
SCORE_RTOL = 0.02


def _reference(x, gate, bias, k):
    scores = torch.sqrt(torch.nn.functional.softplus(x.float() @ gate.float()))
    ranking = scores + bias.float()
    return scores, ranking


@pytest.mark.parametrize(
    "device_params",
    [
        {"trace_region_size": 1 << 20},
        {"trace_region_size": 1 << 20, "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY},
    ],
    indirect=True,
    ids=["plain", "fabric"],
)
@pytest.mark.parametrize("mesh_device", [(1, 4), (8, 4)], indirect=True, ids=["1x4", "8x4"])
@pytest.mark.parametrize("gate_in", ["dram", "l1"])
@pytest.mark.parametrize("row_in", ["dram", "l1"])
@torch.no_grad()
def test_route_decode(mesh_device, gate_in, row_in, device_params):
    if tuple(mesh_device.shape) == (8, 4):
        if "fabric_config" not in device_params:
            pytest.skip("the Galaxy case runs with the fabric, as the model does")
        # A requester row of the Galaxy, as the persistent MoE's requester.
        mesh_device = mesh_device.create_submesh(ttnn.MeshShape(1, 4), ttnn.MeshCoordinate(4, 0))
    torch.manual_seed(0)
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    gate = (torch.randn(D, E) * D**-0.5).to(torch.bfloat16)
    tt_gate = ttnn.from_torch(gate, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh_device, mesh_mapper=rep)
    gate_q = ttnn.to_torch(ttnn.get_device_tensors(tt_gate)[0]).float()
    if gate_in == "l1":
        # The gate cache: every partial core multiplies its own shard where it sits.
        tt_gate = ttnn.to_memory_config(tt_gate, route_gate_cache_config(D, E))
    bias = (torch.randn(E) * 0.1).to(torch.bfloat16)
    tt_bias = ttnn.from_torch(
        bias.reshape(1, 1, 1, E), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, mesh_mapper=rep
    )
    failures = []
    for step in range(16):
        x = torch.randn(D).to(torch.bfloat16)
        tt_x = ttnn.from_torch(
            x.reshape(1, 1, 1, D),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            mesh_mapper=rep,
            memory_config=ttnn.L1_MEMORY_CONFIG if row_in == "l1" else ttnn.DRAM_MEMORY_CONFIG,
        )
        page = ttnn.experimental.deepseek.moe.route_decode(tt_x, gate=tt_gate, bias=tt_bias, top_k=K)
        chips = [ttnn.to_torch(t).reshape(-1).to(torch.int32) & 0xFFFF for t in ttnn.get_device_tensors(page)]
        assert all(torch.equal(c, chips[0]) for c in chips), f"step {step}: chips' routing differs: {chips}"
        words = chips[0]
        assert torch.all(words[:K] & ROUTING_VALID != 0), f"step {step}: ids not flagged valid: {words}"
        ids = (words[:K] & ~ROUTING_VALID).tolist()
        dev_scores = (words[ROUTING_K : ROUTING_K + K].to(torch.int16)).view(torch.bfloat16).float()
        scores, ranking = _reference(x, gate_q, bias, K)
        order = ranking.argsort(descending=True)
        kth = ranking[order[K - 1]].item()
        sure = {e for e in order[:K].tolist() if ranking[e].item() > kth + TIE}
        allowed = {e for e in range(E) if ranking[e].item() >= kth - TIE}
        ok = len(set(ids)) == K and sure <= set(ids) and set(ids) <= allowed
        rel = ((dev_scores - scores[ids]).abs() / scores[ids].abs().clamp(min=1e-3)).max().item()
        ok &= rel < SCORE_RTOL
        # Best first, by the device's own ranking (ties within the tie band in either order).
        logger.info(f"step {step}: ids {ids} torch top-k {order[:K].tolist()} max score rel err {rel:.4f}")
        if not ok:
            failures.append(step)
        ttnn.deallocate(page)
        ttnn.deallocate(tt_x)
    assert not failures, f"steps {failures}: routing off torch's"

    # Latency, traced: the op alone, replayed back to back.
    tt_x = ttnn.from_torch(
        torch.randn(1, 1, 1, D).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=rep,
        memory_config=ttnn.L1_MEMORY_CONFIG if row_in == "l1" else ttnn.DRAM_MEMORY_CONFIG,
    )
    out = ttnn.experimental.deepseek.moe.route_decode(tt_x, gate=tt_gate, bias=tt_bias, top_k=K)
    # The program with a given output, compiled before the capture.
    ttnn.experimental.deepseek.moe.route_decode(tt_x, gate=tt_gate, bias=tt_bias, top_k=K, output=out)
    ttnn.synchronize_device(mesh_device)
    # Many calls in one trace, so the time is the device's (each op and the gap to the next), not the host's
    # per-replay dispatch.
    calls = 64
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    for _ in range(calls):
        ttnn.experimental.deepseek.moe.route_decode(tt_x, gate=tt_gate, bias=tt_bias, top_k=K, output=out)
    ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
    for _ in range(3):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    n = 10
    start = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(mesh_device)
    logger.info(
        f"route_decode ({gate_in} gate, {row_in} row) traced, {calls} per trace: {(time.perf_counter() - start) / (n * calls) * 1e6:.1f} us per call"
    )
    ttnn.release_trace(mesh_device, tid)
