# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_rows_solve`` on checkpoint GDN layer 0 against the float recurrence, beside ``gdn_rows_scan`` on the same passes:
the local partials of every pass (random accept counts), the materialized state and FIR history, then the traced
program times. Env: QWEN38_FUSED_DEVICE_TEST=1. Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.test_gdn_in_rows_device import _PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import (
    gdn_rows_scan,
    gdn_rows_solve,
    gdn_step,
    gr_span,
    lanes_ahead,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl, transient_l1

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

ROWS, TP, HEADS, DIM = 4, 4, 12, 128
PASSES = 6


def _shards(tensor):
    return [ttnn.to_torch(t).double() for t in ttnn.get_device_tensors(tensor)]


class Reference:
    """One device's recurrence in double precision from the projection's rows."""

    def __init__(self, gdn, d):
        w = gdn.weights
        self.taps = [_shards(t)[d].reshape(-1) for t in w.conv_taps]
        self.norm = _shards(w.norm)[d].reshape(-1)
        gates = _shards(gdn_step._constants(gdn))[d][0, :, 0, 0]
        self.dt, self.rate = gates[:HEADS], gates[HEADS:]
        self.out = _shards(w.out)[d][0, 0, :, :2560]

    def __call__(self, projected, history, state):
        window = torch.cat([history, projected[:, :2560]])
        x = sum(self.taps[i] * window[i : i + ROWS] for i in range(4))
        x = torch.nn.functional.silu(x)
        unit = lambda t: t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)
        q = unit(x[:, :512].reshape(ROWS, 4, DIM)).repeat_interleave(3, 1)
        k = unit(x[:, 512:1024].reshape(ROWS, 4, DIM)).repeat_interleave(3, 1)
        v, z = x[:, 1024:].reshape(ROWS, HEADS, DIM), projected[:, 2560:4096]
        a, b = projected[:, 4096 : 4096 + HEADS], projected[:, 4128 : 4128 + HEADS]
        decay = torch.exp(self.rate * torch.nn.functional.softplus(a + self.dt))
        beta = torch.sigmoid(b)
        states, rows = [], []
        for r in range(ROWS):
            state = state * decay[r][:, None, None]
            delta = beta[r][:, None] * (v[r] - torch.einsum("hk,hkv->hv", k[r], state))
            state = state + torch.einsum("hk,hv->hkv", k[r], delta)
            rows.append(torch.einsum("hk,hkv->hv", q[r], state) / DIM**0.5)
            states.append(state)
        o = torch.stack(rows)
        o = o * self.norm * torch.rsqrt((o * o).mean(-1, keepdim=True) + 1e-6)
        gated = o.reshape(ROWS, 1536) * torch.sigmoid(z)
        return gated @ self.out, states, window


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
@pytest.mark.parametrize("ahead", (False, True), ids=("dram", "ahead"))
@pytest.mark.parametrize("lanes", (2, 4), ids=("two", "four"))
def test_gdn_rows_solve_lanes(tp_harness, lanes, ahead):
    """``run_lanes``: two or four users with their own states, histories and committed counts, one of them held for two passes.
    ``ahead``: its inputs come to L1 in a program before it (``lanes_ahead``)."""

    LANES = lanes
    mesh = tp_harness.mesh_device
    gdn = tp_harness.build_builder().build_backbone_layer(0).attention
    generator = torch.Generator().manual_seed(11)
    total = LANES * ROWS
    packed = gr_span.resources(mesh, total).packed
    buffers = gdn_rows_solve.LaneBuffers(gdn, LANES, ROWS)
    transient_l1.group(mesh).allocate()

    def upload(host, dtype, dim=None, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
        return ttnn.from_torch(
            host, dtype=dtype, layout=layout, device=mesh, memory_config=memory_config, mesh_mapper=mapper
        )

    base = torch.randn(LANES, TP * HEADS, DIM, DIM, generator=generator) * 0.05
    past = torch.zeros(1, LANES, 32, TP * 2560)
    past[0, :, :3] = torch.randn(LANES, 3, TP * 2560, generator=generator)
    past = past.to(torch.bfloat16)
    state, window = upload(base, ttnn.float32, 1), upload(past, ttnn.bfloat16, 3)
    buffers.counts = upload(torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)

    def solve(projected):
        inputs = (
            lanes_ahead.Ahead(
                gr_span.resources(mesh, total).beside,
                gdn_rows_solve.lane_resources(mesh, LANES),
                None,
                (buffers, state, window),
            )
            if ahead
            else None
        )
        if ahead:
            kernels, io = inputs.parts()
            fp.run_program(io, fp.program_descriptor(kernels, []))
        held = inputs.items if ahead else None
        gdn_rows_solve.run_lanes(projected, buffers, state, window, gdn.weights.out, packed, held=held)
        if ahead:
            inputs.deallocate()

    references = [Reference(gdn, d) for d in range(TP)]
    pairs = [(u, d) for u in range(LANES) for d in range(TP)]
    states = {(u, d): base[u, d * HEADS : (d + 1) * HEADS].double() for u, d in pairs}
    pasts = {(u, d): past[0, u, :3, d * 2560 : (d + 1) * 2560].double() for u, d in pairs}
    worst = 0.0
    passes = [(1, 4, 0, 2), (3, 0, 4, 1), (4, 0, 1, 3), (2, 3, 0, 0), (1, 1, 2, 4), (4, 2, 3, 1)]
    for index, counts in enumerate(c[:LANES] for c in passes):
        rows = torch.zeros(1, 1, 32, TP * 4160)
        rows[0, 0, :total] = torch.randn(total, TP * 4160, generator=generator)
        rows = rows.to(torch.bfloat16)
        projected = upload(rows, ttnn.bfloat16, 3, memory_config=ttnn.L1_MEMORY_CONFIG)
        solve(projected)
        ttnn.deallocate(projected)
        got = [p.reshape(TP, 20, 2, total, 16).permute(3, 0, 1, 2, 4).reshape(total, 2560) for p in _shards(packed)]
        for u, d in pairs:
            mine = slice(u * ROWS, (u + 1) * ROWS)
            want, after, held = references[d](
                rows[0, 0, mine, d * 4160 : (d + 1) * 4160].double(), pasts[u, d], states[u, d]
            )
            worst = max(worst, _error(got[d][mine], want))
            count = counts[u]
            if count:
                states[u, d], pasts[u, d] = after[count - 1], held[count : count + 3]
        logger.info(f"RESULT pass {index}: worst partial error {worst:.5f}")
        host = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
        host[..., :LANES] = torch.tensor(counts)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            ),
            buffers.counts,
        )
        for u in range(LANES):
            settled, histories = buffers.settled(state, window, u)
            error = max(_error(settled[d][0].double(), states[u, d]) for d in range(TP))
            exact = all(torch.equal(histories[d][0, 0].double(), pasts[u, d]) for d in range(TP))
            logger.info(f"RESULT pass {index} user {u}: settled state error {error:.6f}, history exact {exact}")
            assert exact and error < 0.01
    assert worst < 0.02
    projected = upload(rows, ttnn.bfloat16, 3, memory_config=ttnn.L1_MEMORY_CONFIG)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(20):
        solve(projected)
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    times = []
    for _ in range(8):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times.append((time.perf_counter() - start) * 1e6 / 20)
    ttnn.release_trace(mesh, trace)
    logger.info(
        f"RESULT {LANES} users{', with the program that reads ahead' if ahead else ''}: {statistics.median(times[1:]):.2f} us per program (min {min(times[1:]):.2f})"
    )


def _error(got, want):
    return float((got - want).norm() / want.norm())


@pytest.mark.timeout(1500)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [_PARAMS], indirect=True)
def test_gdn_rows_solve(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    gdn_module.set_mtp_active(True)
    row_ccl.reserve_rows(ROWS)
    row_ccl.prepare(mesh)
    layer = harness.build_builder().build_backbone_layer(0)
    gdn = layer.attention
    generator = torch.Generator().manual_seed(7)
    constants = gdn.allocate_rows_constants(ROWS)
    forms = {"solve": gdn.allocate_rows_state(constants)}
    monkeypatch.setenv("QWEN38_FUSED_OFF", "gdn_rows_solve")
    forms["scan"] = gdn.allocate_rows_state(constants)
    for rows_state in forms.values():
        rows_state.output_rows_only = True
    monkeypatch.delenv("QWEN38_FUSED_OFF")
    assert gdn_rows_scan.solves(gdn_rows_scan.buffers_of(forms["solve"]))
    assert not gdn_rows_scan.solves(gdn_rows_scan.buffers_of(forms["scan"]))
    packed = row_ccl.packed_partial(mesh)
    accepted = mtp_v2._upload_replicated(
        mesh, gdn.mesh_contract, torch.full((1, 1, 1, 1), 1.0), ttnn.float32, ttnn.TILE_LAYOUT, label="accept"
    )

    def write_accepted(value):
        host = ttnn.from_torch(
            torch.full((1, 1, 1, 1), float(value)),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
        )
        ttnn.copy_host_to_device_tensor(host, accepted)

    def upload(host, dtype, dim, like, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        tensor = ttnn.from_torch(
            host,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=memory_config,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=dim),
        )
        tensor.update_tensor_topology(like.tensor_topology())
        return tensor

    def projection():
        rows = torch.zeros(1, 1, 32, TP * 4160)
        rows[0, 0, :ROWS] = torch.randn(ROWS, TP * 4160, generator=generator)
        return rows.to(torch.bfloat16)

    # the same non-zero state and history on both forms
    base = torch.randn(1, TP * HEADS, DIM, DIM, generator=generator) * 0.05
    past = torch.zeros(1, 1, 32, TP * 2560)
    past[0, 0, :3] = torch.randn(3, TP * 2560, generator=generator)
    past = past.to(torch.bfloat16)
    states = {}
    for name, rows_state in forms.items():
        states[name] = layer.allocate_generic_state().attention
        states[name].use_tile_order()
        gdn_module._copy_inplace(
            upload(base, ttnn.float32, 1, states[name].recurrent), states[name].recurrent, label="state"
        )
        gdn_module._copy_inplace(
            upload(past, ttnn.bfloat16, 3, rows_state.history), rows_state.history, label="history"
        )
        gdn.seed_rows_commit_free(states[name], rows_state, accepted)
    references = [Reference(gdn, d) for d in range(TP)]
    state = [base[0, d * HEADS : (d + 1) * HEADS].double() for d in range(TP)]
    history = [past[0, 0, :3, d * 2560 : (d + 1) * 2560].double() for d in range(TP)]
    accepts = [0, 3] + [int(torch.randint(0, ROWS, (1,), generator=generator)) for _ in range(PASSES - 2)]
    worst = {}
    for index, accept in enumerate(accepts):
        host = projection()
        wants = [
            references[d](host[0, 0, :ROWS, d * 4160 : (d + 1) * 4160].double(), history[d], state[d])
            for d in range(TP)
        ]
        for name, rows_state in forms.items():
            projected = upload(host, ttnn.bfloat16, 3, rows_state.qkv, ttnn.L1_MEMORY_CONFIG)
            if name == "scan":  # what the projection program lands for it
                qkv = torch.cat([host[..., d * 4160 : d * 4160 + 2560] for d in range(TP)], dim=3)
                gdn_module._copy_inplace(upload(qkv, ttnn.bfloat16, 3, rows_state.qkv), rows_state.qkv, label="qkv")
            gdn.forward_rows_partial(states[name], rows_state, projected=projected)
            got = [p.reshape(TP, -1)[:, : ROWS * 640].reshape(TP, 20, 2, ROWS, 16) for p in _shards(packed)]
            got = [g.permute(3, 0, 1, 2, 4).reshape(ROWS, 2560) for g in got]
            errors = [_error(got[d], wants[d][0]) for d in range(TP)]
            rows_error = [round(_error(got[0][r], wants[0][0][r]), 5) for r in range(ROWS)]
            worst[name] = max(worst.get(name, 0.0), *errors)
            logger.info(f"RESULT pass {index} {name}: partial error {max(errors):.5f}, device 0 by row {rows_error}")
        write_accepted(accept)
        state = [w[1][accept] for w in wants]
        history = [w[2][accept + 1 : accept + 4] for w in wants]
    for name, rows_state in forms.items():
        gdn.materialize_rows_commit_free(states[name], rows_state)
        states[name].use_tile_order()
        got = _shards(states[name].recurrent)
        error = max(_error(got[d][0], state[d]) for d in range(TP))
        exact = all(torch.equal(h[0, 0, :3], history[d]) for d, h in enumerate(_shards(rows_state.history)))
        logger.info(f"RESULT {name}: materialized state error {error:.6f}, history exact {exact}")
        assert exact and error < 0.01
    assert worst["solve"] < max(0.02, 1.2 * worst["scan"]), worst

    def timed(name, reps=20):
        rows_state = forms[name]
        projected = upload(projection(), ttnn.bfloat16, 3, rows_state.qkv, ttnn.L1_MEMORY_CONFIG)
        gdn.seed_rows_commit_free(states[name], rows_state, accepted)

        def op():
            alias = ttnn.to_memory_config(projected, ttnn.L1_MEMORY_CONFIG) if False else projected
            gdn_rows_scan_run(rows_state, alias)

        def gdn_rows_scan_run(rows_state, tensor):
            release, gdn_rows_scan._release = gdn_rows_scan._release, lambda *t: release(
                *(x for x in t if x is not projected)
            )
            try:
                gdn.forward_rows_partial(states[name], rows_state, projected=tensor)
            finally:
                gdn_rows_scan._release = release

        op()
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(reps):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e6 / reps)
        ttnn.release_trace(mesh, trace)
        ttnn.deallocate(projected)
        logger.info(f"RESULT {name}: {statistics.median(times[1:]):.2f} us per program (min {min(times[1:]):.2f})")

    for _ in range(2):
        timed("scan")
        timed("solve")
