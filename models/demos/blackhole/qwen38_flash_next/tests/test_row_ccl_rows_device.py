# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The row collectives (ttnn/fused/row_ccl) on the MTP verify's rows: 1..4 rows against the ttnn collectives the
verify MoE runs (the gather and tt_all_reduce, bitwise on the valid rows from 2 rows on), then the verify MoE half with
QWEN38_MTP_ROW_CCL on and off (bitwise on the real rows, timed, traced). Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, HIDDEN_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
    EP_AXIS,
    SUPPORTED_ROWS,
    Qwen38TTNNMoE,
    Qwen38TTNNMoESyncPolicy,
)
from models.ttt_compat.tt.ccl import tt_all_reduce

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

LAYER_INDEX = 0
SHORT, LONG, REPS = 8, 40, 5
LOCAL = HIDDEN_SIZE // MESH_SHAPE[1]
TILE_ROWS = 32


def _replay_ms(mesh, op, n: int) -> float:
    op()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(n):
            op()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(REPS):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e3)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


def _us(mesh, op) -> float:
    return (_replay_ms(mesh, op, LONG) - _replay_ms(mesh, op, SHORT)) / (LONG - SHORT) * 1e3


def _report(label: str, mesh, op) -> float:
    try:
        us = _us(mesh, op)
    except Exception as error:  # one failing form must not hide the others' numbers
        logger.info(f"RESULT {label}: FAILED {type(error).__name__}: {str(error)[:300]}")
        return float("nan")
    logger.info(f"RESULT {label}: {us:.2f} us per instance")
    return us


def _replicated(mesh, host, memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _per_device(mesh, hosts, dtype=ttnn.bfloat16):
    """Device d holds hosts[d] (stacked on dim 0 and sharded back out)."""
    return ttnn.from_torch(
        torch.cat(hosts, dim=0),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 0)),
    )


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 96 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_verify_row_ccl(tp_harness, monkeypatch):
    """row_ccl on 1..ROWS_MAX rows against the ttnn collectives the verify MoE runs (bitwise on the valid rows), then
    the verify MoE half with QWEN38_MTP_ROW_CCL on and off: bitwise on the real rows, timed."""

    harness = tp_harness
    mesh = harness.mesh_device
    row_ccl = fused.row_ccl
    row_ccl.prepare(mesh)
    builder, layer = harness.build_layer(LAYER_INDEX)
    decode_moe = layer.mlp
    weights = decode_moe.weights
    generator = torch.Generator().manual_seed(4300)
    dram = ttnn.DRAM_MEMORY_CONFIG
    owned = []

    def shards(tensor, rows):
        return [ttnn.to_torch(t).to(torch.float32)[..., :rows, :].clone() for t in ttnn.get_device_tensors(tensor)]

    def ttnn_reduce(partial):
        local = ttnn.add(partial, 0.0, memory_config=dram)
        return tt_all_reduce(
            local,
            mesh,
            decode_moe.tt_ccl,
            cluster_axis=0,
            dim=3,
            num_reduce_scatter_links=decode_moe.tt_ccl.get_num_links(EP_AXIS),
            memory_config=dram,
            topology=decode_moe.collective_topology,
        )

    for rows in range(1, row_ccl.ROWS_MAX + 1):
        for trial in range(3):
            hidden = harness.upload_sharded(torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator))
            partials = [
                torch.randn((1, 1, rows, HIDDEN_SIZE), generator=generator)
                * torch.pow(2.0, torch.randint(-6, 7, (1, 1, rows, HIDDEN_SIZE), generator=generator).float())
                for _ in range(MESH_SHAPE[1])
            ]
            partial = _per_device(mesh, [p.to(torch.bfloat16) for p in partials])
            owned += [hidden, partial]
            want = shards(ttnn.all_gather(hidden, dim=3, cluster_axis=EP_AXIS, memory_config=dram), rows)
            for config, label in ((ttnn.L1_MEMORY_CONFIG, "L1"), (dram, "DRAM")):
                got = shards(row_ccl.row_gather(hidden, config), rows)
                for device, (g, w) in enumerate(zip(got, want)):
                    assert torch.equal(g, w), f"row_gather {rows} rows -> {label}, device {device}, trial {trial}"
            want = shards(ttnn_reduce(partial), rows)
            got = shards(row_ccl.row_reduce_scatter(partial), rows)
            mismatches = [int((g != w).sum()) for g, w in zip(got, want)]
            logger.info(f"RESULT row_reduce_scatter {rows} rows trial {trial} vs tt_all_reduce mismatches {mismatches}")
            if rows > 1:
                assert not any(mismatches), f"row_reduce_scatter {rows} rows differs from tt_all_reduce: {mismatches}"
        logger.info(f"RESULT row_ccl {rows} rows: gather bitwise; reduce-scatter checked")

    with builder.expert_streamer.layer(LAYER_INDEX) as (packed_w0_w1, packed_w2):
        instances = {}
        for knob in ("0", "1"):
            monkeypatch.setenv("QWEN38_MTP_ROW_CCL", knob)
            instances[knob] = Qwen38TTNNMoE(
                decode_moe.mesh_device,
                decode_moe.mesh_contract,
                weights,
                tt_ccl=decode_moe.tt_ccl,
                collective_topology=decode_moe.collective_topology,
                rows=4,
                synchronization_policy=Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC,
                admitted_rows=SUPPORTED_ROWS,
            )
        assert instances["0"]._row_gather is None and instances["1"]._row_gather is not None
        decode_moe.synchronization_policy = Qwen38TTNNMoESyncPolicy.RESIDENT_ASYNC
        tile = harness.upload_sharded(torch.randn((1, 1, TILE_ROWS, HIDDEN_SIZE), generator=generator))
        landing = harness.upload_sharded(torch.zeros((1, 1, 4, HIDDEN_SIZE)))
        owned += [tile, landing]

        def half(moe):
            if moe is None:  # the row collectives on the tile itself: no slice, no pad
                return instances["1"].forward(tile, packed_w0_w1, packed_w2, tile_io=True).hidden_sharded
            if moe == "unpacked":  # the same, the reduce-scatter packing the partial itself
                monkeypatch.setenv("QWEN38_ROW_RS_PACKED", "0")
                out = instances["1"].forward(tile, packed_w0_w1, packed_w2, tile_io=True).hidden_sharded
                monkeypatch.delenv("QWEN38_ROW_RS_PACKED")
                return out
            ttnn.slice(tile, (0, 0, 0, 0), (1, 1, 4, LOCAL), output_tensor=landing)
            out = moe.forward(landing, packed_w0_w1, packed_w2).hidden_sharded
            ttnn.pad(out, [(0, 0), (0, 0), (0, TILE_ROWS - 4), (0, 0)], 0.0, memory_config=dram)  # a view of out
            return out

        def padded_rows(moe):
            out = half(moe)
            host = [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(out)]
            ttnn.deallocate(out)
            return host

        assert instances["1"].tile_io and not instances["0"].tile_io
        instances["tile"] = None
        instances["tile_unpacked"] = "unpacked"
        outputs = {knob: padded_rows(moe) for knob, moe in instances.items()}
        for form in ("1", "tile", "tile_unpacked"):
            for device, (off, on) in enumerate(zip(outputs["0"], outputs[form])):
                assert torch.equal(
                    off[..., :4, :], on[..., :4, :]
                ), f"MoE half {form} rows 0-3 differ on device {device}"
        assert tuple(outputs["tile"][0].shape[-2:]) == (TILE_ROWS, LOCAL)
        logger.info(
            "RESULT verify MoE half 4 rows: row_ccl (sliced, and on the tile) bitwise equal to ttnn on rows 0-3"
        )
        # one row on the tile (the draft rows' instance): the decode MoE's row collectives
        one = harness.upload_sharded(torch.zeros((1, 1, 1, HIDDEN_SIZE)))
        owned.append(one)
        ttnn.slice(tile, (0, 0, 0, 0), (1, 1, 1, LOCAL), output_tensor=one)
        sliced = decode_moe.forward(one, packed_w0_w1, packed_w2).hidden_sharded
        on_tile = decode_moe.forward(tile, packed_w0_w1, packed_w2, tile_io=True).hidden_sharded
        for device, (a, b) in enumerate(zip(ttnn.get_device_tensors(sliced), ttnn.get_device_tensors(on_tile))):
            ha, hb = ttnn.to_torch(a).to(torch.float32), ttnn.to_torch(b).to(torch.float32)
            assert torch.equal(ha[..., :1, :], hb[..., :1, :]), f"one-row MoE on the tile differs on device {device}"
        ttnn.deallocate(sliced)
        ttnn.deallocate(on_tile)
        logger.info("RESULT decode MoE 1 row on the tile: bitwise equal to the sliced row")

        def timed(moe):
            def step():
                ttnn.deallocate(half(moe))

            return step

        for round_ in range(3):
            for knob, moe in instances.items():
                _report(f"verify MoE half 4 rows QWEN38_MTP_ROW_CCL={knob} (round {round_})", mesh, timed(moe))
        # the counters keep running across the replays: one more eager check
        outputs = {knob: padded_rows(moe) for knob, moe in instances.items()}
        for form in ("1", "tile", "tile_unpacked"):
            for device, (off, on) in enumerate(zip(outputs["0"], outputs[form])):
                assert torch.equal(
                    off[..., :4, :], on[..., :4, :]
                ), f"after the replays: {form} differs on device {device}"
        logger.info("RESULT after trace replays: still bitwise")

    rows4 = harness.upload_sharded(torch.randn((1, 1, 4, HIDDEN_SIZE), generator=generator))
    partial4 = _replicated(mesh, torch.randn((1, 1, 4, HIDDEN_SIZE), generator=generator))
    owned += [rows4, partial4]
    _report("row_gather 4 rows -> L1", mesh, lambda: ttnn.deallocate(row_ccl.row_gather(rows4, ttnn.L1_MEMORY_CONFIG)))
    _report("row_reduce_scatter 4 rows", mesh, lambda: ttnn.deallocate(row_ccl.row_reduce_scatter(partial4)))
    _report(
        "ttnn all_gather 4 rows -> L1",
        mesh,
        lambda: ttnn.deallocate(
            ttnn.all_gather(rows4, dim=3, cluster_axis=EP_AXIS, memory_config=ttnn.L1_MEMORY_CONFIG)
        ),
    )
    _report("tt_all_reduce 4 rows (+ 1 add)", mesh, lambda: ttnn.deallocate(ttnn_reduce(partial4)))
    for tensor in owned:
        ttnn.deallocate(tensor)


@run_for_blackhole()
@pytest.mark.timeout(900)
def _bf16_steps(actual: torch.Tensor, expected: torch.Tensor) -> int:
    a = actual.to(torch.bfloat16).view(torch.int16).to(torch.int64)
    e = expected.to(torch.bfloat16).view(torch.int16).to(torch.int64)
    return int((a - e).abs().max())


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
def test_tile_reduce_scatter_rows(mesh_device):
    """The verify GDN's out-proj reduce-scatter: ttnn.reduce_scatter of a 32-row bf16 partial (L1 width-sharded as the
    out-proj leaves it, and DRAM) against the row reduce-scatter of its first 1..4 rows into a 32-row tile: bitwise on
    those rows; both timed."""

    mesh = mesh_device
    fused.row_ccl.prepare(mesh)
    generator = torch.Generator().manual_seed(4800)
    dram = ttnn.DRAM_MEMORY_CONFIG
    width_sharded = ttnn.create_sharded_memory_config(
        (TILE_ROWS, HIDDEN_SIZE // 16),
        ttnn.CoreGrid(x=8, y=2),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    owned = []
    for config, label in ((width_sharded, "L1 width-sharded"), (dram, "DRAM")):
        partials = [
            torch.randn((1, 1, TILE_ROWS, HIDDEN_SIZE), generator=generator)
            * torch.pow(2.0, torch.randint(-6, 7, (1, 1, TILE_ROWS, HIDDEN_SIZE), generator=generator).float())
            for _ in range(MESH_SHAPE[1])
        ]
        partial = ttnn.to_memory_config(_per_device(mesh, [p.to(torch.bfloat16) for p in partials]), config)
        owned.append(partial)
        want = [
            ttnn.to_torch(t).to(torch.float32)
            for t in ttnn.get_device_tensors(
                ttnn.reduce_scatter(partial, dim=3, cluster_axis=1, memory_config=dram, topology=ttnn.Topology.Linear)
            )
        ]
        for rows in (4, 1, 2, 3):
            out = fused.row_ccl.row_reduce_scatter(partial, rows=rows, out_rows=TILE_ROWS)
            got = [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(out)]
            ttnn.deallocate(out)
            assert tuple(got[0].shape[-2:]) == (TILE_ROWS, HIDDEN_SIZE // MESH_SHAPE[1])
            mismatches = [int((g[..., :rows, :] != w[..., :rows, :]).sum()) for g, w in zip(got, want)]
            logger.info(
                f"RESULT tile reduce-scatter {label} rows {rows}: mismatches vs ttnn.reduce_scatter {mismatches}"
            )
            if rows > 1:
                assert not any(mismatches), f"{label}, {rows} rows: {mismatches}"
        # the QSA verify's output chain (fp32 partials, fp32 reduce-scatter, bf16) against the fp32 rank-order rows
        widened = ttnn.typecast(ttnn.to_memory_config(partial, dram), ttnn.float32, memory_config=dram)
        summed = ttnn.reduce_scatter(widened, dim=3, cluster_axis=1, memory_config=dram, topology=ttnn.Topology.Linear)
        chain = ttnn.typecast(summed, ttnn.bfloat16, memory_config=dram)
        want_fp32 = [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(chain)]
        for tensor in (widened, summed, chain):
            ttnn.deallocate(tensor)
        for rows in (4, 1, 2, 3):
            out = fused.row_ccl.row_reduce_scatter(partial, rows=rows, out_rows=TILE_ROWS, fp32_sum=True)
            got = [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(out)]
            ttnn.deallocate(out)
            mismatches = [int((g[..., :rows, :] != w[..., :rows, :]).sum()) for g, w in zip(got, want_fp32)]
            steps = max(_bf16_steps(g[..., :rows, :], w[..., :rows, :]) for g, w in zip(got, want_fp32))
            logger.info(
                f"RESULT tile reduce-scatter fp32 {label} rows {rows}: mismatches vs the fp32 chain {mismatches} "
                f"max bf16 steps {steps}"
            )
        _report(
            f"row_reduce_scatter fp32 4 of 32 rows {label}",
            mesh,
            lambda: ttnn.deallocate(
                fused.row_ccl.row_reduce_scatter(partial, rows=4, out_rows=TILE_ROWS, fp32_sum=True)
            ),
        )
        _report(
            f"ttnn.reduce_scatter 32-row {label}",
            mesh,
            lambda: ttnn.deallocate(
                ttnn.reduce_scatter(partial, dim=3, cluster_axis=1, memory_config=dram, topology=ttnn.Topology.Linear)
            ),
        )
        _report(
            f"row_reduce_scatter 4 of 32 rows {label}",
            mesh,
            lambda: ttnn.deallocate(fused.row_ccl.row_reduce_scatter(partial, rows=4, out_rows=TILE_ROWS)),
        )
    for tensor in owned:
        ttnn.deallocate(tensor)
