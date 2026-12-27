# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The MoE half without its GR in context, one decode row, layer 0's real weights: the hidden gather -> split_routed
-> the output reduce-scatter, traced and timed per iteration (slope between two trace lengths), with split_routed's
stage stamps from device 0. Arms: the collectives (ttnn all_gather + move to L1 + reduce-scatter vs the row
collectives) and split_routed's variants (QWEN38_SPLIT_EARLY_ROUTE / _GU_STREAM). Every split_routed
variant must give the base variant's partial bit for bit.

Prints RESULT lines; measurement, not a gate."""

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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl
from models.demos.blackhole.qwen38_flash_next.ttnn.moe import EP_AXIS
from models.ttt_compat.tt.ccl import tt_all_reduce

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

LAYER_INDEX = 0
SHORT, LONG, REPS = 10, 60, 5
AICLK_MHZ = float(os.environ.get("AICLK_MHZ", "1350"))
KNOBS = (
    "QWEN38_SPLIT_EARLY_ROUTE",
    "QWEN38_SPLIT_GU_STREAM",
    "QWEN38_SPLIT_TWO_RISC_READS",
    "QWEN38_SPLIT_FAST_ROUTE",
    "QWEN38_SPLIT_X_QUARTER_FIRST",
    "QWEN38_SPLIT_IDS_FIRST",
    "QWEN38_ROW_RS_PACKED",
    "QWEN38_SPLIT_GU_ROWS_SFPU",
    "QWEN38_SPLIT_SHARED_GO_WRITER",
    "QWEN38_SPLIT_SCAN_TWO_RISC",
    "QWEN38_SPLIT_LEAN_TOPK",
    "QWEN38_SPLIT_KWAY_MERGE",
    "QWEN38_SPLIT_KWAY_REGS",
    "QWEN38_SPLIT_UNION_NET",
    "QWEN38_SPLIT_SFPU_ROW_ITER",
    "QWEN38_SPLIT_ROW_SPLIT",
    "QWEN38_SPLIT_GU_RUN_POP",
    "QWEN38_SPLIT_ROUND_PIPE",
)
# stage stamps (split_routed kernels/stamps.h) only with MOE_BENCH_STAMPS=1
WITH_STAMPS = os.environ.get("MOE_BENCH_STAMPS") == "1"
VARIANTS = (
    ("base", "000000000000000000"),
    ("head", "111111111111111100"),
    ("row_iter_off", "111111111111110100"),
    ("row_split_off", "111111111111111000"),
    ("gu_run_pop", "111111111111111110"),
    ("round_pipe", "111111111111111101"),
    ("run_pop_round_pipe", "111111111111111111"),
)
TIMING_ROUNDS = 5  # the row-collective variants' timings, interleaved


def _replay_ms(mesh, op, n: int) -> float:
    op()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        op()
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


def _per_iteration_us(mesh, op) -> float:
    return (_replay_ms(mesh, op, LONG) - _replay_ms(mesh, op, SHORT)) / (LONG - SHORT) * 1e3


def _stamp_lines(mesh, stamps) -> list[str]:
    devices = ttnn.to_torch(stamps, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0))
    lines = []
    for device, stamps_d in enumerate(devices):
        words = (stamps_d.reshape(-1).to(torch.int64) & 0xFFFFFFFF).reshape(12 * 10, 16)
        page = lambda x, y: words[y * 12 + x]
        helpers = [(x, y) for y in range(8) for x in range(8)]
        t0 = min(int(page(*c)[0]) for c in helpers)
        at = lambda c, word: ((int(page(*c)[word]) - t0) & 0xFFFFFFFF) / AICLK_MHZ

        def column(cores, word):
            values = [at(c, word) for c in cores if int(page(*c)[word])]
            return f"{statistics.median(values):.1f}/{max(values):.1f}" if values else "-"

        scans = [(x, 9) for x in range(8)]
        down = [(x, y) for y in range(8) for x in range(10)]
        gate_up = down[:50]
        shared = [(x, 8) for x in range(5)]
        per_scan = " ".join(
            f"{at(c, 1):.1f}/{at(c, 5):.1f}/{at(c, 12):.1f}/{at(c, 6):.1f}/{at(c, 13):.1f}/{at(c, 7):.1f}/{at(c, 2):.1f}/"
            f"{at(c, 3):.1f}"
            for c in scans
        )
        lines.append(
            f"dev {device}: router W {column(helpers, 1)} | hidden row {column(helpers, 9)} | partial sent "
            f"{column(helpers, 10)} | scan partials {column(scans, 1)} | logits {column(scans, 5)} | top-10 "
            f"{column(scans, 2)} | merged {column(scans[:1], 3)} | inputs {column(scans[:1], 4)} | published "
            f"{column(scans[:1], 11)} | record seen {column(down, 12)} | gu hidden rest {column(gate_up, 15)} | gate/up "
            f"W {column(gate_up, 7)} | shared sigmoid seen {column(shared, 13)} | shared h {column(shared, 14)} | "
            f"go {column(down, 13)} | out {column(down, 14)} || scan cores partials/logits/"
            f"writer open/reader col0/writer lists/reader lists in/top-10/sent-or-merged: {per_scan}"
        )
        # per gate/up core (logical x, y): record seen by its reader -> its eight runs landed
        per_core = " ".join(f"{x},{y}:{at((x, y), 6):.1f}>{at((x, y), 7):.1f}" for x, y in gate_up)
        lines.append(f"dev {device} gate/up cores record>landed: {per_core}")
        # per gate/up core: each run's landing in µs after the record seen (run r reads bank
        # (4 (g % 5 + 5 (r // 4)) + r % 4) % 8), from the streamed form's words 2-5
        if any(int(page(x, y)[2]) for x, y in gate_up):
            runs = lambda c: [((int(page(*c)[2 + r // 2]) >> (16 * (r & 1))) & 0xFFFF) / AICLK_MHZ for r in range(8)]
            per_run = " ".join(f"{x},{y}:" + ",".join(f"{v:.1f}" for v in runs((x, y))) for x, y in gate_up)
            lines.append(f"dev {device} gate/up runs landed after record: {per_run}")
    return lines


@run_for_blackhole()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
# the model's kernel-config ring (gdn_core.worker_l1_size(): + RING_GROWTH)
@pytest.mark.parametrize(
    "device_params",
    [{**DEVICE_PARAMS, "trace_region_size": 64 << 20, "worker_l1_size": 1_460_288 - 48 * 1024}],
    indirect=True,
)
def test_moe_half_stamps(tp_harness, monkeypatch):
    harness = tp_harness
    mesh = harness.mesh_device
    builder, layer = harness.build_layer(LAYER_INDEX)
    moe = layer.mlp
    assert moe.split and moe.rows == 1, "the bench times the expert-split MoE half for one decode row"
    weights = moe.weights
    stamps = fused.split_routed.stamps_tensor(mesh)
    generator = torch.Generator().manual_seed(4000)
    token = harness.upload_sharded(torch.randn((1, 1, 1, HIDDEN_SIZE), generator=generator).to(torch.bfloat16))
    dram = ttnn.DRAM_MEMORY_CONFIG

    with builder.expert_streamer.layer(LAYER_INDEX) as (packed_w0_w1, packed_w2):

        def packed(row_collectives):
            return row_ccl.packed_partial(mesh) if row_collectives and row_ccl.packed_input() else None

        def split(full, with_stamps=False, packed_rows=None):
            return fused.split_routed.split_routed(
                full,
                weights.split_router,
                packed_w0_w1,
                packed_w2,
                weights.split_shared_gate_up,
                weights.split_shared_down,
                banks=moe.split_banks,
                router_plan=weights.split_router_plan,
                stamps=stamps if with_stamps else None,
                packed=packed_rows,
            )

        def gather(row_collectives):
            if row_collectives:
                return moe._row_gather(token, ttnn.L1_MEMORY_CONFIG)
            full = ttnn.all_gather(token, dim=3, cluster_axis=EP_AXIS, memory_config=moe.hidden_act_memory_config)
            moved = ttnn.to_memory_config(full, ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(full)
            return moved

        def reduce(partial, row_collectives):
            if row_collectives:
                return moe._row_reduce_scatter(partial, packed=packed(row_collectives))
            return tt_all_reduce(
                partial,
                mesh,
                moe.tt_ccl,
                cluster_axis=0,
                dim=3,
                num_reduce_scatter_links=moe.tt_ccl.get_num_links(EP_AXIS),
                memory_config=dram,
                topology=moe.collective_topology,
            )

        def half(row_collectives, with_stamps=False):
            def step():
                full = gather(row_collectives)
                partial = split(full, with_stamps, packed(row_collectives))
                out = reduce(partial, row_collectives)
                ttnn.deallocate(full)
                if row_collectives:  # tt_all_reduce consumes its input
                    ttnn.deallocate(partial)
                ttnn.deallocate(out)

            return step

        def collectives_only(row_collectives):
            spare = ttnn.from_torch(
                torch.zeros(1, 1, 1, HIDDEN_SIZE),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=dram,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )

            def step():
                full = gather(row_collectives)
                partial = ttnn.add(spare, 0.0, memory_config=dram)
                out = reduce(partial, row_collectives)
                ttnn.deallocate(full)
                if row_collectives:
                    ttnn.deallocate(partial)
                ttnn.deallocate(out)

            return step

        def set_variant(bits):
            for knob, bit in zip(KNOBS, bits):
                monkeypatch.setenv(knob, bit)

        def partial_of_variant(bits):
            set_variant(bits)
            full = gather(True)
            partial = split(full)
            host = ttnn.to_torch(ttnn.get_device_tensors(partial)[0]).reshape(-1, HIDDEN_SIZE)[0].clone()
            ttnn.deallocate(full)
            ttnn.deallocate(partial)
            return host

        def half_output_of_variant(bits):
            set_variant(bits)
            full = gather(True)
            partial = split(full, packed_rows=packed(True))
            out = reduce(partial, True)
            got = [ttnn.to_torch(t).reshape(-1, HIDDEN_SIZE // 4)[0].clone() for t in ttnn.get_device_tensors(out)]
            for tensor in (full, partial, out):
                ttnn.deallocate(tensor)
            return got

        base_half = half_output_of_variant(VARIANTS[0][1])
        for name, bits in VARIANTS[1:]:
            got = half_output_of_variant(bits)
            for device, (g, r) in enumerate(zip(got, base_half)):
                assert torch.equal(g, r), f"MoE half {name}, device {device}: reduce-scatter output differs from base"
            logger.info(f"RESULT {name}: half output (row gather, split, row RS) bitwise equal to base on every device")

        reference = partial_of_variant(VARIANTS[0][1])
        for name, bits in VARIANTS[1:]:
            got = partial_of_variant(bits)
            assert torch.equal(got, reference), f"split_routed {name}: partial differs from the base variant"
            logger.info(f"RESULT {name}: partial bitwise equal to base")

        def rows_partials_of_variant(bits, rows):
            set_variant(bits)
            host = torch.randn((1, 1, rows, HIDDEN_SIZE), generator=torch.Generator().manual_seed(4100 + rows))
            full = ttnn.from_torch(
                host.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            partial = split(full)
            got = [ttnn.to_torch(t).reshape(-1, HIDDEN_SIZE)[:rows].clone() for t in ttnn.get_device_tensors(partial)]
            ttnn.deallocate(full)
            ttnn.deallocate(partial)
            return got

        for rows in (2, 3, 4, 5, 8):
            base = rows_partials_of_variant(VARIANTS[0][1], rows)
            for name, bits in VARIANTS[1:]:
                got = rows_partials_of_variant(bits, rows)
                for device, (g, r) in enumerate(zip(got, base)):
                    assert torch.equal(g, r), f"split_routed {name}, {rows} rows, device {device}: differs from base"
            logger.info(f"RESULT {rows} rows: every variant bitwise equal to base on every device")

        for row_collectives in (False, True):
            label = "row collectives" if row_collectives else "ttnn collectives"
            us = _per_iteration_us(mesh, collectives_only(row_collectives))
            logger.info(f"RESULT collectives only ({label}, with a 1-core add): {us:.2f} us per iteration")
        timed = [(False, VARIANTS[0])] + [(True, v) for _ in range(TIMING_ROUNDS) for v in VARIANTS]
        for row_collectives, (name, bits) in timed:
            set_variant(bits)
            label = "row collectives" if row_collectives else "ttnn collectives"
            us = _per_iteration_us(mesh, half(row_collectives))
            logger.info(f"RESULT half ({label}, {name}): {us:.2f} us per iteration")
            if WITH_STAMPS:
                half(row_collectives, with_stamps=True)()
                ttnn.synchronize_device(mesh)
                for stamp_line in _stamp_lines(mesh, stamps):
                    logger.info(f"RESULT stamps ({label}, {name}) us med/max from the first helper start: {stamp_line}")
    ttnn.deallocate(token)
    ttnn.deallocate(stamps)
