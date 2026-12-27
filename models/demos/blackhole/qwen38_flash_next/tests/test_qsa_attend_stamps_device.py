# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""qsa_attend_select (the decode step's attention program) at a short and a 16K position: its traced cost per call in
context (a full-grid add before and after it) and its stage stamps (kernels/stamps.h: part reader / writer, max core,
merge reader / writer), median / max µs after the chip's first mark, for the part writer's per-element and run maxima
scans (QWEN38_QSA_ATTEND_RUN_MAXIMA) and the part and merge SFPU ops on the heads' rows or whole tiles
(QWEN38_QSA_ATTEND_ROW_SFPU), interleaved. Every output must equal the first one bit for bit.

Prints RESULT lines; measurement, not a gate."""

import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_attend as qa

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

CACHE = 32768
QG_FIRST = 8
QG_WIDTH = 3840
CALLS = 12


def _sharded(width: int, cores: int):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))})
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (32, width // cores), ttnn.ShardOrientation.ROW_MAJOR),
    )


def _traced_us(mesh, attend, prev_in) -> float:
    def step():
        prev = ttnn.add(prev_in, prev_in)
        out = attend()
        nxt = ttnn.add(out, out)
        for t in (prev, out, nxt):
            ttnn.deallocate(t)

    step()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(CALLS):
        step()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    start = time.perf_counter()
    for _ in range(5):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    us = (time.perf_counter() - start) / (5 * CALLS) * 1e6
    ttnn.release_trace(mesh, trace)
    return us


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 20_000_000}], indirect=True)
@pytest.mark.parametrize("position", [100, 16500])
def test_qsa_attend_stage_stamps(mesh_device, position, monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    qa.prepare(mesh_device)
    rng = torch.Generator().manual_seed(position)
    blocks = CACHE // 4
    complete = (position + 1) // 4
    rows = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=blocks)
    constants = qsa.qsa_row_constants()
    u32 = lambda t: upload(mesh_device, t.reshape(1, 1, 1, -1), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
    kv = upload(
        mesh_device,
        torch.randn(1, 1, CACHE, 512, generator=rng).to(torch.bfloat16),
        ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    q_host = torch.zeros(1, 32, 1, 512)
    q_host[0, :6, 0, 256:] = torch.randn(6, 256, generator=rng) * 2.0
    query = upload(mesh_device, q_host.to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    qg = upload(
        mesh_device,
        torch.randn(1, 1, 1, QG_WIDTH, generator=rng).to(torch.bfloat16),
        ttnn.bfloat16,
        memory_config=_sharded(QG_WIDTH, 8),
    )
    chosen = torch.randperm(max(complete, qa.SELECTION_BLOCKS), generator=rng)[: qa.SELECTION_BLOCKS]
    ids = u32(chosen)
    offsets, sentinel = u32(constants["block_offsets"]), u32(constants["sentinel_pad"])
    keep, fill = u32(rows["row_keep_bits"]), u32(rows["row_fill"])
    out_config = _sharded(qa.OUT_WIDTH, 8)
    prev_in = upload(mesh_device, torch.randn(1, 1, 32, 32 * 120, generator=rng).to(torch.bfloat16), ttnn.bfloat16)

    def attend():
        return qa.qsa_attend_select(
            query, qg, ids, offsets, sentinel, keep, fill, kv, memory_config=out_config, qg_first=QG_FIRST
        )

    outputs = {}
    knobs = {
        "head": ("1", "1", "1", "1"),
        "row_sfpu_off": ("1", "1", "1", "0"),
        "element": ("0", "0", "0", "0"),
    }
    for form in ("head", "row_sfpu_off", "element") + ("head", "row_sfpu_off") * 3:
        monkeypatch.setenv(qa.RUN_MAXIMA_ENV, knobs[form][0])
        monkeypatch.setenv(qa.NOC_FILL_ENV, knobs[form][1])
        monkeypatch.setenv(qa.FOLD_LANDING_ENV, knobs[form][2])
        monkeypatch.setenv(qa.ROW_SFPU_ENV, knobs[form][3])
        plain = attend()
        us = _traced_us(mesh_device, attend, prev_in)
        print(
            f"RESULT qsa_attend position {position} (complete blocks {complete}) form {form}: {us:.2f} us per call in context"
        )
        stamps = qa.stamp_buffer(mesh_device)
        qa.set_stamps(stamps)
        try:
            stamped = attend()
            ttnn.synchronize_device(mesh_device)
        finally:
            qa.set_stamps(None)
        for device, (a, b) in enumerate(zip(download_shards(plain), download_shards(stamped))):
            assert torch.equal(a, b), f"form {form}: stamped output differs, device {device}"
        reference = outputs.setdefault("first", download_shards(plain))
        for device, (a, b) in enumerate(zip(reference, download_shards(plain))):
            assert torch.equal(a, b), f"form {form}: output differs from the first form, device {device}"
        for device, report in enumerate(qa.read_stamps(stamps)):
            print(
                f"RESULT qsa_attend stamps position {position} form {form} dev{device} "
                + " | ".join(
                    f"{role} " + ",".join(f"{m:.1f}/{x:.1f}({n})" for m, x, n in marks)
                    for role, marks in report.items()
                )
            )
        for t in (plain, stamped, stamps):
            ttnn.deallocate(t)
    for t in (kv, query, qg, ids, offsets, sentinel, keep, fill, prev_in):
        ttnn.deallocate(t)
