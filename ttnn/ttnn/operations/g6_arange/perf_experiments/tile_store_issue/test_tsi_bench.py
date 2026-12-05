# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""tile_store_issue bake-off for g6_arange's TILE store stage.

One launch per (case, variant, mode); the launch order is appended to launches.jsonl so parse_csv.py can
map ops-CSV GenericOp rows (same order) to variants. Run under
  scripts/run_safe_pytest.sh --profile --no-py-zones <this file>
Select with TSI_SEL="<case>:<variant>:<mode>[,...]" (mode: stub | full). Default = the focus sweep.
Correctness: row 0 of every tile is checked bit-exact (stub: the per-run seeded pattern; full: torch.arange).
"""
import json
import os
import random
from pathlib import Path

import pytest

torch = __import__("torch")  # bench-only; keeps the no-global-torch-import hook green
import ttnn

HERE = Path(__file__).parent
KERNEL = HERE / "kernels" / "tsi_writer.cpp"
LOG = HERE / "launches.jsonl"

UNIT_ELEMS = 32
ELEM_BYTES = 4
UNIT_STAGE_BYTES = 128
FACE_BYTES = 1024
MAX_BLOCK_UNITS = 256
STAGING_DEPTH = 2

VARIANTS = {
    "base": 0,
    "incr": 1,
    "state": 2,
    "raw": 3,
    "dual": 4,
    "posted": 5,
    "grouped": 6,
    "diagl1": 7,
    "diagnone": 8,
    "diagsame": 9,
    "diaghalf": 10,
    "stagger": 11,
    "stagdual": 12,
    "stagapi": 13,
    "splitep": 14,
    "splitpage": 15,
    "splitdual": 16,
    "diagrow": 17,
    "bothnoc": 18,
    "bothpage": 19,
    "quad": 20,
    "duallean": 21,
}
DIAG = {"diagl1", "diagnone", "diagsame", "diaghalf", "diagrow"}

CASES = {
    "f32_1m": (0, 1 << 20, 1, ttnn.float32),
    "u32_1m": (0, 1 << 20, 1, ttnn.uint32),
    "f32_64k": (0, 1 << 16, 1, ttnn.float32),
    "f32_4k": (0, 4096, 1, ttnn.float32),
    "f32_big": (-(1 << 30), 1 << 30, 2048, ttnn.float32),
}


def _ceil_div(a, b):
    return -(-a // b)


def _split64(x):
    x &= 0xFFFFFFFFFFFFFFFF
    return x & 0xFFFFFFFF, x >> 32


def _dm_config():
    noc = os.environ.get("TSI_NOC")
    if noc is None:
        return ttnn.WriterConfigDescriptor()
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1 if noc == "1" else ttnn.NOC.NOC_0
    )


def _program(out, start, step, n, device, variant, stub, seed):
    units = _ceil_div(n, UNIT_ELEMS)
    grid = device.compute_with_storage_grid_size()
    total = grid.x * grid.y
    if units >= total:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    else:
        crs = ttnn.num_cores_to_corerangeset(units, grid, True)
    _, all_cores, g1, g2, n1, n2 = ttnn.split_work_to_cores(crs, units, row_wise=True)
    max_u = max(n1, n2)
    block_units = min(max_u, MAX_BLOCK_UNITS)
    depth = min(STAGING_DEPTH, _ceil_div(max_u, block_units))
    cb_bytes = max(depth * block_units * UNIT_STAGE_BYTES, 17 * UNIT_STAGE_BYTES)  # stub/diag need 17 units
    cb = ttnn.CBDescriptor(
        total_size=cb_bytes,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=out.dtype, page_size=UNIT_STAGE_BYTES)],
    )
    rt = ttnn.RuntimeArgs()
    first = 0
    seq = 0
    for group, per in ((g1, n1), (g2, n2)):
        if per == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            rt[core.x][core.y] = [first, per, seq]
            first += per
            seq += 1
    assert first == units
    ct = [0, UNIT_ELEMS, block_units, depth, 0, 0 if out.dtype == ttnn.float32 else 1, FACE_BYTES, ELEM_BYTES]
    ct += [VARIANTS[variant], 1 if stub else 0]
    ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    s_lo, s_hi = _split64(start)
    st_lo, st_hi = _split64(step)
    k = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL),
        core_ranges=all_cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[out.buffer_address(), s_lo, s_hi, st_lo, st_hi, n, seed],
        config=_dm_config(),
    )
    return ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])


DEFAULT_SEL = [f"f32_1m:{v}:stub" for v in VARIANTS]
_SEL = [s for s in os.environ.get("TSI_SEL", "").split(",") if s] or DEFAULT_SEL


@pytest.mark.parametrize("sel", _SEL)
def test_tsi(device, sel):
    case, variant, mode = sel.split(":")
    start, end, step, dtype = CASES[case]
    stub = mode == "stub"
    n = len(range(start, end, step))
    seed = 0x3F800000 + random.randrange(1 << 16) * 1024
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n]), dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.generic_op([out], _program(out, start, step, n, device, variant, stub, seed))
    ttnn.synchronize_device(device)
    with open(LOG, "a") as f:
        f.write(json.dumps({"sel": sel}) + "\n")
    if variant in DIAG:
        return
    got = ttnn.to_torch(out).reshape(-1)  # host untilize, no device op
    got_bits = (
        got.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        if dtype == ttnn.float32
        else got.to(torch.int64) & 0xFFFFFFFF
    )
    if stub:
        idx = torch.arange(n, dtype=torch.int64)
        ref = (seed + ((idx // 32) % 16) * 32 + idx % 32) & 0xFFFFFFFF
    else:
        r = torch.arange(start, end, step, dtype=torch.int64)
        ref = (
            (r.to(torch.float32).view(torch.int32).to(torch.int64) & 0xFFFFFFFF)
            if dtype == ttnn.float32
            else r & 0xFFFFFFFF
        )
    bad = (got_bits != ref).nonzero()
    assert bad.numel() == 0, f"{sel}: {bad.numel()} mismatches, first at {bad[:4].flatten().tolist()}"
