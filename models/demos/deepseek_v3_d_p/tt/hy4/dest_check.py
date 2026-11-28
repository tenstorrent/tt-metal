# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host side of the fabric destination check (ttnn/cpp/ttnn/operations/ccl/common/kernels/hy4_fabric_dest_check.hpp).

The check is a compile-time switch of the mux client kernels, OFF by default. A job has it on when its environment
holds ``TT_METAL_MEASURE_DFB_INIT_TIME=1`` (the JIT build then defines DFB_INIT_TIMING_ENABLED for every kernel, a
Quasar-only define that the check's header takes as its switch; such a job compiles into a kernel cache directory of
its own). ``TT_METAL_WATCHER_DISABLE_PAUSE=1`` with it: a violation is recorded and the client goes on (observe).

``report`` reads every worker core's records with a program (a device that still runs programs); ``summary`` and
``assert_silent`` are what a test calls behind a good run. After a time-out no program runs: the records are at the
L1 address ``report`` prints (``mailbox``, the same on every worker core; 12 words a data-movement processor, BRISC
first), to be read with the debugger before the reset.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from loguru import logger

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
MAGIC = 0x44345948
PAGE_WORDS = 32
RECORD_WORDS = 12
FIELDS = (
    "magic",
    "polls",
    "last",
    "lowest",
    "highest",
    "floor",
    "violations",
    "value",
    "where",
    "semaphore",
    "observe",
)
REASONS = {1: "below the allocatable L1", 2: "at or past the end of L1", 3: "not 16-byte aligned"}
L1_END = 1536 * 1024
CHECK_DEFINES = [("HY4_FABRIC_DEST_CHECK", "1"), ("HY4_FABRIC_DEST_CHECK_OBSERVE", "1")]


def enabled() -> bool:
    """Whether this process's kernels are compiled with the check (the environment's switch)."""
    return os.environ.get("TT_METAL_MEASURE_DFB_INIT_TIME", "0") not in ("", "0")


def observing() -> bool:
    return os.environ.get("TT_METAL_WATCHER_DISABLE_PAUSE", "0") not in ("", "0")


def _dm():
    return ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)


def _cb(cores, index, size):
    return ttnn.CBDescriptor(
        total_size=size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.uint32, page_size=size)],
    )


def _run(io, program):
    if MOCK:
        ttnn.experimental.prepare_generic_op(io, program)
    else:
        ttnn.generic_op(io, program)


def report(device, clear: bool = False) -> list:
    """Per chip a list of per-core dicts {core: (x, y) logical, noc: (x, y), mailbox, l1_unreserved_start, map_end,
    records: [BRISC, NCRISC] each a dict of FIELDS or None if the processor ran no checked poll}. ``clear``: the
    records are zeroed behind the read. On the mock: the programs are compiled, [] is returned."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    page = 4 * PAGE_WORDS
    dram = ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([gx * gy, PAGE_WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, dram
    )
    aux = ttnn.allocate_tensor_on_device(ttnn.Shape([1, PAGE_WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, dram)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rt = ttnn.RuntimeArgs()
    for y in range(gy):
        for x in range(gx):
            rt[x][y] = [y * gx + x]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "dest_check_report.cpp"),
        core_ranges=cores,
        compile_time_args=[0, page, int(clear)],
        runtime_args=rt,
        common_runtime_args=[out.buffer_address()],
        config=_dm(),
    )
    _run([aux, out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[_cb(cores, 0, page + 64)]))
    chips = []
    if not MOCK:
        ttnn.synchronize_device(device)
        for t in ttnn.get_device_tensors(out):
            words = (ttnn.to_torch(t).reshape(gx * gy, PAGE_WORDS).to(torch.int64) & 0xFFFFFFFF).tolist()
            rows = []
            for p, w in enumerate(words):
                assert w[27] >> 16 == 0x4859, f"core page {p}: not written ({w[24:28]})"
                records = []
                for k in range(2):
                    r = w[k * RECORD_WORDS : (k + 1) * RECORD_WORDS]
                    records.append(dict(zip(FIELDS, r)) if r[0] == MAGIC else None)
                rows.append(
                    dict(
                        core=(p % gx, p // gx),
                        noc=(w[27] & 0xFF, (w[27] >> 8) & 0xFF),
                        mailbox=w[24],
                        l1_unreserved_start=w[25],
                        map_end=w[26],
                        records=records,
                        raw=w[: 2 * RECORD_WORDS],
                    )
                )
            chips.append(rows)
    ttnn.deallocate(out)
    ttnn.deallocate(aux)
    return chips


def violation_text(record: dict) -> str:
    where = record["where"]
    return (
        f"value 0x{record['value']:08x} ({REASONS.get(where >> 24, where >> 24)}), polled from L1 "
        f"0x{record['semaphore']:x} of the mux core at NoC ({(where >> 16) & 0xFF}, {(where >> 8) & 0xFF}) on NoC "
        f"{where & 0xFF}; {record['violations']} violation(s) in {record['polls']} polls"
    )


def summary(chips: list) -> dict:
    """Totals over the chips of a ``report``: client processors, polls, the range of the values, violations."""
    recs = [(c, row, k, r) for c, rows in enumerate(chips) for row in rows for k, r in enumerate(row["records"]) if r]
    out = dict(
        chips=len(chips),
        clients=len(recs),
        clients_per_chip=sorted({sum(1 for row in rows for r in row["records"] if r) for rows in chips}),
        polls=sum(r["polls"] for *_, r in recs),
        lowest=min((r["lowest"] for *_, r in recs), default=None),
        highest=max((r["highest"] for *_, r in recs), default=None),
        floors=sorted({r["floor"] for *_, r in recs}),
        observing=sorted({r["observe"] for *_, r in recs}),
        violations=[
            dict(chip=c, core=row["core"], processor=("BRISC", "NCRISC")[k], text=violation_text(r))
            for c, row, k, r in recs
            if r["violations"]
        ],
        mailbox=sorted({row["mailbox"] for rows in chips for row in rows}),
        l1_unreserved_start=sorted({row["l1_unreserved_start"] for rows in chips for row in rows}),
    )
    return out


def assert_silent(device, label: str, clear: bool = True, expect_polls: bool | None = None) -> dict:
    """Behind a good run: read the records, log the totals, fail on any violation. ``expect_polls`` (default: the
    environment's switch): also fail if no client polled at all (the check was not compiled in, or the run opened
    no connection to a mux in program-local L1)."""
    chips = report(device, clear=clear)
    if MOCK:
        return {}
    s = summary(chips)
    fmt = lambda v: None if v is None else f"0x{v:x}"
    logger.info(
        f"HY4_DEST_CHECK {label}: check {'ON' if enabled() else 'off'}{' (observe)' if observing() else ''}; "
        f"{s['chips']} chips, {s['clients']} client processors with a record ({s['clients_per_chip']} a chip), "
        f"{s['polls']} checked polls, values {fmt(s['lowest'])} .. {fmt(s['highest'])}, lower bound "
        f"{[fmt(f) for f in s['floors']]}, L1 end {fmt(L1_END)}; violations {len(s['violations'])}; the records' L1 "
        f"address {[fmt(m) for m in s['mailbox']]}, l1_unreserved_start {[fmt(m) for m in s['l1_unreserved_start']]}"
    )
    for v in s["violations"]:
        logger.error(f"HY4_DEST_CHECK {label}: chip {v['chip']} core {v['core']} {v['processor']}: {v['text']}")
    assert not s["violations"], s["violations"]
    if enabled() if expect_polls is None else expect_polls:
        assert s["polls"] > 0, "the check is on in the environment but no client recorded a poll"
    return s


def probe(device, value: int, publisher=(0, 0), client=(1, 0), semaphore_id: int = 0):
    """ONE chip-local program (no fabric): the core ``publisher`` publishes ``value`` (0: the address of an L1 buffer
    of its own) as a mux publishes its map's address; the core ``client`` polls it through the checked poll, built
    observing (it records and goes on; nothing is written through the value)."""
    dram = ttnn.DRAM_MEMORY_CONFIG
    aux = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, PAGE_WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, dram)
        for _ in range(2)
    ]
    core = lambda c: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c))])
    both = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in (publisher, client)])
    at = device.worker_core_from_logical_core(ttnn.CoreCoord(*publisher))
    kernels = []
    for c, args in ((publisher, [0, int(value), 0]), (client, [1, at.x, at.y])):
        rt = ttnn.RuntimeArgs()
        rt[c[0]][c[1]] = args
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "dest_check_probe.cpp"),
                core_ranges=core(c),
                compile_time_args=[0, semaphore_id],
                runtime_args=rt,
                common_runtime_args=[],
                config=_dm(),
                defines=CHECK_DEFINES,
            )
        )
    program = ttnn.ProgramDescriptor(
        kernels=kernels,
        semaphores=[ttnn.SemaphoreDescriptor(id=semaphore_id, core_ranges=both, initial_value=0)],
        cbs=[_cb(both, 0, 256)],
    )
    _run(aux, program)
    if not MOCK:
        ttnn.synchronize_device(device)
    for t in aux:
        ttnn.deallocate(t)
    return (at.x, at.y)
