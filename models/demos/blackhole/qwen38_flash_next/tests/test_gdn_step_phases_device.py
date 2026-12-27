# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step``'s phase timeline on device: the kernels' profiler zones (reads, conv, l2 norms, gates, recurrence, o
exchange, gated norm, state write) and each RISC's kernel time, whole head per core against four column blocks.

Needs ``TT_METAL_DEVICE_PROFILER=1`` and ``QWEN38_FUSED_DEVICE_TEST=1``. The first test runs the launches; the profiler
writes its device log when that test's mesh closes, so the second test reads it, writes ``gdn_step_phases.json`` to
``$CASE_OUT`` (else the working directory) and prints one table per form (12 or 48 cores)."""

import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import dram_sharded_matmul_configs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_sfpu_rows as sr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or os.environ.get("TT_METAL_DEVICE_PROFILER") != "1",
    reason="requires a held four-chip mesh and the device profiler (the report test reads the log the first one wrote)",
)

DIES = MESH_SHAPE[1]
ITERATIONS = 12
# QWEN38_GDN_PHASES_SLICE=1: only the four-block form, with the slice-order state (SFPU recurrence)
SLICE = os.environ.get("QWEN38_GDN_PHASES_SLICE") == "1"


def _profile_csv() -> Path:
    root = os.environ.get("TT_METAL_PROFILER_DIR") or str(Path(os.environ["TT_METAL_HOME"]) / "generated" / "profiler")
    return Path(root) / ".logs" / "profile_log_device.csv"


def _zones(path: Path, skip_rows: int):
    """(device, core, risc, run, zone) -> [(start, end)] in cycles, and the chip clock in MHz."""

    lines = path.read_text().splitlines()
    mhz = 1350.0
    if "CHIP_FREQ[MHz]:" in lines[0]:
        mhz = float(lines[0].split("CHIP_FREQ[MHz]:")[1].split(",")[0])
    reader = csv.reader(lines[1:])
    header = [h.strip().lower() for h in next(reader)]

    def col(*names):
        for name in names:
            for i, h in enumerate(header):
                if h.startswith(name):
                    return i
        raise KeyError(names)

    c_dev, c_x, c_y, c_risc = col("pcie slot"), col("core_x"), col("core_y"), col("risc processor type")
    c_time, c_run, c_zone, c_type = col("time[cycles"), col("run host id"), col("zone name"), col("type")
    rows = list(reader)
    if len(rows) <= skip_rows:  # the file was rewritten, not appended
        skip_rows = 0
    open_zones, spans = {}, defaultdict(list)
    for index, row in enumerate(rows):
        if index < skip_rows or len(row) <= c_type:
            continue
        key = (
            row[c_dev].strip(),
            (row[c_x].strip(), row[c_y].strip()),
            row[c_risc].strip(),
            row[c_run].strip(),
            row[c_zone].strip(),
        )
        kind, t = row[c_type].strip(), int(row[c_time])
        if kind == "ZONE_START":
            open_zones[key] = t
        elif kind == "ZONE_END" and key in open_zones:
            spans[key].append((open_zones.pop(key), t))
    return spans, mhz, len(rows)


def _timeline(spans, mhz, runs):
    """Per zone (risc, name) over the given (device, run) keys: mean of the program-relative end (max over cores) and
    of the per-core duration; per run the program's first kernel start is time zero."""

    starts = defaultdict(lambda: float("inf"))
    for (dev, core, risc, run, zone), items in spans.items():
        if zone.endswith("-KERNEL") and (dev, run) in runs:
            for s, _ in items:
                starts[(dev, run)] = min(starts[(dev, run)], s)
    ends, durations = defaultdict(lambda: defaultdict(float)), defaultdict(list)
    for (dev, core, risc, run, zone), items in spans.items():
        if (dev, run) not in starts:
            continue
        for s, e in items:
            ends[(risc, zone)][(dev, run)] = max(ends[(risc, zone)][(dev, run)], (e - starts[(dev, run)]) / mhz)
            durations[(risc, zone)].append((e - s) / mhz)
    table = {}
    for key in sorted(durations, key=lambda k: statistics.mean(ends[k].values())):
        table[f"{key[0]}:{key[1]}"] = {
            "end_us": round(statistics.mean(ends[key].values()), 2),
            "duration_us_mean": round(statistics.mean(durations[key]), 2),
            "duration_us_max": round(max(durations[key]), 2),
            "samples": len(durations[key]),
        }
    return table


def _runs_by_width(spans):
    """(device, run) keys of gdn_step launches, grouped by the number of cores that ran its compute zones (12 = whole
    head per core, 48 = four blocks); each group's first launch per device (the compile run) is dropped."""

    cores = defaultdict(set)
    for dev, core, risc, run, zone in spans:
        if zone == "gdn-conv":
            cores[(dev, run)].add(core)
    groups = defaultdict(list)
    for key, used in cores.items():
        groups[len(used)].append(key)
    out = {}
    for width, keys in groups.items():
        first = {}
        for dev, run in keys:
            first[dev] = min(first.get(dev, run), run, key=lambda r: int(r) if r.isdigit() else r)
        out[width] = {key for key in keys if key[1] != first[key[0]]}
    return out


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_gdn_step_phases(mesh_device):
    out_config, _ = dram_sharded_matmul_configs(mesh_device, gs.VALUE_WIDTH, 2560, num_cores=16)
    rng = torch.Generator().manual_seed(5)

    def bf16(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    owned = []

    def own(tensor):
        owned.append(tensor)
        return tensor

    taps = [own(upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3)) for _ in range(4)]
    dt = own(upload(mesh_device, torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2, ttnn.float32, shard_dim=3))
    na = own(upload(mesh_device, -torch.rand(1, 1, 1, DIES * gs.HEADS, generator=rng), ttnn.float32, shard_dim=3))
    constants = own(gs.constant_tiles(mesh_device, dt, na))
    norm = own(upload(mesh_device, bf16(1, 1, 1, gs.HEAD_DIM), ttnn.bfloat16))
    state = torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05
    if SLICE:
        per_die = [sr.to_sfpu_layout(state[:, d * gs.HEADS : (d + 1) * gs.HEADS]) for d in range(DIES)]
        flat = torch.cat(per_die, dim=1).reshape(1, 1, DIES * sr.STATE_ROWS, sr.PAGE_WORDS)
        recurrent = own(upload(mesh_device, flat, ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, shard_dim=2))
    else:
        recurrent = own(upload(mesh_device, state, ttnn.float32, shard_dim=1))
    slots = [own(upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3)) for _ in range(4)]
    projected = own(
        upload(
            mesh_device,
            bf16(1, 1, 1, DIES * gs.PROJECTION_WIDTH),
            ttnn.bfloat16,
            shard_dim=3,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    )
    out = own(fp.allocate((1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_config))
    try:
        for split in (gs.SPLIT,) if SLICE else (1, gs.SPLIT):
            for _ in range(ITERATIONS + 1):  # the first launch compiles
                gs.run(projected, slots[:3], slots[3], taps, constants, norm, recurrent, out, split=split)
                ttnn.synchronize_device(mesh_device)
                ttnn.ReadDeviceProfiler(mesh_device)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


def test_gdn_step_phases_report():
    """The timeline from the device log the previous test's mesh wrote when it closed (the profiler writes it
    asynchronously at the final dump)."""

    path = _profile_csv()
    assert path.exists(), f"no device profiler log at {path}"
    spans, mhz, _ = _zones(path, 0)
    results = {}
    for width, runs in sorted(_runs_by_width(spans).items()):
        results[f"{width}cores"] = {"mhz": mhz, "launches": len(runs), "phases": _timeline(spans, mhz, runs)}
    target = Path(os.environ.get("CASE_OUT", ".")) / "gdn_step_phases.json"
    target.write_text(json.dumps(results, indent=2) + "\n")
    for name, result in results.items():
        print(
            f"\n{name}, {result['launches']} launches (clock {result['mhz']} MHz): zone, end us, duration mean / max us"
        )
        for zone, row in result["phases"].items():
            print(
                f"  {zone:32s} end {row['end_us']:8.2f}  dur {row['duration_us_mean']:8.2f} / {row['duration_us_max']:8.2f}"
            )
    assert all(result["phases"] for result in results.values()), "no profiler zones were read"
