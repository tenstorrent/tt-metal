# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a launch that did not end left in L1: the piece's hand-over words, its trail (RoutedExperts(probes=("trail",)):
where every data-movement RISC was) and its status words, read by a later device open through one L1 tensor that is
allocated over the whole worker grid and never written.

    leave(name, op, grid, ...)     before the launch: the addresses and the cores by role, as JSON
    run_dump(device)               after it, in the same job, from a test of its own that opens the device as the
                                   launch's test did (test_g50_chip.py test_dump, layer_mlp/tests/test_g50.py
                                   test_dump): reads the top of every core's L1 of one chip and logs the words by role

    pytest <file> -k "<the case that may stall> or test_dump"     (no -x: the dump runs after the failure)

A device open loads firmware below the allocatable L1 and does not clear the rest (TT_METAL_CLEAR_L1 is off), so the
words are what the cores last wrote. Log lines start with HY4_DUMP."""

import json
import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn

L1_TOP = 1536 * 1024
DUMP_DIR = Path(os.environ.get("HY4_DUMP_DIR", "generated/hy4_preview/logs/l1_dump"))
SPAN = int(os.environ.get("HY4_DUMP_BYTES", str(512 * 1024)))
MARKS = {
    0xA001: "hub: sending x", 0xA002: "hub: waiting for the router cores", 0xA003: "hub: union",
    0xA004: "hub: sending the meta page / release", 0xA005: "hub: released", 0xA0FF: "hub: MoE part ended",
    0xB001: "router BRISC: waiting for x", 0xB002: "router BRISC: x seen", 0xB003: "router BRISC: waiting for the score tile",
    0xB004: "router BRISC: waiting for the bias", 0xB005: "router BRISC: cutting", 0xB006: "router BRISC: waiting for lists",
    0xB007: "router BRISC: merging", 0xB008: "router BRISC: counting itself", 0xB0FF: "router BRISC: ended",
    0xC001: "reader: has its work list", 0xC002: "reader: waiting for packets", 0xC003: "reader: waiting for room",
    0xC004: "reader: streaming", 0xC005: "reader: all issued", 0xC006: "reader: all pushed", 0xC007: "reader: cut asked",
    0xC0FE: "reader: nothing to stream", 0xC0FF: "reader: ended",
    0xD001: "gate|up BRISC: waiting for the release", 0xD002: "gate|up BRISC: released", 0xD003: "gate|up BRISC: all handed",
    0xD0FF: "gate|up BRISC: ended",
    0xE001: "down BRISC: waiting for the release", 0xE002: "down BRISC: released", 0xE003: "down BRISC: waiting for output",
    0xE0FF: "down BRISC: ended",
    0xF001: "finisher BRISC: waiting for the release", 0xF002: "finisher BRISC: released", 0xF0FF: "finisher BRISC: ended",
    0x1000: "layer hub: waiting for x", 0x1001: "layer hub: MoE part", 0x1002: "layer hub: waiting for the down cores",
    0x1003: "layer hub: handing on", 0x10FF: "layer hub: ended",
}  # fmt: skip


def xy(cores):
    return [[c.x, c.y] for c in cores]


def leave(name, op, grid, extra=None):
    """Write <DUMP_DIR>/<name>.json: the op's addresses and its cores by role. extra: {label: address} of further
    16-word-per-core buffers (the transport's words), and anything else worth keeping."""
    out = {
        "grid": list(grid),
        "sync": op.sync.buffer_address(),
        "trail": op.trail.buffer_address() if "trail" in op.probes else None,
        "rowbuf": op.rowbuf.buffer_address() if op.router_rows else None,
        "status": op.status.buffer_address(),
        "roles": {
            "hub": xy([op.hub]),
            "router": xy(op.r_cores),
            "finisher": xy(op.fin),
            "gate|up": xy(op.all_g),
            "down": xy(op.all_d),
        },
        "extra": dict(extra or {}),
    }
    DUMP_DIR.mkdir(parents=True, exist_ok=True)
    (DUMP_DIR / f"{name}.json").write_text(json.dumps(out))
    logger.info(
        f"HY4_DUMP {name}: addresses left in {DUMP_DIR / (name + '.json')}: "
        + json.dumps({k: v for k, v in out.items() if k != "roles"})
    )
    return out


def read_l1(device, chip=0, span=SPAN):
    """(words [cores, span / 4] int64, the L1 address of word 0): the top ``span`` bytes of every worker core of a
    chip, through a tensor that is allocated first (so it is the top of L1) and never written."""
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    rows = span // 1024
    config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(crs, [rows, 256], ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = ttnn.allocate_tensor_on_device(
        ttnn.Shape([cores * rows, 256]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, config
    )
    tensors = ttnn.get_device_tensors(t)
    base = tensors[0].buffer_address()  # (the top of the allocatable L1 is L1_TOP less the device's l1_small region)
    logger.info(f"HY4_DUMP reading L1 {base:#x} .. {base + span:#x} of {cores} cores of chip {chip}")
    words = ttnn.to_torch(tensors[chip]).reshape(cores, span // 4).to(torch.int64) & 0xFFFFFFFF
    ttnn.deallocate(t)
    return words, base


def decode(name, words, base, info):
    gx = info["grid"][0]
    at = lambda core, address, n=16: [int(v) for v in words[core[1] * gx + core[0], (address - base) // 4 :][:n]]
    mark = lambda v: MARKS.get(v & 0xFFFF, hex(v)) + (f" [{v >> 16:#x}]" if v >> 16 else "")
    for role, cores in info["roles"].items():
        lines = []
        for c in cores:
            line = f"{tuple(c)} sync {[hex(v) for v in at(c, info['sync'], 8)]}"
            if info["trail"]:
                t = at(c, info["trail"])
                line += f" BRISC '{mark(t[0])}' aux {t[1]:#x} {t[2]:#x}; NCRISC '{mark(t[4])}' issued {t[5]} pushed {t[6]} aux {t[7]:#x}"
            lines.append(line)
        logger.info(f"HY4_DUMP {name} {role}: " + " | ".join(lines))
    hub = info["roles"]["hub"][0]
    logger.info(f"HY4_DUMP {name} status words on the hub: {[hex(v) for v in at(hub, info['status'], 16)]}")
    if info["rowbuf"]:
        tags = {
            tuple(c): [at(c, info["rowbuf"] + 112 * k + 96, 1)[0] for k in range(16)] for c in info["roles"]["router"]
        }
        logger.info(f"HY4_DUMP {name} row buffers' tags (8 receive slots, 8 send slots) per router core: {tags}")
    for label, spec in info["extra"].items():
        address, cores = spec
        logger.info(
            f"HY4_DUMP {name} {label}: " + " | ".join(f"{tuple(c)} {[hex(v) for v in at(c, address)]}" for c in cores)
        )


def run_dump(device):
    """Read what the launches named in HY4_DUMP_NAMES (default: every address file of the last hour) left on chip
    HY4_DUMP_CHIP (default 0) of ``device`` (opened as the launch's own test opens it: the same L1 layout)."""
    import time

    names = os.environ.get("HY4_DUMP_NAMES")
    files = (
        [DUMP_DIR / f"{n}.json" for n in names.split(",")]
        if names
        else [p for p in sorted(DUMP_DIR.glob("*.json")) if time.time() - p.stat().st_mtime < 3600]
    )
    if not files:
        pytest.skip(f"no address files in {DUMP_DIR}")
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        pytest.skip("needs the board")
    words, base = read_l1(device, int(os.environ.get("HY4_DUMP_CHIP", "0")))
    torch.save({"words": words.to(torch.int32), "base": base}, DUMP_DIR / "last_dump.pt")
    for f in files:
        decode(f.stem, words, base, json.loads(f.read_text()))
