# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The pre group of a chip that computes Xa's payload for the 8 chips of a mesh column (program.py pre_row_units;
fused/layer_attn HY4_P1_QA_ROW), on ONE chip, against the 8 chips' own pre programs of today:

    test_row_equal   every tile of every slot (q_a's two, the pool tile, the statistic tile, on a full layer the 4
                     index-query tiles) and the chip's own gate tiles, bit for bit against the stand-alone
                     pre_program of the chip the slot stands for, on the same x
    test_row_time    traced, HY4_ROW_CALLS calls a trace: today's pre group in the layer's rectangle and the row
                     group (24 / 48 units), each also as its launch floor ("empty") and with the units' stamps
                     ("timing": the hub's release, every unit's us from its release to its last hand-over), the row
                     group with its gate units' streams held HY4_ROW_HOLDS us

The layer's forms: rectangles (0, 0) .. (3, 3), (0, 0) .. (4, 4), (0, 0) .. (4, 9) with the hub at (3, 3), whole-stream
rings, the fidelity of the run (HY4_PROJ_FIDELITY; the serving form: recommended). HY4_ROW_COLUMN: the mesh column
(default 2: its chips 2, 6, .., 30 hold every kind of pool column). On the mock the programs are compiled only.
Log lines start with HY4_ROW."""

import os
import re

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common.tracing import traced_ms
from models.experimental.hy4_preview.fused.moe.program import hub_tensor
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import program as P
from models.experimental.hy4_preview.fused.projections.tests.harness import FID_KW, FID_TAG, random_reference
from models.experimental.hy4_preview.fused.projections.tests.test_interface import pre_x

COLUMN = int(os.environ.get("HY4_ROW_COLUMN", "2"))
MESH_ROWS, MESH_COLS = 8, 4
HUB = (3, 3)
RECT_TODAY, RECT_SHARED, RECT_FULL = (0, 0, 3, 3), (0, 0, 4, 4), (0, 0, 4, 9)
# HY4_ROW_RECT=x0,y0,x1,y1: another rectangle for the shared layer's row group (it must hold the hub and 24 units)
if os.environ.get("HY4_ROW_RECT"):
    RECT_SHARED = tuple(int(v) for v in os.environ["HY4_ROW_RECT"].split(","))
FIRST_TILE = 32  # where the slots start in the hub's output buffer, in row tiles (the layer's: A_PRE_ROW)
SLOT_TILES = {False: 6, True: 10}  # Xa's slot: [q_a 2 | pool 1 | - 1 | statistic 2 (| index query 4)]
TRACE_REGION = 64 << 20
CYCLE_US = 1.0 / 1350
CALLS = int(os.environ.get("HY4_ROW_CALLS", "8"))
HOLDS = [float(v) for v in os.environ.get("HY4_ROW_HOLDS", "10,20").split(",") if v]


def shares_of(full, seed=0):
    """The shares of the column's 8 chips as the layer takes them (x arrives normalised: no gamma folded; every
    chip with a pool unit, zero weights where it has no pool column)."""
    ref, _, indexer = random_reference(seed, full)
    lw = L.layer_weights(ref.weights(), None, indexer.weights() if full else None)
    out = []
    for r in range(MESH_ROWS):
        w = dict(L.chip_weights(lw, r * MESH_COLS + COLUMN))
        w.setdefault("pool", torch.zeros(L.HIDDEN, L.TILE))
        out.append(w)
    return out


def cells(rect, n):
    x0, y0, x1, y1 = rect
    cores = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if (x, y) != HUB]
    assert n <= len(cores), (n, len(cores))
    return cores[:n]


class Buffers:
    """The hub's buffers as the caller's tensors on the hub core. The output buffer is read as WORDS: the statistic
    tiles in it are FP32, the others BF16."""

    def __init__(self, device, x_tiles, out_tiles, stat_tile=None):
        core = ttnn.CoreCoord(*HUB)
        z = lambda n, w: torch.zeros(n, w)
        self.x = hub_tensor(device, core, z(x_tiles, 2 * 16 * L.ROWS), ttnn.bfloat16)
        self.out = hub_tensor(device, core, torch.zeros(out_tiles, P.ROW_TILE // 4, dtype=torch.int32), ttnn.uint32)
        self.stat = None if stat_tile is not None else hub_tensor(device, core, z(1, 2 * 16 * L.ROWS), ttnn.float32)
        self.meta = hub_tensor(device, core, torch.zeros(1, L.META_IN_WORDS, dtype=torch.int32), ttnn.uint16)
        self.status = hub_tensor(device, core, torch.zeros(1, P.STATUS_WORDS, dtype=torch.int32), ttnn.uint32)
        self.addresses = {
            "x": self.x.buffer_address(),
            "out": self.out.buffer_address(),
            "stat": self.out.buffer_address() + stat_tile * P.ROW_TILE
            if stat_tile is not None
            else self.stat.buffer_address(),
            "meta": self.meta.buffer_address(),
            "status": self.status.buffer_address(),
        }

    def write(self, x, scale=None):
        host = ttnn.from_torch(L.to_row_tiles(x.float()), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.x)
        host = ttnn.from_torch(L.meta_words(scale), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.meta)

    def read(self):
        """(the output buffer's bytes per row tile [tiles, 512] uint8, status words)."""
        words = ttnn.to_torch(self.out).to(torch.int64).numpy().astype(np.uint32)
        status = [int(v) & 0xFFFFFFFF for v in ttnn.to_torch(self.status).flatten().tolist()]
        return words.reshape(-1, P.ROW_TILE // 4).view(np.uint8).reshape(-1, P.ROW_TILE), status


def bf16_tiles(raw, first, n):
    """Row tiles first .. first + n - 1 of the buffer's bytes as [8, 32 n] values."""
    t = torch.from_numpy(raw[first : first + n].copy().view(np.int16)).view(torch.bfloat16).float()
    return L.from_row_tiles(t.reshape(n, 2 * 16 * L.ROWS))


def f32_tile(raw, first):
    """The FP32 statistic tile at row tiles first, first + 1 as [8, 32] values."""
    t = torch.from_numpy(raw[first : first + 2].copy().reshape(-1).view(np.float32))
    return L.from_row_tiles(t.reshape(1, 2 * 16 * L.ROWS))


def today(device, w, full, **kw):
    """Today's pre group of one chip in the layer's rectangle (its hub buffers its own tensors)."""
    n = len(P.pre_units(w, gate_done=1))
    return P.pre_program(
        device, w, fmt="bfp8", gate_done=1, cores=cells(RECT_TODAY, n), hub=HUB, rect=RECT_TODAY, ring="all", **FID_KW, **kw
    )


def row_group(device, shares, full, hold_us=0.0, **kw):
    """The row group of the chip that stands for ``shares`` (its own share: the first), with caller's buffers."""
    slot = SLOT_TILES[full]
    units = P.pre_row_units(shares, shares[0], slot, FIRST_TILE, gate_done=1, gate_hold_us=hold_us)
    rect = RECT_FULL if full else RECT_SHARED
    out_tiles = FIRST_TILE + len(shares) * slot
    buffers = Buffers(device, P.PRE_X_TILES, out_tiles, stat_tile=FIRST_TILE + 4)
    op = P.ProjProgram(
        device,
        units,
        P.PRE_X_TILES,
        out_tiles,
        P.IDX_TILES * len(shares) if full else 0,
        fmt="bfp8",
        cores=cells(rect, len(units)),
        hub=HUB,
        rect=rect,
        hub_buffers=buffers.addresses,
        ring="all",
        act_unicast=True,
        **FID_KW,
        **kw,
    )
    return op, buffers


@pytest.mark.parametrize("full", [False, True], ids=["shared", "full"])
def test_row_equal(device, full):
    shares = shares_of(full)
    y, scale, x = pre_x()
    want = []
    for k, w in enumerate(shares):
        op = today(device, w, full)
        op.set_x(x)
        op.set_params(scale=scale)
        op()
        if not P.MOCK:
            out, stat, status = op.read()
            op.check_status(status)
            want.append((out, stat))
        for t in (op.weights, op.go, op.x, op.out, op.stat, op.meta, op.status):
            ttnn.deallocate(t)
    op, buffers = row_group(device, shares, full)
    buffers.write(x, scale=scale)
    op()
    if P.MOCK:
        logger.info(f"HY4_ROW equal{FID_TAG} {'full' if full else 'shared'}: {len(op.units)} units compiled on the mock")
        return
    raw, status = buffers.read()
    op.check_status(status)
    slot, T = SLOT_TILES[full], L.TILE
    bad = []
    for k, (out, stat) in enumerate(want):
        at = FIRST_TILE + k * slot
        pieces = {
            "q_a": (bf16_tiles(raw, at, 2), out[:, : 2 * T]),
            "pool": (bf16_tiles(raw, at + 2, 1), out[:, 2 * T : 3 * T]),
            "statistic": (f32_tile(raw, at + 4), stat),
        }
        if full:
            pieces["index query"] = (bf16_tiles(raw, at + 6, P.IDX_TILES), out[:, P.PRE_IDX * T : (P.PRE_IDX + P.IDX_TILES) * T])
        bad += [(k, name) for name, (got, ref) in pieces.items() if not torch.equal(got, ref)]
    gate = bf16_tiles(raw, P.PRE_GATE, P.PRE_GATE_TILES)
    own = want[0][0][:, P.PRE_GATE * T : (P.PRE_GATE + P.PRE_GATE_TILES) * T]
    if not torch.equal(gate, own):
        bad.append((0, "gate"))
    payload, gates = op.out_units_done(0), op.out_units_done(1)
    nonzero = sum(1 for out, _ in want if bool(out[:, 2 * T : 3 * T].abs().sum() > 0))
    logger.info(
        f"HY4_ROW equal{FID_TAG} {'full' if full else 'shared'} column {COLUMN}: {len(op.units)} units; {len(want)} slots "
        f"x {3 + int(full)} pieces + the gate against the chips' own programs: {'EQUAL IN EVERY BIT' if not bad else f'DIFFER {bad}'}; "
        f"slots with a pool column {nonzero}; done group 0 {payload}, group 1 {gates}"
    )
    assert not bad, bad
    assert payload[0] == payload[1] and gates == (8, 8)


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
@pytest.mark.parametrize("full", [False, True], ids=["shared", "full"])
def test_row_time(device, full):
    shares = shares_of(full)
    y, scale, x = pre_x()
    kind = "full" if full else "shared"
    variants = {"": [], "empty": [("HY4_EMPTY", "1")], "timing": [("HY4_TIMING", "1")]}

    def measure(tag, op, write, read_status):
        write()
        if P.MOCK:
            op()
            return
        t = traced_ms(device, op, calls=CALLS)
        status = read_status()
        line = (
            f"HY4_ROW time{FID_TAG} {kind} {tag} ({CALLS} a trace): {t['replay_ms'] * 1e3:.1f} us a call (rounds "
            f"{[round(v * 1e3, 1) for v in t['rounds_ms']]}), {len(op.units)} units, {op.weight_bytes / 1e6:.2f} MB of weights"
        )
        if "timing" in tag:
            groups = {}
            for u, c in zip(op.units, op.unit_cycles(status)):
                groups.setdefault(re.sub(r"[.\d]+$", "", u.name), []).append(c * CYCLE_US)
            line += (
                f"; hub release sent after {status[8] * CYCLE_US:.1f} us; units, us from their release to their last "
                f"hand-over (min / max): { {k: (round(min(v), 1), round(max(v), 1)) for k, v in groups.items()} }"
            )
        else:
            op.check_status(status)
        logger.info(line)

    for name, defines in variants.items():
        op = today(device, shares[0], full, defines=defines)
        measure(
            f"today {name}".strip(),
            op,
            lambda: (op.set_x(x), op.set_params(scale=scale)),
            lambda: op.read()[2],
        )
        for t in (op.weights, op.go, op.x, op.out, op.stat, op.meta, op.status):
            ttnn.deallocate(t)
    for hold in [0.0] + HOLDS:
        for name, defines in variants.items():
            if hold and name == "empty":
                continue
            op, buffers = row_group(device, shares, full, hold_us=hold, defines=defines)
            measure(
                f"row{f' gates held {hold:g} us' if hold else ''} {name}".strip(),
                op,
                lambda: buffers.write(x, scale=scale),
                lambda: buffers.read()[1],
            )
            for t in (op.weights, op.go, buffers.x, buffers.out, buffers.meta, buffers.status):
                ttnn.deallocate(t)
