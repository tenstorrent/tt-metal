# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the row collectives (ttnn/fused/row_ccl): the slot protocol of ``kernels/row_ccl.h`` under
random schedules, the packed-row layout through the reduce-scatter's two-page sum, and the kernels' argument wiring.

Standard library and numpy only (no ttnn), so it also runs off the box."""

from __future__ import annotations

import random
import re
from collections import deque
from pathlib import Path

import numpy as np
import pytest

DEVICES = 4
TILE = 32
FACE = 16
SLICE_TILES = 20
PACKED_TILE_BYTES = 128
FACE1_OFFSET = FACE * FACE * 2
TILE_BYTES = TILE * TILE * 2
SLOT_BYTES = SLICE_TILES * PACKED_TILE_BYTES
FUSED = Path(__file__).resolve().parents[1] / "ttnn" / "fused" / "row_ccl"


# ------------------------------------------------------------------ the slot protocol


class _Device:
    """One hub core running its calls (``kinds``: True for a reduce-scatter, False for a gather) on the shared slots as
    row_ccl.h orders them: send this call's packets, wait for the parity counter, read every slot (one step per slot),
    advance the call counter."""

    def __init__(self, rank: int, kinds: tuple[bool, ...]) -> None:
        self.rank = rank
        self.calls = len(kinds)
        self.kinds = kinds
        self.slots = {(p, q): None for p in range(2) for q in range(DEVICES)}
        self.data = [0, 0]
        self.call = 0
        self.phase = "send"
        self.read = 0
        self.seen = []

    def payload(self, call: int, dst: int):
        # the gather sends one row to everyone; the reduce-scatter sends each owner its own slice
        return (call, self.rank, dst if self.kinds[call] else None)


def _run(seed: int, kinds: tuple[bool, ...]) -> list[_Device]:
    rng = random.Random(seed)
    devices = [_Device(r, kinds) for r in range(DEVICES)]
    links = {(a, b): deque() for a in range(DEVICES) for b in range(DEVICES) if a != b}  # per-pair FIFO
    while True:
        moves = []
        for d in devices:
            if d.call == d.calls:
                continue
            if d.phase == "send":
                moves.append(("send", d))
            elif d.phase == "wait" and d.data[d.call & 1] >= (DEVICES - 1) * (d.call // 2 + 1):
                moves.append(("read", d))
            elif d.phase == "read":
                moves.append(("read", d))
        moves += [("deliver", pair) for pair, queue in links.items() if queue]
        if not moves:
            break
        kind, who = rng.choice(moves)
        if kind == "send":
            parity = who.call & 1
            who.slots[(parity, who.rank)] = who.payload(who.call, who.rank)
            for peer in range(DEVICES):
                if peer != who.rank:
                    links[(who.rank, peer)].append((parity, who.rank, who.payload(who.call, peer)))
            who.phase = "wait"
        elif kind == "read":
            parity = who.call & 1
            q = who.read
            value = who.slots[(parity, q)]
            expected = (who.call, q, who.rank if kinds[who.call] else None)
            assert value == expected, (seed, who.rank, who.call, q, value)
            who.read += 1
            who.phase = "read"
            if who.read == DEVICES:
                who.seen.append(who.call)
                who.call, who.read, who.phase = who.call + 1, 0, "send"
        else:
            parity, src, value = links[who].popleft()
            dst = devices[who[1]]
            dst.slots[(parity, src)] = value
            dst.data[parity] += 1
    return devices


# gathers only, reduce-scatters only, and both kinds interleaved on the one slot buffer as the decode body calls them
@pytest.mark.parametrize(
    "kinds",
    [(False,) * 9, (True,) * 9, (False, True, True, False, True, False, False, True, True)],
    ids=["gather", "reduce_scatter", "interleaved"],
)
def test_slots_are_never_overwritten_while_read_under_random_schedules(kinds: tuple[bool, ...]) -> None:
    for seed in range(400):
        devices = _run(seed, kinds)
        assert all(d.seen == list(range(9)) for d in devices), seed
        # no counter is ever reset: each parity counts (devices - 1) arrivals per call of its parity
        assert all(d.data == [(DEVICES - 1) * 5, (DEVICES - 1) * 4] for d in devices), seed


def test_one_parity_alone_would_be_unsafe() -> None:
    # the second parity half is what makes the protocol safe: with one slot set and one counter a fast peer's next
    # call overwrites a slot before it is read under some schedule
    def run_single(seed: int) -> bool:
        rng = random.Random(seed)
        slots = [[None] * DEVICES for _ in range(DEVICES)]
        data = [0] * DEVICES
        call, read, phase = [0] * DEVICES, [0] * DEVICES, ["send"] * DEVICES
        links = {(a, b): deque() for a in range(DEVICES) for b in range(DEVICES) if a != b}
        for _ in range(4000):
            moves = [("send", r) for r in range(DEVICES) if phase[r] == "send" and call[r] < 6]
            moves += [
                ("read", r)
                for r in range(DEVICES)
                if phase[r] == "read" or (phase[r] == "wait" and data[r] >= (DEVICES - 1) * (call[r] + 1))
            ]
            moves += [("deliver", p) for p, q in links.items() if q]
            if not moves:
                return False
            kind, who = rng.choice(moves)
            if kind == "send":
                slots[who][who] = (call[who], who)
                for peer in range(DEVICES):
                    if peer != who:
                        links[(who, peer)].append((who, (call[who], who)))
                phase[who] = "wait"
            elif kind == "read":
                if slots[who][read[who]] != (call[who], read[who]):
                    return True
                read[who] += 1
                phase[who] = "read"
                if read[who] == DEVICES:
                    call[who], read[who], phase[who] = call[who] + 1, 0, "send"
            else:
                src, value = links[who].popleft()
                slots[who[1]][src] = value
                data[who[1]] += 1
        return False

    assert any(run_single(seed) for seed in range(400))


# ------------------------------------------------------------------ the packed row through the two-page sum


def _tile_bytes_of_row(row: np.ndarray) -> np.ndarray:
    """A bf16 tile (as uint16 words, face order) whose row 0 is ``row`` (32 values) and other rows are noise."""

    tile = np.random.default_rng(len(row)).integers(0, 1 << 16, size=(TILE, TILE), dtype=np.uint16)
    tile[0] = row
    faces = [tile[:FACE, :FACE], tile[:FACE, FACE:], tile[FACE:, :FACE], tile[FACE:, FACE:]]
    return np.concatenate([f.reshape(-1) for f in faces])


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    bits = values.astype(np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def _bf16_values(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _pack(tiles: list[np.ndarray]) -> np.ndarray:
    """row_ccl.h pack_row: face rows at 128 t and 128 t + 64 (bytes), the gaps left as noise."""

    packed = np.random.default_rng(7).integers(0, 1 << 16, size=SLOT_BYTES // 2, dtype=np.uint16)
    for t, words in enumerate(tiles):
        base = t * PACKED_TILE_BYTES // 2
        packed[base : base + FACE] = words[:FACE]
        packed[base + 32 : base + 32 + FACE] = words[FACE1_OFFSET // 2 : FACE1_OFFSET // 2 + FACE]
    return packed


def test_packed_rows_sum_position_wise_into_the_reduce_scatter_row() -> None:
    rng = np.random.default_rng(20261107)
    partial = _bf16_values(_bf16_bits(rng.normal(size=(DEVICES, DEVICES * SLICE_TILES * TILE)).astype(np.float32)))
    assert 2 * TILE_BYTES >= SLOT_BYTES  # a packed row fits the two tile pages compute sums
    for owner in range(DEVICES):
        pages = []
        for rank in range(DEVICES):
            row = partial[rank, owner * SLICE_TILES * TILE : (owner + 1) * SLICE_TILES * TILE]
            tiles = [_tile_bytes_of_row(_bf16_bits(row[t * TILE : (t + 1) * TILE])) for t in range(SLICE_TILES)]
            slot = np.zeros(2 * TILE_BYTES // 2, dtype=np.uint16)
            slot[: SLOT_BYTES // 2] = _pack(tiles)
            pages.append(_bf16_values(slot))
        # the SFPU sum in rank order in fp32, one rounding at the pack
        total = pages[0].astype(np.float32)
        for page in pages[1:]:
            total = (total + page).astype(np.float32)
        summed = _bf16_bits(total)
        out = np.concatenate(
            [
                np.concatenate(
                    [
                        summed[t * PACKED_TILE_BYTES // 2 : t * PACKED_TILE_BYTES // 2 + FACE],
                        summed[t * PACKED_TILE_BYTES // 2 + 32 : t * PACKED_TILE_BYTES // 2 + 32 + FACE],
                    ]
                )
                for t in range(SLICE_TILES)
            ]
        )
        expected = np.zeros(SLICE_TILES * TILE, dtype=np.float32)
        for rank in range(DEVICES):
            expected = (expected + partial[rank, owner * SLICE_TILES * TILE : (owner + 1) * SLICE_TILES * TILE]).astype(
                np.float32
            )
        assert np.array_equal(out, _bf16_bits(expected)), owner


# ------------------------------------------------------------------ the kernels' argument wiring


def test_kernels_read_the_arguments_the_builder_passes() -> None:
    header = (FUSED / "kernels" / "row_ccl.h").read_text()
    builder = (FUSED / "__init__.py").read_text()
    # the fixed runtime block: row_ccl.h loads words 0..6 and the connection starts at fixed_runtime_args
    loads = [int(i) for i in re.findall(r"get_arg_val<uint32_t>\((\d+)\)", header)]
    assert loads == list(range(7)) and "fixed_runtime_args = 7" in header
    fixed = re.search(r"def _fixed_args\(.*?\n    return \[(.*?)\]", builder, re.S).group(1)
    assert len([a for a in fixed.split(",") if a.strip()]) == 6  # six entries, one unpacked pair -> seven words
    assert "*state.data_addr" in fixed
    for name, count in (("row_gather.cpp", 7), ("row_reduce_scatter.cpp", 10)):
        source = (FUSED / "kernels" / name).read_text()
        indices = sorted(int(i) for i in re.findall(r"get_compile_time_arg_val\((\d+)\)", source))
        assert indices == list(range(count)), name
        assert f"TensorAccessorArgs<{count}>()" in source, name
    gather_args = re.search(
        r"compile_args = \[(TP_SIZE, SLICE_TILES, FACE1_OFFSET, SEM_READY, SEM_DONE, rows, state.rows_max)\]", builder
    )
    rs_args = re.search(
        r"compile_args = \[(TP_SIZE, SLICE_TILES, FACE1_OFFSET, CB_STAGE, CB_SUM_IN, CB_SUM_OUT, "
        r"int\(packed is not None\))\]",
        builder,
    )
    assert gather_args and rs_args and "compile_args += [rows, pages_per_slot, state.rows_max]" in builder
    # one row packs to 128 bytes per tile on both sides: two runs, each rounded up to 64 bytes
    assert "return 2 * (-(-rows * 32 // 64) * 64)" in builder
    assert "ROWS_MAX = 4" in builder and "words = (2 * TP_SIZE * slot_stride(rows_max) + SLOT_ALIGN) // 4" in builder
    assert "return (rows * face_row_bytes + 63) / 64 * 64;" in header and "return 2 * piece_bytes(rows);" in header
    line_sum = (FUSED / "kernels" / "row_line_sum_compute.cpp").read_text()
    assert sorted(int(i) for i in re.findall(r"get_compile_time_arg_val\((\d+)\)", line_sum)) == list(range(7))
    assert "[TP_SIZE, CB_SUM_IN, CB_SUM_OUT, pages_per_slot, rank, CB_FWD, CB_BWD]" in builder
    # tile_regs_* live in api/compute/reg_api.h, which only common.h pulls in (qv1 T: trisc build failure without it)
    assert '#include "api/compute/common.h"' in (FUSED / "kernels" / "row_sum_compute.cpp").read_text()
