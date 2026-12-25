# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""TP4 Qwen4 verify-row scan, opt in with ``QWEN4_GDN_ROWS_SCAN=1``.

One program consumes the existing slot-major projection (row ``j * B + u`` is
round row ``j`` of user ``u``) and writes every result of the stock serial
``mixer_vk`` body without shifting projection rows or copying state:

* raw Q/K/V projection bytes to the existing ``W1 .. WR`` ring roles;
* ``S1 .. S(R-1)`` to the existing P3 snapshots and ``SR`` to the live state;
* gated rows to the same slot-major rows of the existing output tile.

Only ``(B, R) = (4, 8)`` and ``(8, 4)`` are admitted.  Both fill the 32-row
projection tile.  The recurrent state and every snapshot must use Qwen4's P3
head-major ``[8, B, 128, 128]`` fp32 DRAM-height-sharded layout.  The program is
a vertical prototype: admission and byte-exact serial-state semantics are the
contract; no performance claim is made.  ``commit_vk`` is deliberately not
part of this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

import ttnn

from .. import gdn_step as gs
from .. import program as fp
from ..gdn_step import HEAD_DIM, HEADS, PROJECTION_WIDTH, QKV_WIDTH, STATE_TILES, VALUE_WIDTH

NAME = "gdn_rows_scan"
ENV = "QWEN4_GDN_ROWS_SCAN"
READER = fp.kernel_source(NAME, "reader.cpp")
WRITER = fp.kernel_source(NAME, "writer.cpp")
COMPUTE = fp.kernel_source(NAME, "compute.cpp")

TILE = fp.TILE
HT = HEAD_DIM // TILE
HISTORY_ROWS = 3
GEOMETRIES = ((4, 8), (8, 4))
MAX_ROWS = 8  # fixed reader accessor chain; unused write roles repeat W1
CB_REGION_START = 112_576
SERVING_L1_BUFFER_START = 872_192  # first reported clash in the TP4 B4/K7 serving warmup
MODEL_L1_BUDGET = SERVING_L1_BUFFER_START - CB_REGION_START
BF16, FP32 = ttnn.bfloat16, ttnn.float32

# These indices are shared with all three kernels.  CB_SNEWC / CB_OUTS are two
# views of one double-buffered allocation: compute reads the preceding row's
# state while the writer drains it.  CB_ZERO is read-only zero padding for Wj.
CB_STATE, CB_SDEC, CB_SNEW, CB_OUTS, CB_SNEWC, CB_OROWS, CB_OBF, CB_ZERO = 7, 20, 24, 25, 30, 29, 31, 28
FP32_COPY_CBS = (5, 7, 18, 19, 21, 22, 30)


def enabled(environ=None) -> bool:
    """Read the feature switch at call time; unset and ``0`` are the stock path."""

    environ = os.environ if environ is None else environ
    value = environ.get(ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def check_rows(lanes: int, rows: int) -> None:
    """The deliberately narrow TP4 prototype admission (B users, R rows/user)."""

    if (int(lanes), int(rows)) not in GEOMETRIES:
        raise ValueError(f"{ENV} admits only (B, R)={GEOMETRIES}, got ({lanes}, {rows})")


def cb_table(rows: int) -> tuple[tuple[int, object, int], ...]:
    """Static CB descriptors for one whole-head item, R = ``rows`` per lane."""

    check_rows(4 if rows == 8 else 8, rows)
    nt, st, vbt = 3 * HT, HT * HT, HT
    return (
        (0, BF16, nt),
        (1, BF16, 3 * nt),
        (2, BF16, 4 * nt),
        (3, BF16, HT),
        (4, BF16, 2),
        (5, FP32, 2),
        (6, BF16, HT),
        (CB_STATE, FP32, st),
        (8, BF16, rows),
        (9, FP32, 2),
        (10, BF16, 1),  # one-page in-place scratch; compute pops before reserving the result
        (11, BF16, nt),
        (12, BF16, HT),
        (13, FP32, 2),
        (14, BF16, HT),
        (15, FP32, HT),
        (16, FP32, HT),
        (17, FP32, HT),
        (18, FP32, 1),  # streamed one row at a time
        (19, FP32, 1),  # streamed one row at a time
        (21, FP32, st),
        (22, FP32, HT),
        (23, FP32, HT),
        (26, BF16, HT),
        (27, FP32, 1),
        (CB_ZERO, BF16, 1),
        (CB_OROWS, BF16, HT),
        (CB_OBF, BF16, 2 * vbt),
    )


def state_update_bytes() -> int:
    """One allocation shared by CB_SDEC and CB_SNEW (disjoint compute lifetimes)."""

    return STATE_TILES * fp.TILE_BYTES[FP32]


def state_handoff_bytes() -> int:
    return 2 * STATE_TILES * fp.TILE_BYTES[FP32]


def l1_bytes(rows: int) -> int:
    """Static CB bytes, counting each multi-index allocation once."""

    return (
        sum(fp.TILE_BYTES[dtype] * pages for _, dtype, pages in cb_table(rows))
        + state_update_bytes()
        + state_handoff_bytes()
    )


def _same_state_layout(reference, other) -> bool:
    return (
        tuple(other.shape) == tuple(reference.shape)
        and other.dtype == reference.dtype
        and other.layout == reference.layout
        and other.memory_config() == reference.memory_config()
        and fp.accessor_args(other) == fp.accessor_args(reference)
    )


def check_state(recurrent, snaps, lanes: int) -> None:
    """Require real P3 placement, not merely a head-shaped fp32 tensor."""

    shape = (HEADS, lanes, HEAD_DIM, HEAD_DIM)
    if tuple(recurrent.shape) != shape or recurrent.dtype != FP32 or recurrent.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{NAME}: recurrent state must be {shape} fp32 TILE, got {recurrent.shape} {recurrent.dtype}")
    mesh = recurrent.device()
    expected = gs.state_memory_config(lanes, mesh)
    if recurrent.memory_config() != expected:
        raise ValueError(f"{NAME}: recurrent state must use the P3 head-major DRAM-height-sharded layout")
    if len(snaps) < 1:
        raise ValueError(f"{NAME}: at least one snapshot is required")
    addresses = [recurrent.buffer_address()]
    for index, snap in enumerate(snaps):
        if not _same_state_layout(recurrent, snap):
            raise ValueError(f"{NAME}: snapshot S{index + 1} does not have the recurrent state's P3 layout")
        addresses.append(snap.buffer_address())
    if len(set(addresses)) != len(addresses):
        raise ValueError(f"{NAME}: recurrent state and snapshots must be distinct buffers")


def _check_role(role, lanes: int, label: str) -> None:
    if (
        not fp.is_row_tile(role)
        or fp.rows_of(role) != lanes
        or fp.tile_width_of(role) != QKV_WIDTH
        or role.dtype != BF16
        or role.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"{NAME}: {label} must be bf16 TILE [1, 1, {lanes}, {QKV_WIDTH}] padded to one tile")


def _check_auxiliary(taps, constants, norm) -> None:
    for index, tap in enumerate(taps):
        if tuple(tap.shape) != (1, 1, 1, QKV_WIDTH) or tap.dtype != BF16 or tap.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"{NAME}: tap {index} must be bf16 TILE [1, 1, 1, {QKV_WIDTH}]")
    if (
        tuple(constants.shape) != (1, 2 * HEADS, TILE, TILE)
        or constants.dtype != FP32
        or constants.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError(f"{NAME}: constants must be fp32 TILE [1, {2 * HEADS}, 32, 32]")
    if tuple(norm.shape) != (1, 1, 1, HEAD_DIM) or norm.dtype != BF16 or norm.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{NAME}: norm must be bf16 TILE [1, 1, 1, {HEAD_DIM}]")


def run(
    projected,
    history,
    writes,
    taps,
    constants,
    norm,
    recurrent,
    snaps,
    out,
    *,
    lanes: int,
    rows: int,
):
    """Launch one scan on explicit local tensors.

    ``history`` is ``[A, B, C]`` and ``writes`` is ``[W1 .. WR]``.  ``snaps``
    is ``[S1 .. S(R-1)]``; the live ``recurrent`` buffer receives ``SR``.
    Padding rows ``B .. 31`` of every write role are zeroed.  The two admitted
    geometries have no dead gated rows; the writer nevertheless contains the
    exact-zero tail path for its general slot-major layout proof.
    """

    lanes, rows = int(lanes), int(rows)
    check_rows(lanes, rows)
    if not enabled():
        raise RuntimeError(f"{NAME}.run is available only with {ENV}=1")
    if not fp.is_row_tile(projected) or fp.rows_of(projected) != lanes * rows or projected.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{NAME}: projection must have {lanes * rows} logical rows in one padded TILE")
    if fp.tile_width_of(projected) != PROJECTION_WIDTH or projected.dtype != BF16:
        raise ValueError(f"{NAME}: projection must be bf16 width {PROJECTION_WIDTH}, got {projected.shape}")
    if len(history) != HISTORY_ROWS or len(writes) != rows:
        raise ValueError(f"{NAME}: expected three history roles and {rows} write roles")
    for index, role in enumerate([*history, *writes]):
        _check_role(role, lanes, f"role {index}")
    if len(set(t.buffer_address() for t in [*history, *writes])) != HISTORY_ROWS + rows:
        raise ValueError(f"{NAME}: A/B/C and W1..WR must be distinct role buffers")
    if len(taps) != 4:
        raise ValueError(f"{NAME}: four convolution taps are required")
    _check_auxiliary(taps, constants, norm)
    if len(snaps) != rows - 1:
        raise ValueError(f"{NAME}: expected S1..S{rows - 1}, got {len(snaps)} snapshots")
    check_state(recurrent, snaps, lanes)
    if tuple(out.shape) != (1, 1, TILE, VALUE_WIDTH) or out.dtype != BF16 or out.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{NAME}: gated output must be bf16 TILE [1, 1, 32, {VALUE_WIDTH}]")
    if l1_bytes(rows) > MODEL_L1_BUDGET:
        raise RuntimeError(f"{NAME}: static CBs use {l1_bytes(rows)} > {MODEL_L1_BUDGET} model budget")

    mesh = projected.device()
    # One (lane, value head) whole-head item per core.  This is the Qwen3.8
    # lanes-form compute body; only the reader/writer layouts differ.
    items = [(head, lane) for lane in range(lanes) for head in range(HEADS)]
    work = fp.split_work(len(items), mesh, cores=len(items))
    if any(w.count != 1 for w in work):
        raise RuntimeError(f"{NAME}: one item per core is required")
    cores = fp.core_rectangle(work, mesh)

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    # A fixed eight-role accessor chain keeps the C++ accessor types simple.
    # R=4 repeats W1 in the unused W5..W8 slots; the reader never accesses them.
    write_chain = [*writes, *([writes[0]] * (MAX_ROWS - rows))]
    reader_cta = [rows, HT, lanes]
    for tensor in (projected, *history, *taps, constants, norm, recurrent, *write_chain):
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [
        projected.buffer_address(),
        *(t.buffer_address() for t in history),
        *(t.buffer_address() for t in taps),
        constants.buffer_address(),
        norm.buffer_address(),
        recurrent.buffer_address(),
        *(t.buffer_address() for t in write_chain),
    ]
    writer_cta = [rows, HT, lanes, *fp.accessor_args(recurrent), *fp.accessor_args(out)]
    writer_addrs = [recurrent.buffer_address(), out.buffer_address(), *(s.buffer_address() for s in snaps)]
    defines = [("INP_FLOAT32", "1")]
    cbs = [fp.cb_descriptor(index, dtype, fp.TILE_BYTES[dtype], pages, cores) for index, dtype, pages in cb_table(rows)]
    cbs.append(
        ttnn.CBDescriptor(
            total_size=state_update_bytes(),
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SDEC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEW, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    cbs.append(
        ttnn.CBDescriptor(
            total_size=state_handoff_bytes(),
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_SNEWC, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
                ttnn.CBFormatDescriptor(buffer_index=CB_OUTS, data_format=FP32, page_size=fp.TILE_BYTES[FP32]),
            ],
        )
    )
    reader = fp.reader_kernel(
        READER,
        cores,
        reader_cta,
        [(w.core, [*reader_addrs, w.count, *pairs(w)]) for w in work],
        defines=defines,
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *pairs(w)]) for w in work],
        defines=defines,
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [rows, HT],
        [(w.core, [w.count]) for w in work],
        defines=defines,
        fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    io = [projected, *history, *taps, constants, norm, recurrent, *writes, *snaps, out]
    fp.run_program(io, fp.program_descriptor([reader, writer, compute], cbs))
    return out


@dataclass
class RoundResult:
    """Host oracle result in the same logical layouts as the fused outputs."""

    final: torch.Tensor  # [B, 8, 128, 128] fp32, lane-major host representation of P3 SR
    snaps: list[torch.Tensor]  # S1 .. S(R-1), each [B, 8, 128, 128]
    writes: list[torch.Tensor]  # W1 .. WR raw q/k/v, each [32, 2048] bf16 with zero rows B..31
    gated: torch.Tensor  # [32, 1024] bf16, slot-major


def reference_round(projected, history, taps, dt_bias, neg_exp_A, norm, state, *, lanes: int, rows: int) -> RoundResult:
    """Bitwise serial host oracle for every output/state/ring byte.

    The arithmetic calls Qwen4's stock ``gdn_step.reference_step`` once per
    (lane, row), in the same order as stock ``mixer_vk``.  The writes list is a
    full padded tile image: valid rows are exact raw projection bytes and dead
    rows are zero.  ``state`` is lane-major host state, independent of P3's
    device placement.
    """

    lanes, rows = int(lanes), int(rows)
    check_rows(lanes, rows)
    projected = projected.reshape(TILE, PROJECTION_WIDTH)
    if len(history) != HISTORY_ROWS or any(tuple(h.shape) != (lanes, QKV_WIDTH) for h in history):
        raise ValueError("reference_round history must be three [B, 2048] tensors")
    current = state.clone()
    snaps = [torch.empty_like(state) for _ in range(rows - 1)]
    gated = torch.zeros(TILE, VALUE_WIDTH, dtype=torch.bfloat16)
    writes = []
    for j in range(rows):
        raw = torch.zeros(TILE, QKV_WIDTH, dtype=torch.bfloat16)
        raw[:lanes] = projected[j * lanes : (j + 1) * lanes, :QKV_WIDTH]
        writes.append(raw)
    for lane in range(lanes):
        for j in range(rows):
            carrier = j * lanes + lane
            older = []
            for i in range(HISTORY_ROWS):
                source_row = j + i - HISTORY_ROWS
                if source_row < 0:
                    older.append(history[i + j][lane : lane + 1])
                else:
                    older.append(projected[source_row * lanes + lane : source_row * lanes + lane + 1, :QKV_WIDTH])
            new_state, row_gated, *_ = gs.reference_step(
                projected[carrier : carrier + 1], older, taps, dt_bias, neg_exp_A, norm, current[lane : lane + 1]
            )
            current[lane : lane + 1] = new_state
            gated[carrier] = row_gated[0]
            if j < rows - 1:
                snaps[j][lane : lane + 1] = new_state
    return RoundResult(final=current, snaps=snaps, writes=writes, gated=gated)


def commit_host(result: RoundResult, history, advances):
    """Pure host model of unchanged ``commit_vk`` for per-lane advances 1..R.

    Returns ``(new_history, committed_state)``.  The gated outputs and raw
    uncommitted write roles are not modified.  This helper is used to test
    rollback and consecutive rounds without changing device commit code.
    """

    lanes = len(advances)
    rows = len(result.writes)
    if result.final.shape[0] != lanes or len(history) != HISTORY_ROWS:
        raise ValueError("commit_host geometry mismatch")
    sequence = [*history, *[w[:lanes] for w in result.writes]]
    committed = result.final.clone()
    new_history = [torch.empty_like(history[0]) for _ in range(HISTORY_ROWS)]
    for lane, advance in enumerate(advances):
        advance = int(advance)
        if not 1 <= advance <= rows:
            raise ValueError(f"advance must be in 1..{rows}, got {advance}")
        if advance < rows:
            committed[lane] = result.snaps[advance - 1][lane]
        for i in range(HISTORY_ROWS):
            new_history[i][lane] = sequence[advance + i][lane]
    return new_history, committed
