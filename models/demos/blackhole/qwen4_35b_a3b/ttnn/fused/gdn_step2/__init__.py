# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step2``: the serial 2-row GDN decode step (WP1 of the MTP plan, b2-gdn/WP1_DESIGN.md).  NOT YET RUN ON A DEVICE: the kernels
await the independent sync audit (AGENT_BRIEF 17:05 rule); nothing imports this package except its own tests.

Two tokens per lane in one program (row A = the committed token, row B = the draft), the delta rule chained in L1 (S0 -> S1 -> S2),

* the state is double-slotted: ``[HEADS, 2 * rows, 128, 128]`` fp32, DRAM height-sharded one head per bank (``state_memory_config(2 * rows)``),
  item (head, slot, lane) at tile ``(head * 2 * rows + slot * rows + lane) * 16``; S0 is read from slot ``sel[lane]``, S1 is written to the
  same slot (in place) and S2 to slot ``1 - sel[lane]``;
* ``sel`` is a ``[1, 1, 1, 32]`` uint32 row-major tensor (one word per lane) the kernel only READS; after the verify, ``commit_sel(sel, accept)``
  flips the lanes whose draft was accepted (S2 is then the committed state), the others keep S1;
* the conv ring is canonical and NOT rotated: ``R0, R1, R2`` = the last three committed inputs oldest first (``[1, 1, rows, 2048]`` bf16 each),
  row A convolves ``[R0, R1, R2, A]``, row B ``[R1, R2, A, B]``; the kernel stages the q/k/v rows of both tokens into ``SA`` / ``SB`` and
  ``ring_commit`` (stock ops after the verify) makes the next canonical ring: accept ``[R2, A, B]``, reject ``[R1, R2, A]``.
  A layer can be a slice of a stacked ring: ``ring_page_base`` (tile pages) offsets R0..R2 / SA / SB.

``run2`` is the program; the host model of its contract (and the mutation checks) is ``tests/gdn_two_row_model.py``.
"""

from __future__ import annotations

import os

import torch

import ttnn

from .. import program as fp
from ..gdn_step import (  # the arithmetic, layout and constants are the 1-row kernel's
    CB_STATE,
    CB_SMM,
    CBS as ROW_CBS,
    HEADS,
    HEAD_DIM,
    PROJECTION_WIDTH,
    QK_HEADS,
    QKV_WIDTH,
    STATE_TILES,
    constant_tiles,
    head_major_work,
    reference_step,
    state_memory_config,
)

NAME = "gdn_step2"
KERNEL_ROOT = "models/demos/blackhole/qwen4_35b_a3b/ttnn/fused"


def kernel_source(file: str) -> str:
    relative = f"{KERNEL_ROOT}/{NAME}/kernels/{file}"
    if not (fp.REPO_ROOT / relative).is_file():
        raise FileNotFoundError(f"fused kernel source {relative} is absent under {fp.REPO_ROOT}")
    return relative


READER, WRITER, COMPUTE = kernel_source("reader.cpp"), kernel_source("writer.cpp"), kernel_source("compute.cpp")

BF16, FP32, UINT32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
# configuration knobs (own variables: gdn_step's are not read here); the defaults are the FIRST lone smoke's: every state byte on the writer RISC
SPLIT_TILES = int(
    os.environ.get("QWEN4_GDN2_STATE_SPLIT_TILES", "0")
)  # tail tiles of S0 read by the reader RISC (NoC 1)
OUT_SPLIT = int(
    os.environ.get("QWEN4_GDN2_OUT_SPLIT_TILES", "0")
)  # tail tiles of S1 / S2 written by the reader RISC (NoC 1)
DEPTH_IN = int(
    os.environ.get("QWEN4_GDN2_DEPTH_IN", "3")
)  # S0 items prefetched (>= the busiest core's items, see the L1 table)
DEPTH_S1 = int(os.environ.get("QWEN4_GDN2_DEPTH_S1", "1"))  # S1 buffer depth in items
DEPTH_S2 = int(os.environ.get("QWEN4_GDN2_DEPTH_S2", "1"))
CONV_AHEAD = int(os.environ.get("QWEN4_GDN2_CONV_AHEAD", "3"))
SILU_ROWS = int(os.environ.get("QWEN4_GDN2_SILU_ROWS", "3"))
STATE_CHUNK = int(os.environ.get("QWEN4_GDN2_STATE_CHUNK", "4096"))

# CB ids 0..33 as in gdn_step (the P3 table: tiles per CB), 34.. new; indices must match the three kernels
CB_SNEW, CB_OUTS = 24, 25
CB_SNEW_B, CB_OUTS_B = 32, 33
CB_STATE_B, CB_SMM_B = 20, 21
CB_S1C, CB_S1C_B = 34, 35  # S1's exact fp32 copy view (allocation of 24 / 25, resp. 32 / 33)
CB_SNEW2, CB_OUTS2, CB_SNEW2_B, CB_OUTS2_B = 36, 37, 38, 39
CB_SEL_R, CB_SEL_W = 53, 54
ROW_B_CBS = (  # row B's own front-end results and pipes: (index, dtype, pages)
    (40, BF16, 12),  # cb_p2: projB q/k/v tiles
    (41, BF16, 12),  # cb_qkv2: B's conv'd q/k/v tiles (v kept for the items)
    (42, FP32, 4),  # cb_qrow2
    (43, FP32, 4),  # cb_krow2
    (44, FP32, 4),  # cb_kcol2
    (45, BF16, 4),  # cb_z2
    (46, BF16, 2),  # cb_ab2
    (47, FP32, 2),  # cb_gall2
    (48, FP32, 2),  # cb_decay2
    (49, FP32, 2),  # cb_beta2
    (50, BF16, 4),  # cb_osend2
    (51, BF16, 4),  # cb_om2
    (52, BF16, 4),  # cb_outg2
)
# the kernels' argument orders (tests/test_gdn_step2_tables_no_device.py checks them against reader.cpp / writer.cpp): tensors give the
# TensorAccessorArgs (compile time, after `rows`) and, as `<name>_addr`, the first runtime args; the scalars follow them
READER_TENSOR_ARGS = ("projected", "projected_b", "slot0", "slot1", "slot2", "tap0", "tap1", "tap2", "tap3", "dtna", "norm", "state",
                      "stage_a", "stage_b", "sel")  # fmt: skip
READER_SCALAR_ARGS = ("ring_base", "items", "write_flags")
WRITER_TENSOR_ARGS = ("state", "out_a", "out_b", "sel")
WRITER_SCALAR_ARGS = ("items",)
SEL_WORDS = 32
SEL_SCRATCH_BYTES = 512  # one page per RISC, >= the sel tensor's aligned page (128 B)
# fp32 CBs consumed only by copy_tile (exact unpack to DST): S0's copy view and S1's copy view (+ the tails), and gdn_step's list
FP32_COPY_CBS = (
    (5, 7, 18, 19, 22, 48, 49) + ((CB_STATE_B,) if SPLIT_TILES else ()) + (CB_S1C,) + ((CB_S1C_B,) if OUT_SPLIT else ())
)


def state_memory_config2(rows, mesh):
    """The double-slot state ``[HEADS, 2 * rows, 128, 128]``: the 1-row layout with twice the items per bank."""
    return state_memory_config(2 * rows, mesh)


def _zero_state(rows):
    return torch.zeros(HEADS, 2 * rows, HEAD_DIM, HEAD_DIM)


def alloc_state2(mesh, rows: int, state: torch.Tensor | None = None):
    """The double-slot state with slot 0 = ``state`` (lane-major ``[rows, HEADS, 128, 128]``, None = zeros) and slot 1 zero."""
    host = _zero_state(rows)
    if state is not None:
        host[:, :rows] = state.float().permute(1, 0, 2, 3)
    return ttnn.from_torch(
        host,
        dtype=FP32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=state_memory_config2(rows, mesh),
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def write_state2(dev, rows: int, state: torch.Tensor | None = None) -> None:
    """Overwrite the sharded double-slot state in place (slot 0 = ``state``, slot 1 zero; a host-to-device copy cannot target a sharded
    buffer, so: a fresh tensor and a device-side copy).  The caller resets ``sel`` to 0 (``reset_sel``) in the same stream.
    """
    mesh = dev.device()
    fresh = alloc_state2(mesh, rows, state)
    ttnn.copy(fresh, dev)
    ttnn.synchronize_device(mesh)
    ttnn.deallocate(fresh)


def read_state2(state, rows: int) -> torch.Tensor:
    """Both slots as ``[2, rows, HEADS, 128, 128]`` fp32 (host torch; one device)."""
    host = ttnn.to_torch(state).float().reshape(HEADS, 2, rows, HEAD_DIM, HEAD_DIM)
    return host.permute(1, 2, 0, 3, 4).contiguous()


def alloc_sel(mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, values: torch.Tensor | None = None):
    """``sel``: uint32 row-major ``[1, 1, 1, 32]``, one word per lane (0 = S0 lives in slot 0)."""
    host = torch.zeros(1, 1, 1, SEL_WORDS, dtype=torch.int32) if values is None else values.reshape(1, 1, 1, -1).int()
    return ttnn.from_torch(
        host, dtype=UINT32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )  # fmt: skip


def _update_in_place(op, dst, other):
    """``dst = op(dst, other)`` keeping ``dst``'s address (stock binary ops reject a preallocated output on row-major inputs: a fresh tensor
    and a device copy; measured on chip, wp1_plumbing_smoke.py)."""
    fresh = op(dst, other)
    ttnn.copy(fresh, dst)
    ttnn.deallocate(fresh)
    return dst


def commit_sel(sel, accept):
    """After the verify: ``sel ^= accept`` (accept: uint32 ``[1, 1, 1, 32]``, 1 = the draft was accepted); stock ops, in place."""
    return _update_in_place(ttnn.bitwise_xor, sel, accept)


def reset_sel(sel, keep):
    """Lane (re)assignment: ``sel &= keep`` (keep: uint32 ``[1, 1, 1, 32]``, 0 for the lanes whose state is being replaced, then written
    into slot 0 by ``write_state2``); stock ops, in place."""
    return _update_in_place(ttnn.bitwise_and, sel, keep)


def ring_commit(ring, stage_a, stage_b, accept_mask):
    """The next canonical ring from the old one, the staged rows and the per-lane accept mask (``[1,1,rows,2048]`` bf16, 1.0 where the lane
    accepted): accept ``[R2, A, B]``, reject ``[R1, R2, A]`` (bit-exact selects).  ``ring`` = ``[R0, R1, R2]`` (replaced in place).
    """
    r0, r1, r2 = ring
    new = (
        ttnn.where(accept_mask, r2, r1),
        ttnn.where(accept_mask, stage_a, r2),
        ttnn.where(accept_mask, stage_b, stage_a),
    )
    for old, fresh in zip(ring, new):
        ttnn.copy(fresh, old)
        ttnn.deallocate(fresh)
    return ring


def _cb_descriptors(cores, split_tiles, out_split, depth_in, depth_s1, depth_s2):
    tile = fp.TILE_BYTES[FP32]
    cbs = [fp.cb_descriptor(i, d, fp.TILE_BYTES[d], pages, cores) for i, d, pages in (*ROW_CBS, *ROW_B_CBS)]
    cbs.append(fp.cb_descriptor(CB_SEL_R, UINT32, SEL_SCRATCH_BYTES, 1, cores))
    cbs.append(fp.cb_descriptor(CB_SEL_W, UINT32, SEL_SCRATCH_BYTES, 1, cores))

    def alloc(tiles, ids):
        return ttnn.CBDescriptor(
            total_size=tiles * tile,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=FP32, page_size=tile) for i in ids],
        )

    # S0 in: copy view + matmul view of one allocation (and the NoC-1 tail pair)
    cbs.append(alloc((STATE_TILES - split_tiles) * depth_in, (CB_STATE, CB_SMM)))
    if split_tiles:
        cbs.append(alloc(split_tiles * depth_in, (CB_STATE_B, CB_SMM_B)))
    # S1: the packer / matmul view, the writers' view and the exact copy view of one allocation (+ tail); S2: packer / matmul + writers' view
    cbs.append(alloc((STATE_TILES - out_split) * depth_s1, (CB_SNEW, CB_OUTS, CB_S1C)))
    cbs.append(alloc((STATE_TILES - out_split) * depth_s2, (CB_SNEW2, CB_OUTS2)))
    if out_split:
        cbs.append(alloc(out_split * depth_s1, (CB_SNEW_B, CB_OUTS_B, CB_S1C_B)))
        cbs.append(alloc(out_split * depth_s2, (CB_SNEW2_B, CB_OUTS2_B)))
    return cbs


# the 40-layer model's L1: its persistent buffers start at 882,688 B and the CB region at 112,576 B (b2-gdn/RESULT.md, P3 in the model)
MODEL_L1_BUDGET = 882688 - 112576


def l1_bytes():
    """Static CB bytes of one core: the number compared with ``MODEL_L1_BUDGET`` (the 1-row P3 kernel uses 753,664 B of it)."""
    tile = {BF16: 2048, FP32: 4096}
    fixed = sum(tile[d] * pages for _, d, pages in (*ROW_CBS, *ROW_B_CBS))
    state = STATE_TILES * (DEPTH_IN + DEPTH_S1 + DEPTH_S2) * tile[FP32]
    return fixed + state + 2 * SEL_SCRATCH_BYTES


def run2(
    projected_a, projected_b, ring, stage_a, stage_b, taps, constants, norm, state, sel, out_a, out_b, ring_page_base=0
):
    """The program on explicit tensors (local shapes, one tile row).  ``projected_*`` [1,1,rows,3136] bf16; ``ring`` = ``[R0, R1, R2]`` the
    canonical older rows [1,1,rows,2048] bf16 (oldest first; R1, R2 are row B's older two); ``stage_*`` the same shape (written: the q/k/v
    columns of the two projections); ``taps`` 4 x [1,1,1,2048]; ``constants`` from ``constant_tiles``; ``norm`` [1,1,1,128];
    ``state`` ``[HEADS, 2 * rows, 128, 128]`` fp32 (``alloc_state2``); ``sel`` ``alloc_sel`` uint32; ``out_*`` [1,1,rows,1024] bf16.
    Returns (out_a, out_b)."""

    rows = fp.rows_of(projected_a)
    if fp.rows_of(projected_b) != rows or fp.tile_width_of(projected_a) != PROJECTION_WIDTH:
        raise ValueError(f"gdn_step2 needs two [1, 1, {rows}, {PROJECTION_WIDTH}] projections")
    if (
        tuple(state.shape) != (HEADS, 2 * rows, HEAD_DIM, HEAD_DIM)
        or state.dtype != FP32
        or not state.memory_config().is_sharded()
    ):
        raise ValueError(
            f"gdn_step2 state must be the sharded double-slot [{HEADS}, {2 * rows}, 128, 128] fp32, got {state.shape}"
        )
    if len(ring) != 3 or len(taps) != 4:
        raise ValueError("gdn_step2 takes the three canonical ring rows and four taps")
    if sel.dtype != UINT32 or sel.shape[-1] * 4 > SEL_SCRATCH_BYTES:
        raise ValueError("sel must be a uint32 row-major [1, 1, 1, <= 128] tensor")
    assert STATE_CHUNK and 4096 % STATE_CHUNK == 0, "a state tile is a whole number of chunks"
    assert 0 <= SPLIT_TILES < STATE_TILES and 0 <= OUT_SPLIT < STATE_TILES
    assert (SPLIT_TILES * 4096) % STATE_CHUNK == 0 and (OUT_SPLIT * 4096) % STATE_CHUNK == 0
    mesh = projected_a.device()
    items = [(lane, head) for head in range(HEADS) for lane in range(rows)]
    work = head_major_work(rows, mesh)
    most = max(w.count for w in work)
    # the writer RISC streams every item's S0 head tiles ahead (it must be able to drain S1 / S2 once the compute has popped S0 of the
    # first items: depth >= items - 1, tests/test_gdn_step2_cb_sim_no_device.py), the reader RISC reads all the tail tiles at once
    assert DEPTH_IN >= (most if SPLIT_TILES else most - 1), f"DEPTH_IN {DEPTH_IN} too small for {most} items per core"
    cores = fp.core_set(work)

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    def write_flags(w):
        lane, head = items[w.start]
        return 0 if lane else 1 | (2 if head % (HEADS // QK_HEADS) == 0 else 0)

    named = dict(
        projected=projected_a, projected_b=projected_b, slot0=ring[0], slot1=ring[1], slot2=ring[2],
        tap0=taps[0], tap1=taps[1], tap2=taps[2], tap3=taps[3], dtna=constants, norm=norm, state=state,
        stage_a=stage_a, stage_b=stage_b, sel=sel, out_a=out_a, out_b=out_b,
    )  # fmt: skip
    reader_tensors = [named[n] for n in READER_TENSOR_ARGS]
    reader_cta = [rows]
    for tensor in reader_tensors:
        reader_cta.extend(fp.accessor_args(tensor))
    reader_addrs = [t.buffer_address() for t in reader_tensors]
    writer_tensors = [named[n] for n in WRITER_TENSOR_ARGS]
    writer_cta = [rows]
    for tensor in writer_tensors:
        writer_cta.extend(fp.accessor_args(tensor))
    writer_addrs = [t.buffer_address() for t in writer_tensors]
    head_defines = [
        ("GDN_VALUE_HEADS", str(HEADS)),
        ("GDN_QK_HEADS", str(QK_HEADS)),
        ("GDN_STATE_CHUNK", str(STATE_CHUNK)),
        ("GDN_CONV_AHEAD", str(CONV_AHEAD)),
        ("GDN_STATE_SPLIT_TILES", str(SPLIT_TILES)),
        ("GDN_OUT_SPLIT_TILES", str(OUT_SPLIT)),
    ]
    compute_defines = [
        ("INP_FLOAT32", "1"),
        ("GDN_SILU_ROWS", str(SILU_ROWS)),
        ("GDN_STATE_SPLIT_TILES", str(SPLIT_TILES)),
        ("GDN_OUT_SPLIT_TILES", str(OUT_SPLIT)),
    ]
    cbs = _cb_descriptors(cores, SPLIT_TILES, OUT_SPLIT, DEPTH_IN, DEPTH_S1, DEPTH_S2)
    reader = fp.reader_kernel(
        READER,
        cores,
        reader_cta,
        [(w.core, [*reader_addrs, ring_page_base, w.count, write_flags(w), *pairs(w)]) for w in work],
        defines=head_defines,
    )
    writer = fp.writer_kernel(
        WRITER,
        cores,
        writer_cta,
        [(w.core, [*writer_addrs, w.count, *pairs(w)]) for w in work],
        defines=[("INP_FLOAT32", "1"), *head_defines],
    )
    compute = fp.compute_kernel(
        COMPUTE,
        cores,
        [],
        [(w.core, [w.count, items[w.start][0], items[w.start + w.count - 1][0]]) for w in work],
        defines=compute_defines,
        fidelity=getattr(ttnn.MathFidelity, os.environ.get("QWEN4_GDN2_FIDELITY", "HiFi4")),
        fp32_dest=True,
        unpack_to_dest_fp32=FP32_COPY_CBS,
    )
    fp.run_program([*named.values()], fp.program_descriptor([reader, writer, compute], cbs))
    return out_a, out_b


def reference_two_row(projected_a, projected_b, ring, taps, dt_bias, neg_exp_A, norm, s0):
    """The kernel's arithmetic on host tensors (``ring`` = ``[R0, R1, R2]`` [rows, 2048] bf16, ``s0`` [rows, 8, 128, 128] fp32):
    returns (s1, s2, gated_a, gated_b)."""
    s1, gated_a, *_ = reference_step(projected_a, list(ring), list(taps), dt_bias, neg_exp_A, norm, s0)
    older_b = [ring[1], ring[2], projected_a[:, :QKV_WIDTH]]
    s2, gated_b, *_ = reference_step(projected_b, older_b, list(taps), dt_bias, neg_exp_A, norm, s1)
    return s1, s2, gated_a, gated_b
