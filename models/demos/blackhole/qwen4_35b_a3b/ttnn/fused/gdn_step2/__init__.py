# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_step2``: the serial 2-row GDN decode step (WP1 of the MTP plan, b2-gdn/WP1_DESIGN.md).  Audited (audits/gdn_step2_audit_1.md,
conditions C1-C6 applied below); first device smoke = ``tests/perf/gdn/wp1_smoke.py`` with the defaults.

Two tokens per lane in one program (row A = the committed token, row B = the draft), the delta rule chained in L1 (S0 -> S1 -> S2),

* the state is double-slotted: ``[HEADS, 2 * rows, 128, 128]`` fp32, DRAM height-sharded one head per bank (``state_memory_config(2 * rows)``),
  item (head, slot, lane) at tile ``(head * 2 * rows + slot * rows + lane) * 16``; S0 is read from slot ``sel[lane] & 1``, S1 is written to the
  same slot (in place) and S2 to the other slot;
* ``sel`` is a ``[1, 1, 1, 32]`` uint32 row-major DRAM tensor (one word per lane) the kernel only READS (masked with ``& 1``); after the verify,
  ``commit_step`` flips the lanes whose draft was accepted (S2 is then the committed state), the others keep S1;
* the conv ring is canonical and NOT rotated: ``R0, R1, R2`` = the last three committed inputs oldest first (``[1, 1, rows, 2048]`` bf16 each),
  row A convolves ``[R0, R1, R2, A]``, row B ``[R1, R2, A, B]``; the kernel stages the q/k/v rows of both tokens into ``SA`` / ``SB`` and
  ``ring_commit`` (stock ops after the verify) makes the next canonical ring: accept ``[R2, A, B]``, reject ``[R1, R2, A]``.
  A layer can be a slice of a stacked ring: ``ring_page_base`` (tile pages) offsets R0..R2 / SA / SB.

Input contract (``run2`` asserts what can be checked on the host):
* ``projected_a`` / ``projected_b`` in L1 (the kernel reads 32 B sub-rows; DRAM reads must be 64 B aligned on Blackhole, C3);
* EVERY row of every input is finite and the padding rows (``rows`` < 32) are ZERO: the update matmul sums over all 32 tile rows, so one NaN/Inf
  row anywhere (projections, ring, stage, taps, constants) poisons every state item permanently, also through the ring (C6;
  ``alloc_ring2`` zero-fills, ``assert_finite`` is the test harness' check);
* ``stage_a`` / ``stage_b`` / ``out_*`` / ``state`` / the ring slots are distinct buffers (C5);
* ``sel`` words are 0/1 (the kernel masks, but ``commit_step`` keeps them 0/1 only if ``accept`` is 0/1);
* ``accept`` is built ONCE per step and feeds both ``commit_sel`` and the ring mask (``commit_step``): two casts of the verify output that
  disagree on one lane desynchronise that lane's state and ring forever.
* ``write_state2`` replaces slot 0 of EVERY lane and zeroes slot 1: a lane with ``sel = 1`` would then select the zeroed slot, so the caller
  passes every lane's committed state (``committed_from_slots``) and resets ``sel`` for all lanes.

UNRUN ON A DEVICE (audits/gdn_step2_audit_2.md, coordinator hold): ``footprint="model"`` (QWEN4_GDN2_FOOTPRINT=model: the loop prefetch, the
shared ``cb_outg``, S2 over S0) and ``ring_commit`` with more than one layer have never executed on a chip; only ``footprint="full"``, rows 16 / 32
and one layer were smoked.  Both raise unless ``QWEN4_GDN2_UNRUN_OK=1`` (set it only for the audited smoke ladder, section 7 of the audit: one
chip, one job, op timeout 30 s).  ``run2(footprint="model")`` also needs ``l1_budget=`` (a missing L1 check is a "clash with L1 buffers" at trace
capture).  ``commit_step`` XORs ``sel`` on EVERY call: exactly one call per step, after the LAST layer.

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
# "full" (default, the audited layout, standalone) or "model": the 40-layer model's L1 footprint (S2 packed over the item's S0 pages, one
# gated-output CB, 8-page qkv CBs, S0 depth = min(items, 2)); no splits.  See WP1_DESIGN.md section 8.
FOOTPRINT = os.environ.get("QWEN4_GDN2_FOOTPRINT", "full")
# the RISC kernel text of one core (brisc + ncrisc + 3 trisc) must fit the 70,688 B kernel config buffer.  Measured (watcher off / on), compute
# kernel built at: O3 85.7 / 95 KB (does not fit), O2 62 / 73.6 KB (fits without the watcher), Os 48 KB; the 1-row P3 gdn_step is 68 KB at O3.
# A compiler flag, no CB protocol change.  Watcher runs need QWEN4_GDN2_OPT=Os.  In situ at 32 lanes: Os 279 us, O1 247, O2 223 (RESULT.md).
COMPUTE_OPT = os.environ.get("QWEN4_GDN2_OPT", "O2") or None
# footprint="model" and a multi-layer ring_commit never ran on a device (audit 2): refuse unless explicitly opted in for the audited smoke ladder
UNRUN_OK = os.environ.get("QWEN4_GDN2_UNRUN_OK", "0") == "1"


def require_unrun_ok(what):
    if not UNRUN_OK:
        raise RuntimeError(
            f"gdn_step2: {what} has NEVER run on a device (audits/gdn_step2_audit_2.md, section 7 ladder). Set QWEN4_GDN2_UNRUN_OK=1 only for the "
            "audited first smoke: one chip, one job, TT_METAL_OPERATION_TIMEOUT_SECONDS=30, nothing else on the box."
        )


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
    """The double-slot state with slot 0 = ``state`` (lane-major ``[rows, HEADS, 128, 128]``, None = zeros) and slot 1 zero; or both slots
    from a ``[2, rows, HEADS, 128, 128]`` tensor."""
    host = _zero_state(rows)
    if state is not None and state.dim() == 5:
        host = state.float().permute(2, 0, 1, 3, 4).reshape(HEADS, 2 * rows, HEAD_DIM, HEAD_DIM).contiguous()
    elif state is not None:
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


def ring_commit(ring, stage_a, stage_b, mask):
    """The next canonical ring from the old one, the staged rows and the per-lane accept mask (``accept_mask``: ``[1,1,rows,1]`` bf16, 1.0 where
    the lane accepted): accept ``[R2, A, B]``, reject ``[R1, R2, A]`` (bit-exact selects).  ``ring`` = ``[R0, R1, R2]`` (replaced in place).
    """
    r0, r1, r2 = ring
    if r0.shape[0] > 1:  # T-A: ttnn.where with outer-dim + column broadcast, never run
        require_unrun_ok(f"ring_commit over {r0.shape[0]} stacked layers")
    new = (
        ttnn.where(mask, r2, r1),
        ttnn.where(mask, stage_a, r2),
        ttnn.where(mask, stage_b, stage_a),
    )
    for old, fresh in zip(ring, new):
        ttnn.copy(fresh, old)
        ttnn.deallocate(fresh)
    return ring


def cb_plan(items, footprint=None, depth_in=None):
    """The static CBs of one core serving ``items`` lanes (1..3): ``(plain, allocs, depth_in, footprint)`` with ``plain`` = [(index, dtype, pages)]
    and ``allocs`` = [(ids, fp32 tiles)] (several ids over one allocation = alias views).  The single source of the descriptors, ``l1_bytes``
    and the tests."""
    footprint = FOOTPRINT if footprint is None else footprint
    assert footprint in ("full", "model"), footprint
    model = footprint == "model"
    plain = [
        (i, d, 8 if model and i == 11 else p) for i, d, p in ROW_CBS
    ]  # cb_qkv: the q/k tiles (8) are popped before the v tiles
    plain += [
        (i, d, 8 if model and i == 41 else p) for i, d, p in ROW_B_CBS if not (model and i == 52)
    ]  # cb_outg2 shared with cb_outg
    if model:
        assert not SPLIT_TILES and not OUT_SPLIT, "the model footprint has no NoC-1 splits"
        depth_in = min(items, 2) if depth_in is None else depth_in
        allocs = [
            ((CB_STATE, CB_SMM, CB_SNEW2, CB_OUTS2), STATE_TILES * depth_in),  # S2 is packed over the item's S0 pages
            ((CB_SNEW, CB_OUTS, CB_S1C), STATE_TILES * DEPTH_S1),
        ]
    else:
        depth_in = DEPTH_IN if depth_in is None else depth_in
        allocs = [
            ((CB_STATE, CB_SMM), (STATE_TILES - SPLIT_TILES) * depth_in),  # S0: copy view + matmul view
            (
                (CB_SNEW, CB_OUTS, CB_S1C),
                (STATE_TILES - OUT_SPLIT) * DEPTH_S1,
            ),  # S1: packer / matmul, writers', exact copy view
            ((CB_SNEW2, CB_OUTS2), (STATE_TILES - OUT_SPLIT) * DEPTH_S2),  # S2: packer / matmul, writers'
        ]
        if SPLIT_TILES:
            allocs.append(((CB_STATE_B, CB_SMM_B), SPLIT_TILES * depth_in))
        if OUT_SPLIT:
            allocs.append(((CB_SNEW_B, CB_OUTS_B, CB_S1C_B), OUT_SPLIT * DEPTH_S1))
            allocs.append(((CB_SNEW2_B, CB_OUTS2_B), OUT_SPLIT * DEPTH_S2))
    return plain, allocs, depth_in, footprint


def _cb_descriptors(cores, items, footprint=None, depth_in=None):
    plain, allocs, _, _ = cb_plan(items, footprint, depth_in)
    tile = fp.TILE_BYTES[FP32]
    cbs = [fp.cb_descriptor(i, d, fp.TILE_BYTES[d], pages, cores) for i, d, pages in plain]
    cbs.append(fp.cb_descriptor(CB_SEL_R, UINT32, SEL_SCRATCH_BYTES, 1, cores))
    cbs.append(fp.cb_descriptor(CB_SEL_W, UINT32, SEL_SCRATCH_BYTES, 1, cores))
    for ids, tiles in allocs:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=tiles * tile,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=FP32, page_size=tile) for i in ids
                ],
            )
        )
    return cbs


# the 40-layer model's L1: its persistent buffers start at 882,688 B and the CB region at 112,576 B (b2-gdn/RESULT.md, P3 in the model)
MODEL_L1_BUDGET = 882688 - 112576


def l1_bytes(items=3, footprint=None, depth_in=None):
    """Static CB bytes of one core serving ``items`` lanes: the number compared with ``MODEL_L1_BUDGET`` (the 1-row P3 kernel uses 753,664 B)."""
    plain, allocs, _, _ = cb_plan(items, footprint, depth_in)
    tile = {BF16: 2048, FP32: 4096}
    return sum(tile[d] * p for _, d, p in plain) + sum(t * tile[FP32] for _, t in allocs) + 2 * SEL_SCRATCH_BYTES


def check_l1(items, budget=MODEL_L1_BUDGET, footprint=None, depth_in=None):
    """Loud failure BEFORE the launch: the runtime would only throw "clash with L1 buffers" from inside the program creation (at trace capture)."""
    need = l1_bytes(items, footprint, depth_in)
    if need > budget:
        raise RuntimeError(
            f"gdn_step2: {need} B of static CBs for {items} items per core ({footprint or FOOTPRINT} footprint) exceed the L1 budget "
            f"{budget} B by {need - budget} B: use QWEN4_GDN2_FOOTPRINT=model (see WP1_DESIGN.md section 8)"
        )
    return need


def alloc_ring2(mesh, rows: int, memory_config=ttnn.L1_MEMORY_CONFIG, layers: int = 1):
    """Zero-filled canonical ring ``R0..R2`` and staging ``SA``, ``SB`` (distinct buffers, ``[layers, 1, rows, 2048]`` bf16 tile layout:
    zero padding rows, C5 / C6).  ``ring_page_base = 64 * layer``."""
    return [
        ttnn.from_torch(
            torch.zeros(layers, 1, rows, QKV_WIDTH), dtype=BF16, layout=ttnn.TILE_LAYOUT, device=mesh,
            memory_config=memory_config, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        for _ in range(5)
    ]  # fmt: skip


def assert_finite(**tensors):
    """Test-harness check (C6): every element of every named device tensor, padding rows included, is finite."""
    for name, t in tensors.items():
        host = ttnn.to_torch(t).float()
        if not torch.isfinite(host).all():
            raise AssertionError(
                f"{name}: {(~torch.isfinite(host)).sum().item()} non-finite elements (they would poison the state)"
            )


def committed_from_slots(both: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """``[2, rows, ...]`` slots -> the committed state ``[rows, ...]`` (lane l from slot ``sel[l] & 1``)."""
    lanes = torch.arange(both.shape[1])
    return both[(sel[: both.shape[1]] & 1).long(), lanes]


def accept_mask(accept, rows):
    """The bf16 ``[1, 1, rows, 1]`` tile column mask (1.0 = accepted) of the uint32 row ``accept`` ``[1, 1, 1, 32]``: ONE accept tensor feeds
    both ``commit_sel`` and the ring fix-up (T1)."""
    row = ttnn.typecast(ttnn.to_layout(accept, ttnn.TILE_LAYOUT), BF16)
    col = ttnn.transpose(row, 2, 3)
    return ttnn.slice(col, [0, 0, 0, 0], [1, 1, rows, 1]) if rows != col.shape[2] else col


def commit_step(sel, ring, stage_a, stage_b, accept, rows):
    """After the verify, ONCE per step (``sel`` is XORed on every call), after the LAST layer, inside the trace: ``sel ^= accept`` and the ring
    fix-up from the same ``accept``.  ``accept`` is normalised first (``!= 0`` -> 1; UNRUN: ``ttnn.ne`` on uint32 row-major has not executed on a
    device, the next plumbing smoke checks it with a word of 2), so the sel flip (low bit) and the ring mask (non-zero) cannot disagree.
    """
    accept = ttnn.ne(accept, 0)
    mask = accept_mask(accept, rows)
    commit_sel(sel, accept)
    ring_commit(ring, stage_a, stage_b, mask)
    ttnn.deallocate(mask)
    ttnn.deallocate(accept)


def describe(rows, mesh, **tensors):
    """What the first smoke logs before the launch: the per-core work table and every tensor's address."""
    work = head_major_work(rows, mesh)
    table = [
        (w.core.x, w.core.y, w.start // rows, [(w.start + i) % rows for i in range(w.count)]) for w in work
    ]  # (x, y, head, lanes): the items are head-major
    return dict(
        rows=rows, cores=len(work), max_items=max(w.count for w in work), work=table,
        addresses={k: t.buffer_address() for k, t in tensors.items()},
        l1_bytes={fo: l1_bytes(max(w.count for w in work), fo) for fo in ("full", "model") if not (fo == "model" and (SPLIT_TILES or OUT_SPLIT))},
    )  # fmt: skip


def run2(
    projected_a,
    projected_b,
    ring,
    stage_a,
    stage_b,
    taps,
    constants,
    norm,
    state,
    sel,
    out_a,
    out_b,
    ring_page_base=0,
    l1_budget=None,
):
    """The program on explicit tensors (local shapes, one tile row).  ``projected_*`` [1,1,rows,3136] bf16 IN L1; ``ring`` = ``[R0, R1, R2]`` the
    canonical older rows [1,1,rows,2048] bf16 (oldest first; R1, R2 are row B's older two); ``stage_*`` the same shape (written: the q/k/v
    columns of the two projections); ``taps`` 4 x [1,1,1,2048]; ``constants`` from ``constant_tiles``; ``norm`` [1,1,1,128];
    ``state`` ``[HEADS, 2 * rows, 128, 128]`` fp32 (``alloc_state2``); ``sel`` ``alloc_sel`` uint32 row-major DRAM; ``out_*`` [1,1,rows,1024]
    bf16.  ``l1_budget`` (bytes, e.g. ``MODEL_L1_BUDGET``) makes an over-budget CB footprint a RuntimeError before the launch.
    Returns (out_a, out_b).  ``footprint="model"`` is UNRUN on a device: it needs ``QWEN4_GDN2_UNRUN_OK=1`` and an ``l1_budget``.
    """

    if FOOTPRINT == "model":
        require_unrun_ok("run2 with footprint=model")
        if l1_budget is None:
            raise ValueError(
                "gdn_step2 footprint=model needs l1_budget= (MODEL_L1_BUDGET or the in-situ budget): the L1 check is not optional"
            )
    rows = fp.rows_of(projected_a)
    if fp.rows_of(projected_b) != rows or fp.tile_width_of(projected_a) != PROJECTION_WIDTH:
        raise ValueError(f"gdn_step2 needs two [1, 1, {rows}, {PROJECTION_WIDTH}] projections")
    if len(ring) != 3 or len(taps) != 4:
        raise ValueError("gdn_step2 takes the three canonical ring rows and four taps")
    if (
        tuple(state.shape) != (HEADS, 2 * rows, HEAD_DIM, HEAD_DIM)
        or state.dtype != FP32
        or not state.memory_config().is_sharded()
    ):
        raise ValueError(
            f"gdn_step2 state must be the sharded double-slot [{HEADS}, {2 * rows}, 128, 128] fp32, got {state.shape}"
        )
    # C3: the kernel reads 32 B sub-rows (a / b / z) of the projections: DRAM reads must be 64 B aligned on Blackhole, L1 reads 16 B
    for name, t in (("projected_a", projected_a), ("projected_b", projected_b)):
        if t.memory_config().buffer_type != ttnn.BufferType.L1:
            raise ValueError(
                f"gdn_step2 {name} must be in L1 (32 B sub-row reads), got {t.memory_config().buffer_type}"
            )
    # C2: the kernels read the aligned page 0 of `sel` into a 512 B scratch CB (a tile layout page is 4 KB) and index it by lane
    words = sel.shape[-1]
    if (
        sel.dtype != UINT32
        or sel.layout != ttnn.ROW_MAJOR_LAYOUT
        or sel.memory_config().is_sharded()
        or tuple(sel.shape) != (1, 1, 1, words)
        or not rows <= words <= SEL_SCRATCH_BYTES // 4
    ):
        raise ValueError(
            f"gdn_step2 sel must be an interleaved row-major uint32 [1, 1, 1, N] with rows <= N <= {SEL_SCRATCH_BYTES // 4}, got "
            f"{sel.dtype} {sel.layout} {tuple(sel.shape)}"
        )
    # C4: the page arithmetic divides the chunk by the tile (a chunk is a whole number of tiles) and every transfer is whole chunks
    assert STATE_CHUNK % 4096 == 0, f"QWEN4_GDN2_STATE_CHUNK {STATE_CHUNK} must be a multiple of the 4096 B fp32 tile"
    assert 0 <= SPLIT_TILES < STATE_TILES and 0 <= OUT_SPLIT < STATE_TILES
    for tiles in (STATE_TILES - SPLIT_TILES, SPLIT_TILES, STATE_TILES - OUT_SPLIT, OUT_SPLIT):
        assert (tiles * 4096) % STATE_CHUNK == 0, f"{tiles} tiles are not whole chunks of {STATE_CHUNK} B"
    # C5: written buffers never alias read ones (a ring slot as the staging row would be a cross-core race: no semaphore guards it)
    buffers = dict(
        projected=projected_a, projected_b=projected_b, slot0=ring[0], slot1=ring[1], slot2=ring[2], tap0=taps[0], tap1=taps[1],
        tap2=taps[2], tap3=taps[3], dtna=constants, norm=norm, state=state, stage_a=stage_a, stage_b=stage_b, sel=sel, out_a=out_a,
        out_b=out_b,
    )  # fmt: skip
    addresses = {}
    for name, t in buffers.items():
        key = (str(t.memory_config().buffer_type), t.buffer_address())
        if key in addresses:
            raise ValueError(f"gdn_step2: {name} and {addresses[key]} are the same buffer {key}")
        addresses[key] = name
    mesh = projected_a.device()
    items = [(lane, head) for head in range(HEADS) for lane in range(rows)]
    work = head_major_work(rows, mesh)
    most = max(w.count for w in work)
    if l1_budget is not None:
        check_l1(most, l1_budget)
    _, _, depth_in, footprint = cb_plan(most)
    # the writer RISC streams the items' S0 head tiles ahead (it must be able to drain S1 / S2 once the compute has popped S0 of the first
    # items: depth >= items - 1; the model footprint prefetches the item `depth` ahead from the item loop: depth >= 1), the reader RISC
    # reads all the tail tiles at once (tests/test_gdn_step2_cb_sim_no_device.py)
    floor = 1 if footprint == "model" else (most if SPLIT_TILES else most - 1)
    assert depth_in >= floor, f"S0 depth {depth_in} too small for {most} items per core"
    cores = fp.core_set(work)

    def pairs(w):
        return [value for item in items[w.start : w.start + w.count] for value in item]

    def write_flags(w):
        lane, head = items[w.start]
        return 0 if lane else 1 | (2 if head % (HEADS // QK_HEADS) == 0 else 0)

    named = buffers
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
    model = int(footprint == "model")
    footprint_defines = [("GDN_S2_IN_S0", str(model)), ("GDN_OUTG_SHARED", str(model))]
    compute_defines = [
        ("INP_FLOAT32", "1"),
        ("GDN_SILU_ROWS", str(SILU_ROWS)),
        ("GDN_ZONES", os.environ.get("QWEN4_GDN2_ZONES", "0")),
        ("GDN_STATE_SPLIT_TILES", str(SPLIT_TILES)),
        ("GDN_OUT_SPLIT_TILES", str(OUT_SPLIT)),
        *footprint_defines,
    ]
    cbs = _cb_descriptors(cores, most)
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
        defines=[("INP_FLOAT32", "1"), *head_defines, *footprint_defines, ("GDN_DEPTH_IN", str(depth_in))],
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
        opt_level=COMPUTE_OPT,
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
