# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""g6_permute generic regimes: every permutation, dtype, rank and placement the production regimes do not take.

Each call selects exactly one of three program shapes (one generic_op dispatch):

- page_copy: the output's pages are input pages in another order. ROW_MAJOR with the last dim kept
  (a page is a stick), TILE with the last two dims kept (a page is a tile), and identity permutes to
  another placement. Reader reads permuted page ids, writer writes consecutive output pages.
- rm_block_transpose: ROW_MAJOR with the last dim moved. A block is a Kb x Wb slab of the 2-D
  (k, w) plane (k = the input dim that becomes the output's last); the reader stages Kb partial
  input sticks, the writer transposes on its RISC and writes Wb partial output sticks.
- tile_gather: TILE with the last two dims changed. A block is up to 32 output tiles; the reader
  stages the input tiles (or tile rows) they need, the writer gathers elements through three
  separable 32-entry tables and writes whole tiles (kinds below).

The block walk is a mixed-radix odometer described by the host (g6_permute_generic_common.hpp).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

from .g6_permute_program_descriptor import split_units, worker_grid

KERNEL_DIR = Path(__file__).parent / "kernels"

READER_KERNEL_INDEX = 0
WRITER_KERNEL_INDEX = 1

MAX_DIGITS = 12
NACC = 7

CB_STAGE = 0
CB_SCRATCH = 1
STAGE_DEPTH = 2  # staging buffer depth (blocks in flight between reader and writer)
SLACK_BYTES = 64  # each CB page carries this much so the kernels can start it on a 64-B boundary

# Block-size knobs (bytes): the coarsest block whose buffers stay within these per core.
PAGE_COPY_BLOCK_BYTES = 64 * 1024
RM_ROW_CAP_BYTES = 8 * 1024
RM_STAGE_BYTES = 64 * 1024
RM_SCRATCH_BYTES = 128 * 1024

KIND_TILE_TRANSPOSE = 2
KIND_TILE_ROWS = 3
KIND_TILE_ELEMENTS = 4
KIND_ROW_STAGE_BYTES = 128  # kind 4: one staged tile row (two 16-element face rows) per 128-B slot

TILE = 32


def _div_up(a, b):
    return (a + b - 1) // b


def _round_up(a, b):
    return _div_up(a, b) * b


@dataclass
class GenericPlan:
    regime: str
    kind: int
    num_units: int
    num_cores: int
    digits: list
    all_cores: object = None
    assignment: list = field(default_factory=list)
    params: dict = field(default_factory=dict)


def element_bytes(dtype):
    if dtype == ttnn.bfloat8_b:
        return 1  # marker for the block format; tiles are 1088 B
    return {
        ttnn.bfloat16: 2,
        ttnn.float32: 4,
        ttnn.int32: 4,
        ttnn.uint32: 4,
        ttnn.uint16: 2,
        ttnn.uint8: 1,
    }[dtype]


def pad_bits(dtype, pad_value):
    """The bit pattern ttnn writes into exposed tile padding for `pad_value` (measured: INT32 gets the
    float32 bits of the value, UINT32 the integer, BFLOAT16 / FLOAT32 the value)."""
    value = 0.0 if pad_value is None else float(pad_value)
    f32 = struct.unpack("<I", struct.pack("<f", value))[0]
    if dtype == ttnn.bfloat16:
        return f32 >> 16
    if dtype == ttnn.uint32:
        if math.isnan(value) or value < 0:
            return 0
        return min(int(value), 0xFFFFFFFF) if math.isfinite(value) else 0xFFFFFFFF
    if dtype == ttnn.uint16:
        if math.isnan(value) or value < 0:
            return 0
        return min(int(value), 0xFFFF) if math.isfinite(value) else 0xFFFF
    return f32  # float32, int32


def _strides(extents):
    out, acc = [0] * len(extents), 1
    for i in reversed(range(len(extents))):
        out[i] = acc
        acc *= extents[i]
    return out


def select_regime(layout, rank, dims):
    """page_copy / rm_block_transpose / tile_gather for canonical dims."""
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return "page_copy" if dims[-1] == rank - 1 else "rm_block_transpose"
    if rank < 2 or (dims[-2] == rank - 2 and dims[-1] == rank - 1):
        return "page_copy"
    return "tile_gather"


def tile_kind(rank, dims):
    a, b = dims[-2], dims[-1]
    hw = {rank - 2, rank - 1}
    if a == rank - 1 and b == rank - 2:
        return KIND_TILE_TRANSPOSE
    if (a in hw) != (b in hw):
        return KIND_TILE_ROWS
    return KIND_TILE_ELEMENTS


def _digit(extent, **steps):
    names = ("inp", "out", "a2", "a3", "a4", "a5", "a6")
    unknown = set(steps) - set(names)
    assert not unknown, unknown
    return (int(extent), [int(steps.get(n, 0)) for n in names])


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


def _page_copy_digits(input_tensor, dims):
    S = [int(d) for d in input_tensor.shape]
    r = len(S)
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        if r == 1:
            return [_digit(1)], 1
        in_stick = _strides(S[:-1])
        O = [S[d] for d in dims]
        digits = [_digit(O[d], inp=in_stick[dims[d]]) for d in range(r - 1)]
        return digits, math.prod(O[:-1])
    if r == 1:
        pages = int(input_tensor.buffer_num_pages())
        return [_digit(pages, inp=1)], pages
    Ht, Wt = _div_up(S[-2], TILE), _div_up(S[-1], TILE)
    O = [S[d] for d in dims]
    digits = [_digit(O[d], inp=_tile_stride(S, dims[d])) for d in range(r - 2)]
    digits += [_digit(Ht, inp=Wt), _digit(Wt, inp=1)]
    return digits, math.prod(O[:-2]) * Ht * Wt


def _tile_stride(S, i):
    """Input tiles between consecutive indices of batch dim i (i < rank - 2)."""
    Ht, Wt = _div_up(S[-2], TILE), _div_up(S[-1], TILE)
    return math.prod(S[i + 1 : -2]) * Ht * Wt


def _rm_block_plan(input_tensor, dims):
    S = [int(d) for d in input_tensor.shape]
    r = len(S)
    es = element_bytes(input_tensor.dtype)
    O = [S[d] for d in dims]
    k = dims[-1]
    j = dims.index(r - 1)
    K, W = S[k], S[-1]
    align_elems = 64 // es

    if K * _round_up(W * es, 64) <= RM_STAGE_BYTES:
        Kb, Wb = K, W  # the whole (k, w) plane is one block
    else:
        # A chunked K needs align_elems rows at least, so a row may take 1 / align_elems of the stage.
        row_cap = min(RM_ROW_CAP_BYTES, RM_STAGE_BYTES // align_elems)
        Wb = W if W * es <= row_cap else row_cap // es
        Kb = (
            K
            if K * _round_up(Wb * es, 64) <= RM_STAGE_BYTES
            else (RM_STAGE_BYTES // _round_up(Wb * es, 64)) // align_elems * align_elems
        )
    while Wb * _round_up(Kb * es, 64) > RM_SCRATCH_BYTES and Wb > align_elems:
        Wb = max(align_elems, (Wb // 2) // align_elems * align_elems)
    in_row = _round_up(Wb * es, 64)
    out_row = _round_up(Kb * es, 64)
    assert Kb >= 1 and Wb >= 1 and (Kb == K or Kb % align_elems == 0) and (Wb == W or Wb % align_elems == 0)

    in_stick = _strides(S[:-1])
    out_stick = _strides(O[:-1])
    digits = [_digit(O[d], inp=in_stick[dims[d]], out=out_stick[d]) for d in range(r - 1) if d != j]
    digits.append(_digit(_div_up(K, Kb), inp=Kb * in_stick[k], a3=Kb))
    digits.append(_digit(_div_up(W, Wb), out=Wb * out_stick[j], a2=Wb))
    params = dict(
        elem_bytes=es,
        K=K,
        W=W,
        Kb=Kb,
        Wb=Wb,
        in_row_bytes=in_row,
        out_row_bytes=out_row,
        in_stick_stride_k=in_stick[k],
        out_stick_stride_j=out_stick[j],
        stage_bytes=Kb * in_row,
        scratch_bytes=Wb * out_row,
    )
    return digits, params


def _tile_gather_plan(input_tensor, dims, pad_value):
    S = [int(d) for d in input_tensor.shape]
    r = len(S)
    O = [S[d] for d in dims]
    H, Wd = r - 2, r - 1
    Ht, Wt = _div_up(S[H], TILE), _div_up(S[Wd], TILE)
    oHt, oWt = _div_up(O[-2], TILE), _div_up(O[-1], TILE)
    a, b = dims[-2], dims[-1]
    kind = tile_kind(r, dims)
    dtype = input_tensor.dtype
    es = element_bytes(dtype)
    tile_bytes = input_tensor.buffer_page_size()

    def its(i):  # input tiles per step of dim i, H / W counted in tiles
        if i == H:
            return Wt
        if i == Wd:
            return 1
        return _tile_stride(S, i)

    ots = [math.prod(O[d + 1 : -2]) * oHt * oWt for d in range(r - 2)]

    def tile_dim_step(i):  # input step of one output tile along output dim fed by input dim i
        return its(i) if i in (H, Wd) else TILE * its(i)

    row_digit = _digit(oHt, inp=tile_dim_step(a), out=oWt, a2=TILE)
    col_digit = _digit(oWt, inp=tile_dim_step(b), out=1, a3=TILE)

    params = dict(
        kind=kind,
        elem_bytes=es,
        tile_bytes=tile_bytes,
        out_rows=O[-2],
        out_cols=O[-1],
        pad_bits=pad_bits(dtype, pad_value),
        stride_1=0,
        extent_1=0,
        start_1_acc=2,
        stride_2=0,
        extent_2=0,
        rows_h=0,
        span_extent=1,
        out_tile_stride=0,
        fill_pad=1,
        y_table=5,
        x_table=5,
        t_table=5,
    )
    digits = []
    if kind == KIND_TILE_TRANSPOSE:
        digits = [_digit(O[d], inp=its(dims[d]), out=ots[d]) for d in range(r - 2)]
        params.update(fill_pad=0, y_table=2, x_table=1, t_table=0, stage_bytes=tile_bytes, scratch_bytes=tile_bytes)
    elif kind == KIND_TILE_ROWS:
        e = a if a not in (H, Wd) else b
        ell = H if H not in (a, b) else Wd
        L = dims.index(ell)
        for d in range(r - 2):
            if d == L:
                digits.append(_digit(_div_up(O[L], TILE), inp=its(ell), out=TILE * ots[L], a4=TILE))
            else:
                digits.append(_digit(O[d], inp=its(dims[d]), out=ots[d]))

        def table(i):
            return 0 if i == e else (1 if i == H else 2)

        params.update(
            stride_1=its(e),
            extent_1=S[e],
            start_1_acc=2 if a == e else 3,
            span_extent=O[L],
            out_tile_stride=ots[L],
            y_table=table(a),
            x_table=table(b),
            t_table=1 if ell == H else 2,
            stage_bytes=TILE * tile_bytes,
            scratch_bytes=TILE * tile_bytes,
        )
    else:
        if dtype == ttnn.bfloat8_b:
            raise NotImplementedError("bfloat8_b permute that moves both tile dims to batch dims")
        P, Q = dims.index(H), dims.index(Wd)
        for d in range(r - 2):
            if d == P:
                digits.append(_digit(Ht, inp=Wt, out=TILE * ots[P], a5=TILE))
                digits.append(_digit(TILE, out=ots[P], a5=1, a6=1))
            elif d == Q:
                digits.append(_digit(Wt, inp=1, out=TILE * ots[Q], a4=TILE))
            else:
                digits.append(_digit(O[d], inp=its(dims[d]), out=ots[d]))
        params.update(
            stride_1=its(a),
            extent_1=S[a],
            stride_2=its(b),
            extent_2=S[b],
            rows_h=S[H],
            span_extent=S[Wd],
            out_tile_stride=ots[Q],
            y_table=3,
            x_table=4,
            t_table=5,
            stage_bytes=TILE * TILE * KIND_ROW_STAGE_BYTES,
            scratch_bytes=TILE * tile_bytes,
        )
    digits += [row_digit, col_digit]
    params["row_stage_elems"] = KIND_ROW_STAGE_BYTES // max(es, 1) if kind == KIND_TILE_ELEMENTS else 0
    return digits, params


def build_plan(input_tensor, dims, output_tensor, pad_value) -> GenericPlan:
    rank = len(input_tensor.shape)
    regime = select_regime(input_tensor.layout, rank, dims)
    kind = 0
    if regime == "page_copy":
        digits, num_units = _page_copy_digits(input_tensor, dims)
        page = int(input_tensor.buffer_page_size())
        assert page == int(output_tensor.buffer_page_size()), "page_copy moves whole pages"
        slot = _round_up(page, 64)
        params = dict(page_bytes=page, slot_bytes=slot)
    elif regime == "rm_block_transpose":
        digits, params = _rm_block_plan(input_tensor, dims)
        num_units = math.prod(d[0] for d in digits)
        kind = 1
    else:
        digits, params = _tile_gather_plan(input_tensor, dims, pad_value)
        num_units = math.prod(d[0] for d in digits)
        kind = params["kind"]
    if len(digits) > MAX_DIGITS:
        raise ValueError(f"g6_permute: rank {rank} needs {len(digits)} block digits (> {MAX_DIGITS})")

    num_cores, all_cores, units_g1, _, assignment = split_units(worker_grid(input_tensor.device()), num_units)
    if regime == "page_copy":
        ppb = max(1, min(units_g1, PAGE_COPY_BLOCK_BYTES // params["slot_bytes"]))
        params.update(pages_per_block=ppb, stage_bytes=ppb * params["slot_bytes"])
    return GenericPlan(
        regime=regime,
        kind=kind,
        num_units=num_units,
        num_cores=num_cores,
        digits=digits,
        all_cores=all_cores,
        assignment=assignment,
        params=params,
    )


def knob_key():
    return (STAGE_DEPTH, PAGE_COPY_BLOCK_BYTES, RM_ROW_CAP_BYTES, RM_STAGE_BYTES, RM_SCRATCH_BYTES)


# ---------------------------------------------------------------------------
# Descriptor
# ---------------------------------------------------------------------------


def _digit_values(digits, unit):
    values = [0] * len(digits)
    for d in reversed(range(len(digits))):
        unit, values[d] = divmod(unit, digits[d][0])
    return values


def _table_args(digits):
    out = [len(digits)]
    for extent, steps in digits:
        out += [extent, *steps]
    return out


def _accessor_ct_args(tensor):
    args = ttnn.TensorAccessorArgs(tensor)
    if list(args.get_common_runtime_args()):
        raise ValueError("g6_permute: tensor accessor needs common runtime args, not supported")
    return list(args.get_compile_time_args())


def create_program_descriptor(plan: GenericPlan, input_tensor, output_tensor) -> ttnn.ProgramDescriptor:
    p = plan.params
    cbs = [
        ttnn.CBDescriptor(
            total_size=STAGE_DEPTH * (p["stage_bytes"] + SLACK_BYTES),
            core_ranges=plan.all_cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=CB_STAGE, data_format=input_tensor.dtype, page_size=p["stage_bytes"] + SLACK_BYTES
                )
            ],
        )
    ]
    if plan.regime != "page_copy":
        cbs.append(
            ttnn.CBDescriptor(
                total_size=p["scratch_bytes"] + SLACK_BYTES,
                core_ranges=plan.all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_SCRATCH,
                        data_format=input_tensor.dtype,
                        page_size=p["scratch_bytes"] + SLACK_BYTES,
                    )
                ],
            )
        )

    in_aligned = int(input_tensor.buffer_aligned_page_size())
    out_aligned = int(output_tensor.buffer_aligned_page_size())
    in_acc = _accessor_ct_args(input_tensor)
    out_acc = _accessor_ct_args(output_tensor)

    if plan.regime == "page_copy":
        name = "page_copy"
        shared = [CB_STAGE, p["pages_per_block"], p["page_bytes"], p["slot_bytes"]]
        reader_ct = [*shared, in_aligned, *in_acc]
        writer_ct = [*shared, out_aligned, *out_acc]
    elif plan.regime == "rm_block_transpose":
        name = "rm_block"
        shared = [CB_STAGE, p["elem_bytes"], p["K"], p["W"], p["Kb"], p["Wb"], p["in_row_bytes"]]
        reader_ct = [*shared, p["in_stick_stride_k"], in_aligned, *in_acc]
        writer_ct = [*shared, CB_SCRATCH, p["out_row_bytes"], p["out_stick_stride_j"], out_aligned, *out_acc]
    else:
        name = "tile_gather"
        reader_ct = [
            CB_STAGE,
            p["kind"],
            p["tile_bytes"],
            p["elem_bytes"],
            p["stride_1"],
            p["extent_1"],
            p["start_1_acc"],
            p["stride_2"],
            p["extent_2"],
            p["rows_h"],
            KIND_ROW_STAGE_BYTES,
            in_aligned,
            *in_acc,
        ]
        writer_ct = [
            CB_STAGE,
            CB_SCRATCH,
            p["kind"],
            p["tile_bytes"],
            p["elem_bytes"],
            p["y_table"],
            p["x_table"],
            p["t_table"],
            p["out_rows"],
            p["out_cols"],
            p["span_extent"],
            p["out_tile_stride"],
            p["fill_pad"],
            p["pad_bits"],
            p["row_stage_elems"],
            p["rows_h"],
            out_aligned,
            *out_acc,
        ]

    table = _table_args(plan.digits)
    rt = ttnn.RuntimeArgs()
    for core, start, count in plan.assignment:
        rt[core.x][core.y] = [start, count, *_digit_values(plan.digits, start)]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / f"g6_permute_{name}_reader.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=reader_ct,
        runtime_args=rt,
        common_runtime_args=[input_tensor.buffer_address(), *table],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / f"g6_permute_{name}_writer.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=writer_ct,
        runtime_args=rt,
        common_runtime_args=[output_tensor.buffer_address(), *table],
        config=ttnn.WriterConfigDescriptor(),
    )
    kernels = [None, None]
    kernels[READER_KERNEL_INDEX] = reader
    kernels[WRITER_KERNEL_INDEX] = writer
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def patch_addresses(plan: GenericPlan, descriptor, input_tensor, output_tensor):
    table = _table_args(plan.digits)
    descriptor.kernels[READER_KERNEL_INDEX].common_runtime_args = [input_tensor.buffer_address(), *table]
    descriptor.kernels[WRITER_KERNEL_INDEX].common_runtime_args = [output_tensor.buffer_address(), *table]
