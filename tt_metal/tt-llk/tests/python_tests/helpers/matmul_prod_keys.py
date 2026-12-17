# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Form keys of the Blackhole matmul kernels that reach ttnn, as the kernels select them at compile time.

Metal2 (bmm_large_block_zm_fused_bias_activation_metal2.cpp), the legacy kernel and minimal_matmul key the forms table by the format
each DEST section is packed to (the partials until the last inner block) and the k steps of one inner block, and M2 and minimal_matmul
force the row MOP by their own rule; the harness keys by the output format and the whole k. This module is that selection, so a sweep
can run a cell with the forms production would take."""

import re
from pathlib import Path

from helpers.format_config import BLACKHOLE_DATA_FORMAT_ENUM_VALUES, DataFormat
from helpers.llk_params import MathFidelity

_HEADER = (
    Path(__file__).resolve().parents[3] / "tt_llk_blackhole/llk_lib/llk_matmul_forms.h"
).read_text()


def _header_table(name: str, short_formats: bool) -> list:
    """The cells of the braced-initializer array `name` of llk_matmul_forms.h, one tuple per cell: fidelity as its name, bools as bool, counts as int,
    formats as DataFormat members (short_formats False) or as their short names of _SHORT (True).
    """
    body = re.sub(
        r"//[^\n]*", "", _HEADER.partition(f"{name}[] = {{")[2].split("};")[0]
    )
    cells = []
    for text in re.findall(r"\{([^{}]*)\}", body):
        cell = []
        for field in (f.strip() for f in text.split(",")):
            if field.startswith("MathFidelity::"):
                cell.append(field.partition("::")[2])
            elif field.startswith("DataFormat::"):
                fmt = DataFormat[field.partition("::")[2]]
                cell.append(_SHORT[fmt] if short_formats else fmt)
            elif field in ("true", "false"):
                cell.append(field == "true")
            else:
                cell.append(int(field))
        cells.append(tuple(cell))
    assert cells, f"{name} not found in llk_matmul_forms.h"
    return cells


# matmul_forced_form_cells: cells that take the form 'R', 'h' or 'r' whatever the table says. One cell per braces, its fields named (designated
# initializers): a field a cell does not name has the default of the struct matmul_forced_form_cell.
_FORCED_PART = re.sub(
    r"//[^\n]*",
    "",
    _HEADER.partition("matmul_forced_form_cells[] = {")[2].split("};")[0],
)
_FORCED_DEFAULTS = {
    "several": "false",
    "sections": "0",
    "max_h": "0xFFFF",
    "in0_only": "false",
}


def _forced_cell_fields(cell: str) -> dict:
    fields = dict(_FORCED_DEFAULTS)
    for item in cell.split(","):
        name, _, value = item.partition("=")
        fields[name.strip().lstrip(".")] = value.strip()
    return fields


_FORCED_CELLS = [
    (
        f["fidelity"].removeprefix("MathFidelity::"),
        int(f["sync"]),
        int(f["min_k"], 0),
        int(f["max_k"], 0),
        f["fp32_dest"] == "true",
        DataFormat[f["in"].removeprefix("DataFormat::")],
        DataFormat[f["out"].removeprefix("DataFormat::")],
        DataFormat[f["pack"].removeprefix("DataFormat::")],
        int(f["min_w"], 0),
        int(f["max_w"], 0),
        int(f["min_h"], 0),
        f["wide"] == "true",
        f["form"].strip("'"),
        f["several"] == "true",
        int(f["sections"], 0),
        int(f["max_h"], 0),
        f["in0_only"] == "true",
    )
    for f in map(_forced_cell_fields, re.findall(r"\{([^{}]*)\}", _FORCED_PART))
]
assert len(_FORCED_CELLS) == _FORCED_PART.count(
    ".fidelity"
), "a cell of matmul_forced_form_cells did not parse"
assert _FORCED_CELLS, "matmul_forced_form_cells not found in llk_matmul_forms.h"


def m2_row_mop(fidelity, h, w, kb, fp32_dest, out_format, pack_format) -> bool:
    return (fidelity != MathFidelity.LoFi or w >= 6 or (h * w >= 8 and kb > 1)) and (
        fp32_dest
        or (out_format != DataFormat.Float32 and pack_format != DataFormat.Float32)
    )


def main_form_cell(
    fidelity,
    kb,
    fp32_dest,
    in_format,
    out_format,
    pack_format,
    several_blocks=False,
    row_tiles=0,
    full_sync=False,
    min_side=99,
    in_format_b=None,
    ct=0,
    rt=0,
    throttle=0,
    l1_acc=False,
    nb=1,
) -> bool:
    """matmul_form_k of llk_matmul_forms.h for 32x32 tiles: whether the cell keeps main's form (matmul_grid_main_form or matmul_tiny_main_form);
    in_format is in1 (SrcA), in_format_b in0 (SrcB, in1's when not given)."""
    in0 = in_format if in_format_b is None else in_format_b
    half = not full_sync
    return grid_main_cell(
        fidelity,
        half,
        fp32_dest,
        in_format,
        in0,
        out_format,
        rt,
        ct,
        kb,
        throttle,
        l1_acc,
        nb,
    ) or tiny_main_cell(
        fidelity, half, fp32_dest, in_format, in0, out_format, 32, 32, rt, ct, kb
    )


def mixed_main_form(
    fidelity, kb, fp32_dest, in_format, in_format_b, out_format, full_sync, ct=0, rt=0
) -> bool:
    """main_form_cell of a block of ct x rt tiles with in0 and in1 formats (in_format is in1, in_format_b in0); the keyed forms stay off these cells."""
    return main_form_cell(
        fidelity,
        kb,
        fp32_dest,
        in_format,
        out_format,
        out_format,
        False,
        0,
        full_sync,
        99,
        in_format_b,
        ct,
        rt,
    )


def forced_form(
    fidelity,
    kb,
    fp32_dest,
    in_format,
    out_format,
    pack_format,
    full_sync,
    rt,
    ct,
    several_blocks=False,
    sections=1,
    in_format_b=None,
) -> str:
    """matmul_forced_form of llk_matmul_forms.h: 'R', 'h', 'r' or '' (the table's form), for a block of rt x ct tiles."""
    for (
        fid,
        sync,
        mink,
        maxk,
        acc,
        i,
        o,
        p,
        minw,
        maxw,
        minh,
        wide,
        form,
        several,
        sec,
        maxh,
        in0_only,
    ) in _FORCED_CELLS:
        if (
            fid == fidelity.name
            and sync == (1 if full_sync else 0)
            and mink <= kb <= maxk
            and acc == fp32_dest
            and (
                i in (in_format, in_format_b)
                if in_format_b is not None
                else in_format == i
            )
            and (
                not in0_only or (in_format if in_format_b is None else in_format_b) == i
            )
            and out_format == o
            and pack_format == p
            and minw <= ct <= maxw
            and rt >= minh
            and rt <= maxh
            and (not wide or ct >= rt)
            and (not several or several_blocks)
            and (sec == 0 or (sections == 1 if sec == 1 else sections > 1))
        ):
            return form
    return ""


def lofi_row8_row_mop_off(
    fidelity, half_sync, fp32_dest, in1, out, rt, ct, kb, throttle=0
) -> bool:
    """llk_matmul_forms.h matmul_lofi_row8_row_mop_off."""
    return (
        fidelity.name == "LoFi"
        and half_sync
        and not fp32_dest
        and throttle == 0
        and kb == 1
        and rt == 1
        and ct == 8
        and in1 in (DataFormat.Bfp8, DataFormat.Bfp8_b, DataFormat.Bfp4_b)
        and out in (DataFormat.Bfp8, DataFormat.Bfp8_b, DataFormat.Float16_b)
    )


def custom_main_unpack(fidelity, half_sync, in0, in1, out) -> bool:
    """The cells of the custom matmul test that run main's unpack (the test passes it as the unpack of the call): LoFi half sync with Float16_b in0 and in1 and a Bfp8_b output."""
    return (
        fidelity.name == "LoFi"
        and half_sync
        and in0 == DataFormat.Float16_b
        and in1 == DataFormat.Float16_b
        and out == DataFormat.Bfp8_b
    )


def hifi4_tile_k4_row_mop_off(
    fidelity, half_sync, fp32_dest, in1, in0, out, rt, ct, kb, throttle=0
) -> bool:
    """llk_matmul_forms.h matmul_hifi4_tile_k4_row_mop_off."""
    return (
        fidelity.name == "HiFi4"
        and half_sync
        and fp32_dest
        and throttle == 0
        and kb == 4
        and rt == 1
        and ct == 1
        and out == DataFormat.Float32
        and in0 == in1
        and in1 in (DataFormat.Float16_b, DataFormat.Bfp8_b)
    )


# matmul_row_mop_off_cells of llk_matmul_forms.h, parsed from it: (fidelity, half sync, 32-bit DEST, in1, in0, output, rt, ct)
_ROW_MOP_OFF_CELLS = set(_header_table("matmul_row_mop_off_cells", False))


def row_mop_off(
    fidelity, half_sync, fp32_dest, in1, in0, out, rt, ct, kb, throttle=0
) -> bool:
    """llk_matmul_forms.h matmul_row_mop_off."""
    if lofi_row8_row_mop_off(
        fidelity, half_sync, fp32_dest, in1, out, rt, ct, kb, throttle
    ) or hifi4_tile_k4_row_mop_off(
        fidelity, half_sync, fp32_dest, in1, in0, out, rt, ct, kb, throttle
    ):
        return True
    return (
        throttle == 0
        and kb == 1
        and (fidelity.name, bool(half_sync), bool(fp32_dest), in1, in0, out, rt, ct)
        in _ROW_MOP_OFF_CELLS
    )


def row_mop_form(
    fidelity,
    kb,
    fp32_dest,
    in_format,
    out_format,
    full_sync,
    rt,
    ct,
    several_blocks=False,
    sections=1,
    in_format_b=None,
) -> str:
    """matmul_row_mop_form of llk_matmul_forms.h: the forced form that replaces the opt-in row MOP ('' where it stays): any forced cell at half sync, 'R' and 'h' at full sync."""
    form = forced_form(
        fidelity,
        kb,
        fp32_dest,
        in_format,
        out_format,
        out_format,
        full_sync,
        rt,
        ct,
        False,  # the header's matmul_row_mop_form passes several_blocks false whatever the caller says
        sections,
        in_format_b=in_format_b,
    )
    return form if form and (not full_sync or form in ("R", "h")) else ""


_SHORT = {
    DataFormat.Float16_b: "F16b",
    DataFormat.Bfp8_b: "B8",
    DataFormat.Bfp4_b: "B4",
    DataFormat.Float32: "F32",
    DataFormat.Float16: "F16",
    DataFormat.Bfp8: "B8x",
    DataFormat.Bfp2_b: "B2",
    DataFormat.Int8: "I8",
    DataFormat.UInt8: "U8",
    DataFormat.Int32: "I32",
}

# matmul_grid_main_cells: one 64-bit literal per cell in llk_matmul_forms.h, decoded here with the layout documented above the table, one byte per field
# (two nibbles where a byte holds two): fidelity, l1_acc | half_sync, fp32_acc | in1 | in0 | out | rt, ct | kt | throttle, nb.
# Row: (fidelity, half sync, accumulate, in1, in0, output, rt, ct, k steps, throttle, packer L1 accumulate, inner blocks)
_HW_FORMAT = {value: fmt for fmt, value in BLACKHOLE_DATA_FORMAT_ENUM_VALUES.items()}
_GRID_PART = _HEADER.partition("matmul_grid_main_cells[] = {")[2].split("};")[0]


def _decode_grid_cell(v: int):
    in1, in0, out = (
        _SHORT.get(_HW_FORMAT.get((v >> shift) & 0xFF)) for shift in (40, 32, 24)
    )
    return (
        MathFidelity((v >> 60) & 0xF).name,
        bool((v >> 52) & 0xF),
        bool((v >> 48) & 0xF),
        in1,
        in0,
        out,
        (v >> 20) & 0xF,
        (v >> 16) & 0xF,
        (v >> 8) & 0xFF,
        (v >> 4) & 0xF,
        bool((v >> 56) & 0xF),
        v & 0xF,
    )


_GRID_CELLS = [
    int(c.replace("'", ""), 16) for c in re.findall(r"0x([0-9A-Fa-f']+)", _GRID_PART)
]
assert _GRID_CELLS, "matmul_grid_main_cells not found in llk_matmul_forms.h"
# a cell with a format that has no short name here can never be asked for (_grid_key returns None for it)
_GRID_MAIN_ROWS = tuple(
    row for row in map(_decode_grid_cell, _GRID_CELLS) if None not in row[3:6]
)
_GRID_MAIN = frozenset(_GRID_MAIN_ROWS)


def _grid_key(
    fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kb, throttle, l1_acc, nb
):
    """The 12 field key of the _GRID_MAIN_ROWS family of tables; None when a format has no short name."""
    try:
        return (
            fidelity.name,
            half_sync,
            fp32_acc,
            _SHORT[in1],
            _SHORT[in0],
            _SHORT[out],
            rt,
            ct,
            kb,
            throttle,
            bool(l1_acc),
            nb,
        )
    except KeyError:
        return None


# Cells where the ttsync unpack init stall (about 11 cycles per kernel) costs more than its loop gain: the matmul_ttsync_off_cells list of llk_matmul_forms.h, parsed from it
_TTSYNC_OFF = tuple(
    (
        MathFidelity[f],
        DataFormat[a],
        DataFormat[b],
        DataFormat[o],
        int(ct),
        int(rt),
        int(kt),
    )
    for f, a, b, o, ct, rt, kt in re.findall(
        r"\{MathFidelity::(\w+), DataFormat::(\w+), DataFormat::(\w+), DataFormat::(\w+), (\d+), (\d+), (\d+)\},",
        _HEADER.partition("matmul_ttsync_off_cells[] = {")[2].split("};")[0],
    )
)
assert _TTSYNC_OFF, "matmul_ttsync_off_cells not found in llk_matmul_forms.h"


def matmul_unpack_ttsync_cell(
    math_fidelity, half, f32_acc, in_f, in_b, out_f, rt_dim, ct_dim, kt_dim
) -> bool:
    """Whether the ttsync unpack (unpack_auto_ttsync) is kept for a block: the cells where it measured 0 slower than the context poll over 1440 small-block rows (ABBA, both
    orders), the same cells bmm_unpack_auto_ttsync takes in the metal2 matmul kernel. llk_matmul_forms.h matmul_unpack_ttsync_cell is the C++ twin, which runs the default unpack elsewhere.
    """
    if (math_fidelity, in_f, in_b, out_f, ct_dim, rt_dim, kt_dim) in _TTSYNC_OFF:
        return False
    fid = math_fidelity
    one = rt_dim == 1 and ct_dim == 1
    if kt_dim >= 5:
        take = one and fid in (MathFidelity.HiFi2, MathFidelity.LoFi)
    elif kt_dim >= 2:
        take = (
            one
            and (
                fid in (MathFidelity.HiFi2, MathFidelity.LoFi)
                or (fid == MathFidelity.HiFi3 and half)
            )
            and not (
                fid == MathFidelity.HiFi3
                and in_f == DataFormat.Float16_b
                and out_f == DataFormat.Float32
                and not f32_acc
            )
        ) or (fid == MathFidelity.LoFi and half and rt_dim <= 2 and ct_dim <= 2)
        if (
            fid == MathFidelity.LoFi
            and rt_dim == 1
            and ct_dim == 2
            and in_f == DataFormat.Float32
            and out_f == DataFormat.Float16_b
        ):
            take = False
        if rt_dim == 2 and ct_dim == 2 and in_f == DataFormat.Float32:
            take = False
        # a 2x1 block of Float32 to Float32 with a 16-bit DEST reads 0.3 cycles slower than the poll form
        if (
            fid == MathFidelity.LoFi
            and rt_dim == 2
            and ct_dim == 1
            and in_f == out_f == DataFormat.Float32
            and not f32_acc
        ):
            take = False
    else:
        take = (
            one
            and half
            and fid in (MathFidelity.HiFi2, MathFidelity.LoFi)
            and not (
                in_f == DataFormat.Float32
                and out_f == DataFormat.Float32
                and not f32_acc
            )
            and not (
                fid == MathFidelity.HiFi2
                and in_f == DataFormat.Bfp8_b
                and out_f == DataFormat.Float32
                and f32_acc
            )
            and not (
                fid == MathFidelity.HiFi2
                and in_f == DataFormat.Float16_b
                and out_f == DataFormat.Float32
                and not f32_acc
            )
        )
    return take


def reinit_main_block(fidelity, half_sync, rt, ct, kb, throttle, l1_acc, nb) -> bool:
    """Full sync blocks of two tiles whose keyed row form re-initialises slower than main's tile form without reading faster (llk_matmul_forms.h matmul_reinit_main_block)."""
    return (
        not half_sync
        and throttle == 0
        and not l1_acc
        and nb == 1
        and kb == 1
        and rt * ct == 2
        and (fidelity.name == "LoFi" or (fidelity.name == "HiFi2" and rt == 2))
    )


def half_two_tile_main_block(
    fidelity, half_sync, in1, in0, out, rt, ct, kb, throttle
) -> bool:
    """HiFi2 half sync blocks of two tiles and one K tile into Float16_b from Float16_b or Float32 operands (llk_matmul_forms.h matmul_half_two_tile_main_block)."""
    wide = (DataFormat.Float16_b, DataFormat.Float32)
    return (
        fidelity.name == "HiFi2"
        and half_sync
        and throttle == 0
        and kb == 1
        and rt * ct == 2
        and out == DataFormat.Float16_b
        and in1 in wide
        and in0 in wide
    )


def grid_main_cell(
    fidelity,
    half_sync,
    fp32_acc,
    in1,
    in0,
    out,
    rt,
    ct,
    kb,
    throttle=0,
    l1_acc=False,
    nb=1,
) -> bool:
    """Cells of the perf_matmul_grid sweep (every subblock) where the keyed forms read slower than main's: they keep main's form."""
    if reinit_main_block(fidelity, half_sync, rt, ct, kb, throttle, l1_acc, nb):
        return True
    if half_two_tile_main_block(
        fidelity, half_sync, in1, in0, out, rt, ct, kb, throttle
    ):
        return True
    key = _grid_key(
        fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kb, throttle, l1_acc, nb
    )
    return key is not None and key in _GRID_MAIN


# Half sync single K tile blocks of Float32 output from Bfp8 operands where the half sync end fold reads slower than main's separate phase end: the
# matmul_end_fold_off_cells of llk_matmul_forms.h, parsed from it
# (fidelity, half sync, accumulate, in1, in0, output, rt, ct, k steps, throttle, packer L1 accumulate, inner blocks)
_END_FOLD_OFF_ROWS = tuple(_header_table("matmul_end_fold_off_cells", True))
_END_FOLD_OFF = frozenset(_END_FOLD_OFF_ROWS)


def end_fold_off_cell(
    fidelity,
    half_sync,
    fp32_acc,
    in1,
    in0,
    out,
    rt,
    ct,
    kb,
    throttle=0,
    l1_acc=False,
    nb=1,
) -> bool:
    key = _grid_key(
        fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kb, throttle, l1_acc, nb
    )
    return key is not None and key in _END_FOLD_OFF


# The harness-only cell tables of matmul_harness_forms.h (tests/helpers/include), parsed here: the header is the source of truth. A row is
# (fidelity, half sync, accumulate, in1, in0, output, rt, ct, k steps, throttle, packer L1 accumulate, inner blocks), as _GRID_MAIN_ROWS.
_HARNESS_HEADER = (
    Path(__file__).resolve().parents[2] / "helpers/include/matmul_harness_forms.h"
).read_text()


def _harness_cell_rows(table: str) -> tuple:
    body = _HARNESS_HEADER.partition(table + "[] = {")[2].split("};")[0]
    cells = re.findall(
        r"\{MathFidelity::(\w+), (true|false), (true|false), DataFormat::(\w+), DataFormat::(\w+), DataFormat::(\w+), "
        r"(\d+), (\d+), (\d+), (\d+), (true|false), (\d+)\}",
        body,
    )
    assert cells, f"{table} not found in matmul_harness_forms.h"
    return tuple(
        (
            fid,
            sync == "true",
            acc == "true",
            _SHORT[DataFormat[i1]],
            _SHORT[DataFormat[i0]],
            _SHORT[DataFormat[o]],
            int(rt),
            int(ct),
            int(kt),
            int(thr),
            l1 == "true",
            int(nb),
        )
        for fid, sync, acc, i1, i0, o, rt, ct, kt, thr, l1, nb in cells
    )


# Half sync cells whose DEST flip drops the base write that the keep rule keeps for Bfp8_b outputs at LoFi and HiFi2: matmul_keep_flip_off_cells of matmul_harness_forms.h
_KEEP_FLIP_OFF_ROWS = _harness_cell_rows("matmul_keep_flip_off_cells")
_KEEP_FLIP_OFF = frozenset(_KEEP_FLIP_OFF_ROWS)


def keep_flip_write(
    fidelity,
    half_sync,
    fp32_acc,
    in1,
    in0,
    out,
    rt,
    ct,
    kb,
    throttle=0,
    l1_acc=False,
    nb=1,
) -> bool:
    """matmul_keep_flip_write of llk_matmul_forms.h: whether the half sync DEST flip keeps its base write."""
    if out != DataFormat.Bfp8_b or fidelity not in (
        MathFidelity.LoFi,
        MathFidelity.HiFi2,
    ):
        return False
    key = _grid_key(
        fidelity, half_sync, fp32_acc, in1, in0, out, rt, ct, kb, throttle, l1_acc, nb
    )
    return key is None or key not in _KEEP_FLIP_OFF


# Tiny tile cells (in0 height or in1 width under 32) where the keyed forms and the tiny module's extra keys read slower than main's: they keep main's unpack and math;
# the matmul_tiny_main_cells of llk_matmul_forms.h, parsed from it
# (fidelity, half sync, accumulate, in1, in0, output, in0 tile height, in1 tile width, rt, ct, k steps)
_TINY_MAIN_ROWS = tuple(_header_table("matmul_tiny_main_cells", True))
_TINY_MAIN = frozenset(_TINY_MAIN_ROWS)


def tiny_main_cell(
    fidelity, half_sync, fp32_acc, in1, in0, out, r0, c1, rt, ct, kb
) -> bool:
    if (
        fidelity.name == "HiFi2"
        and half_sync
        and r0 < 32
        and c1 == 32
        and kb == 1
        and rt * ct == 2
        and out == DataFormat.Float16_b
    ):
        return True
    try:
        key = (
            fidelity.name,
            half_sync,
            fp32_acc,
            _SHORT[in1],
            _SHORT[in0],
            _SHORT[out],
            r0,
            c1,
            rt,
            ct,
            kb,
        )
    except KeyError:
        return False
    return key in _TINY_MAIN
