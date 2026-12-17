# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The grid tables of helpers/matmul_prod_keys.py are the ones of llk_matmul_forms.h (the kernels' cells, nb = 1) and matmul_harness_forms.h (the harness cells of
nb > 1): parsed from the headers, so a cell the kernels do not keep on main's form is not kept by the harness either. Host-only: no toolchain, no device.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from helpers import matmul_prod_keys
from helpers.llk_params import MathFidelity

HEADER = (
    Path(__file__).resolve().parents[3] / "tt_llk_blackhole/llk_lib/llk_matmul_forms.h"
).read_text()
HARNESS_HEADER = (
    Path(__file__).resolve().parents[2] / "helpers/include/matmul_harness_forms.h"
).read_text()


def _table_cells(header, table):
    part = header.partition(table + "[] = {")[2].split("};")[0]
    return [
        int(lit.replace("'", ""), 16) for lit in re.findall(r"0x[0-9a-fA-F']+", part)
    ]


def _header_cells():
    """The kernels' table and the harness table, as one list sorted by value."""
    return sorted(_production_cells() + _harness_cells())


def _production_cells():
    return _table_cells(HEADER, "matmul_grid_main_cells")


def _harness_cells():
    return _table_cells(HARNESS_HEADER, "matmul_harness_grid_main_cells")


def _kept_rows(cells):
    # a cell with a format that has no short name in matmul_prod_keys can never be asked for, so the table leaves it out
    rows = [matmul_prod_keys._decode_grid_cell(cell) for cell in cells]
    return [row for row in rows if None not in row[3:6]]


def test_production_table_holds_only_blocks_of_one_inner_block():
    # the kernels pass nb = 1 (the lowest nibble of a literal); the cells of nb > 1 are the harness table's
    cells = _production_cells()
    assert cells, "matmul_grid_main_cells not found in llk_matmul_forms.h"
    assert cells == sorted(
        set(cells)
    ), "the production table is not strictly increasing"
    assert all((cell & 0xF) == 1 for cell in cells)


def test_harness_table_holds_only_blocks_of_several_inner_blocks():
    cells = _harness_cells()
    assert cells, "matmul_harness_grid_main_cells not found in matmul_harness_forms.h"
    assert cells == sorted(set(cells)), "the harness table is not strictly increasing"
    assert all((cell & 0xF) > 1 for cell in cells)
    assert not set(cells) & set(_production_cells())
    assert list(matmul_prod_keys._HARNESS_GRID_MAIN_ROWS) == _kept_rows(cells)
    assert list(matmul_prod_keys._PROD_GRID_MAIN_ROWS) == _kept_rows(
        _production_cells()
    )


def test_grid_main_table_has_every_header_cell():
    cells = _header_cells()
    assert cells, "matmul_grid_main_cells not found in llk_matmul_forms.h"
    assert len(set(cells)) == len(cells), "duplicate cell literals in the header"
    kept = _kept_rows(cells)
    assert kept
    assert list(matmul_prod_keys._GRID_MAIN_ROWS) == kept
    assert matmul_prod_keys._GRID_MAIN == frozenset(kept)


def test_grid_main_table_fields_follow_the_header_layout():
    # fidelity, l1_acc | half_sync, fp32_acc | in1 | in0 | out | rt, ct | kt | throttle, nb
    for cell in _header_cells():
        row = matmul_prod_keys._decode_grid_cell(cell)
        if None in row[3:6]:
            continue
        assert row in matmul_prod_keys._GRID_MAIN
        assert MathFidelity[row[0]].value == cell >> 60
        assert (row[10], row[1], row[2]) == (
            bool((cell >> 56) & 0xF),
            bool((cell >> 52) & 0xF),
            bool((cell >> 48) & 0xF),
        )
        assert (row[6], row[7], row[8], row[9], row[11]) == (
            (cell >> 20) & 0xF,
            (cell >> 16) & 0xF,
            (cell >> 8) & 0xFF,
            (cell >> 4) & 0xF,
            cell & 0xF,
        )


# The C++ DataFormat values a cell's format bytes hold; a standalone tt-llk checkout does not have the metal firmware headers
_TENSIX_TYPES = (
    Path(__file__).resolve().parents[4]
    / "hw/inc/internal/tt-1xx/blackhole/tensix_types.h"
)


def test_grid_main_table_formats_follow_the_header_key():
    # _decode_grid_cell is not used here: the bytes of in1, in0 and out come from the key matmul_grid_main_form builds, their names from the C++ enum
    if not _TENSIX_TYPES.is_file():
        pytest.skip(f"{_TENSIX_TYPES} is not part of this checkout")
    enum = _TENSIX_TYPES.read_text().partition("enum class DataFormat")[2]
    names = {
        int(value, 0): name
        for name, value in re.findall(
            r"(\w+) = (0x[0-9a-fA-F]+|\d+)", enum.split("};")[0]
        )
    }
    shifts = dict(re.findall(r"std::uint64_t\((in1|in0|out)\) << (\d+)", HEADER))
    assert sorted(shifts) == ["in0", "in1", "out"]
    formats = [
        tuple(
            _SHORT_OF.get(names[(cell >> int(shifts[f])) & 0xFF])
            for f in ("in1", "in0", "out")
        )
        for cell in _header_cells()
    ]
    assert [row[3:6] for row in matmul_prod_keys._GRID_MAIN_ROWS] == [
        f for f in formats if None not in f
    ]


# The small cell tables of the module are parsed from the header as well. The check below reads the header with a second, token based parser
# (not the module's) and compares row by row, so a cell the module misreads or drops makes it fail.
_SHORT_OF = {fmt.name: short for fmt, short in matmul_prod_keys._SHORT.items()}
_TABLES = {
    # table in the header: (fields per cell, module table, formats as short names)
    "matmul_row_mop_off_cells": (
        8,
        lambda: list(matmul_prod_keys._ROW_MOP_OFF_CELLS),
        False,
    ),
    "matmul_end_fold_off_cells": (
        12,
        lambda: list(matmul_prod_keys._END_FOLD_OFF_ROWS),
        True,
    ),
    "matmul_tiny_main_cells": (
        11,
        lambda: list(matmul_prod_keys._TINY_MAIN_ROWS),
        True,
    ),
}


def _tokens_of_table(header: str, name: str, fields: int, short: bool):
    body = re.sub(r"//[^\n]*", "", header.partition(f"{name}[] = {{")[2].split("};")[0])
    toks = re.findall(r"MathFidelity::\w+|DataFormat::\w+|true|false|\d+", body)
    assert toks and len(toks) % fields == 0, f"{name}: {len(toks)} tokens"
    rows = []
    for i in range(0, len(toks), fields):
        row = []
        for tok in toks[i : i + fields]:
            if tok.startswith("MathFidelity::"):
                row.append(tok[len("MathFidelity::") :])
            elif tok.startswith("DataFormat::"):
                fmt = tok[len("DataFormat::") :]
                row.append(
                    _SHORT_OF[fmt] if short else matmul_prod_keys.DataFormat[fmt]
                )
            elif tok in ("true", "false"):
                row.append(tok == "true")
            else:
                row.append(int(tok))
        rows.append(tuple(row))
    return rows


@pytest.mark.parametrize("name", sorted(_TABLES))
def test_small_cell_tables_are_the_header_tables(name):
    fields, module_rows, short = _TABLES[name]
    header_rows = _tokens_of_table(HEADER, name, fields, short)
    assert header_rows
    assert sorted(map(repr, set(module_rows()))) == sorted(map(repr, set(header_rows)))
    assert len(module_rows()) in (len(header_rows), len(set(header_rows)))


@pytest.mark.parametrize("name", sorted(_TABLES))
def test_small_cell_table_check_fails_on_a_header_change(name):
    # the comparison above must be able to fail: the header with its first cell dropped no longer matches the module
    fields, module_rows, short = _TABLES[name]
    table = HEADER.partition(f"{name}[] = {{")[2].split("};")[0]
    first = re.search(r"\{[^{}]*\},?", table).group(0)
    mutated = HEADER.replace(first, "", 1)
    assert mutated != HEADER
    changed = _tokens_of_table(mutated, name, fields, short)
    assert set(changed) != set(module_rows())
