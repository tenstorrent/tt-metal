# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Configuration-set checks for portable Blackhole/Quasar matmul parity."""

import os
from functools import cache
from pathlib import Path

import compare_test_and_perf as cmp
import torch
from helpers.format_config import DataFormat
from helpers.golden_generators import MatmulGolden
from helpers.llk_params import DestAccumulation, DestSync, MathFidelity, Transpose
from helpers.matmul_sweep import matmul_fits_l1, matmul_tile_count

ROOT = Path(cmp.__file__).resolve().parent


@cache
def _module(name, arch):
    """Import a test module under ``arch``: the case sets depend on it, not on the arch this suite runs under."""
    saved = os.environ.get("CHIP_ARCH")
    try:
        return cmp.import_test_module(ROOT / name, ROOT, arch)
    finally:
        if saved is None:
            os.environ.pop("CHIP_ARCH", None)
        else:
            os.environ["CHIP_ARCH"] = saved
        cmp._clear_chip_arch_cache()


def _quasar():
    return _module("quasar/test_matmul_quasar.py", "quasar")


def _qsr_key(case):
    plain = _quasar().plain
    return (
        repr(case.formats),
        case.math_fidelity,
        case.dest_sync,
        case.dest_acc,
        tuple(tuple(dim) for dim in plain(case.input_tile_dimensions)),
        plain(case.rt_dim),
        plain(case.ct_dim),
        plain(case.kt_dim),
        case.unpack_transpose_faces,
        case.register_format_hint,
        case.enable_direct_indexing,
    )


def _bh_key(row):
    tile_dims = row.get("input_tile_dimensions", _quasar().FULL_MATMUL_SHAPES[0])
    return (
        repr(row["formats"]),
        row["math_fidelity"],
        row["dest_sync"],
        row["dest_acc"],
        tuple(tuple(dim) for dim in tile_dims),
        row["rt_dim"],
        row["ct_dim"],
        row["kt_dim"],
        row.get("unpack_transpose_faces", Transpose.No),
        None,
        False,
    )


def _portable_bh_row(row):
    formats = row["formats"]
    portable = {DataFormat.Float16_b, DataFormat.Float32}
    return (
        formats.input_format in portable
        and formats.input_format_B == formats.input_format
        and formats.output_format in portable
        and (
            formats.output_format != DataFormat.Float32
            or row["dest_acc"] == DestAccumulation.Yes
        )
        and (
            formats.input_format != DataFormat.Float16_b
            or row["math_fidelity"].name == "LoFi"
        )
        and row.get("dst_index", 0) == 0
        and row.get("throttle", 0) == 0
        and row.get("num_blocks", 1) == 1
        and not row.get("row_mop", False)
        and matmul_fits_l1(formats, row["rt_dim"], row["ct_dim"], row["kt_dim"])
    )


def _blackhole_perf_rows():
    module = _module("perf_matmul.py", "blackhole")
    functions = cmp.parametrized_functions(module)
    return [
        row
        for marks in functions.values()
        for row in cmp.axis_value_sets(marks).raw_rows
        if _portable_bh_row(row)
    ]


def test_every_portable_one_block_blackhole_perf_row_is_owned_on_quasar():
    # Owned by the shared Quasar case lists. Quasar perf times a SyncFull row only next to its
    # SyncHalf twin, so a Blackhole Full-only shape (e.g. 1x16 at a 16-bit Dest) is golden-checked
    # on Quasar but not timed there.
    bh = {_bh_key(row) for row in _blackhole_perf_rows()}
    qsr = {
        _qsr_key(case)
        for case in _quasar().QUASAR_PERF_LONG_MATMUL_CASES
        + _quasar().QUASAR_PERF_MATH_MATMUL_CASES
        if case.register_format_hint is None
    }

    assert bh <= qsr


def test_quasar_published_matmul_case_keys_are_unique_within_each_family():
    for cases in (
        _quasar().QUASAR_PERF_LONG_MATMUL_CASES,
        _quasar().QUASAR_PERF_MATH_MATMUL_CASES,
    ):
        keys = [_qsr_key(case) for case in cases if case.register_format_hint is None]
        assert len(keys) == len(set(keys))


def test_quasar_parity_rows_reject_illegal_dest_and_fidelity_combinations():
    cases = (
        _quasar().QUASAR_PERF_LONG_MATMUL_CASES
        + _quasar().QUASAR_PERF_MATH_MATMUL_CASES
    )
    for case in cases:
        if case.formats.output_format.is_32_bit():
            assert case.dest_acc == DestAccumulation.Yes
        if case.formats.input_format == DataFormat.Float16_b:
            assert case.math_fidelity == MathFidelity.LoFi


def test_long_k_covers_both_unpack_reuse_directions_and_rejects_l1_overflow():
    keys = [_qsr_key(case) for case in _quasar().QUASAR_PERF_LONG_MATMUL_CASES]
    assert all(key[7] == 32 for key in keys)
    assert any(key[5] > key[6] for key in keys)
    assert any(key[5] <= key[6] for key in keys)
    assert all(
        matmul_fits_l1(
            case.formats, *map(_quasar().plain, (case.rt_dim, case.ct_dim, case.kt_dim))
        )
        for case in _quasar().QUASAR_PERF_LONG_MATMUL_CASES
    )


def test_math_family_has_real_transpose_tiny_and_repeated_handoff_coverage():
    keys = [_qsr_key(case) for case in _quasar().QUASAR_PERF_MATH_MATMUL_CASES]
    assert any(key[8] == Transpose.Yes for key in keys)
    assert any(key[4] != _quasar().FULL_MATMUL_SHAPES[0] for key in keys)
    assert _quasar().QUASAR_DEST_HANDOFF_CASES
    assert all(_qsr_key(case)[7] == 1 for case in _quasar().QUASAR_DEST_HANDOFF_CASES)


def test_tile_count_multiplies_repeated_work_not_internal_dest_partitioning():
    assert matmul_tile_count(8, 1, 4) == 32
    assert matmul_tile_count(8, 1, 4, num_blocks=4) == 128
    assert _quasar().matmul_tile_count is matmul_tile_count


def test_bfloat16_dest_golden_rounds_between_k_tiles():
    torch.manual_seed(7)
    a = torch.rand(32, 64, dtype=torch.bfloat16)
    b = torch.rand(64, 32, dtype=torch.bfloat16)
    golden = MatmulGolden()

    actual = golden(
        a.flatten(),
        b.flatten(),
        DataFormat.Float16_b,
        MathFidelity.LoFi,
        input_A_dimensions=(32, 64),
        input_B_dimensions=(64, 32),
        input_A_format=DataFormat.Float16_b,
        input_B_format=DataFormat.Float16_b,
        math_format=DataFormat.Float16_b,
        dest_acc=DestAccumulation.No,
    )
    masked_a, masked_b = golden._prepare_fidelity_operands(
        a.flatten(), b.flatten(), DataFormat.Float16_b, 0
    )
    masked_a, masked_b = masked_a.reshape(32, 64), masked_b.reshape(64, 32)
    expected = torch.zeros((32, 32), dtype=torch.bfloat16)
    for k0 in range(0, 64, 32):
        product = torch.matmul(
            masked_a[:, k0 : k0 + 32].to(torch.float64),
            masked_b[k0 : k0 + 32, :].to(torch.float64),
        )
        expected = (expected.to(torch.float64) + product).to(torch.bfloat16)

    assert torch.equal(actual.reshape(32, 32), expected)
    assert not torch.equal(actual.reshape(32, 32), torch.matmul(masked_a, masked_b))


def test_quasar_perf_matmul_has_no_sync_full_only_rows():
    """Every SyncFull row perf_matmul_quasar times has a SyncHalf twin with the same other axes."""
    functions = cmp.parametrized_functions(
        _module("quasar/perf_matmul_quasar.py", "quasar")
    )
    assert functions
    for name, marks in functions.items():
        rows = cmp.axis_value_sets(marks).raw_rows

        def key(row):
            return tuple(
                sorted(
                    (axis, repr(value))
                    for axis, value in row.items()
                    if axis != "dest_sync"
                )
            )

        half = {key(row) for row in rows if row["dest_sync"] == DestSync.Half}
        full_only = [
            row
            for row in rows
            if row["dest_sync"] == DestSync.Full and key(row) not in half
        ]
        assert not full_only, f"{name}: {len(full_only)} SyncFull-only rows"
