# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only self-checks of the test library itself (llk2_common.py): the layout, quantization and metric helpers
every op's golden goes through, against independent computations (the harness's own tilize, torch casts), plus
negative controls proving the comparison rules detect the errors they are meant to. No device.
"""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.tilize_untilize import tilize_block
from llk2_common import (
    TILE_DATUMS,
    edge_samples,
    golden_out,
    make_operand,
    metrics,
    quantize,
    tilize,
    untilize,
    verdict,
)

pytestmark = pytest.mark.host
F = DataFormat


@pytest.mark.parametrize("rows,cols", [(32, 32), (64, 96), (96, 64)])
def test_tilize_matches_harness(rows, cols):
    rm = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    ours = tilize(rm.double(), rows, cols)
    theirs = tilize_block(rm, [rows, cols], F.Float32).flatten().double()
    assert torch.equal(ours, theirs)
    assert torch.equal(untilize(ours, rows, cols), rm.double())


@pytest.mark.parametrize("fmt", [F.Float16_b, F.Float32, F.Float16])
def test_quantize_matches_torch_cast(fmt):
    x = (
        torch.randn(
            4096, generator=torch.Generator().manual_seed(1), dtype=torch.float64
        )
        * 100
    )
    dtype = {
        F.Float16_b: torch.bfloat16,
        F.Float32: torch.float32,
        F.Float16: torch.float16,
    }[fmt]
    assert torch.equal(quantize(x, fmt), x.to(dtype).double())


def test_bfp8_quantize_is_idempotent_and_close():
    x = make_operand(32, 64, F.Bfp8_b, seed=3).tiled
    assert torch.equal(
        quantize(x, F.Bfp8_b), x
    ), "a Bfp8_b value re-quantizes to itself"
    raw = torch.randn(
        2048, generator=torch.Generator().manual_seed(4), dtype=torch.float64
    )
    assert torch.corrcoef(torch.stack([raw, quantize(raw, F.Bfp8_b)]))[0, 1] > 0.999


@pytest.mark.parametrize("fmt", [F.Float16_b, F.Float32, F.Bfp8_b, F.Int32, F.UInt16])
def test_operand_seeded_and_edges(fmt):
    a = make_operand(64, 64, fmt, edges=True, seed=5)
    b = make_operand(64, 64, fmt, edges=True, seed=5)
    assert torch.equal(a.tiled, b.tiled), "stimuli are reproducible"
    e = (
        quantize(edge_samples(fmt), fmt)
        if fmt not in (F.Int32, F.UInt16)
        else edge_samples(fmt)
    )
    if (
        fmt is not F.Bfp8_b
    ):  # bfp8 edges share an exponent with the rest of the block row
        assert torch.equal(a.tiled[: len(e)], e)
    if fmt is F.Int32:
        assert a.tiled.min() > -(
            2**31
        ), "-2^31 has no sign-magnitude Dest form (CONTRACT.md OP-COPY)"


def test_golden_out_identity_is_exact():
    a = make_operand(64, 96, F.Float16_b, edges=True)
    ok, m = verdict(golden_out(a.rm, F.Float16_b), a.tiled, F.Float16_b, exact=True)
    assert ok and m["exact_frac"] == 1.0


def test_metrics_ulp():
    g = torch.tensor([1.0, 2.0, -3.0], dtype=torch.float64)
    r = g.clone()
    r[1] = float(
        torch.tensor([2.0], dtype=torch.bfloat16)
        .view(torch.int16)
        .add(1)
        .view(torch.bfloat16)[0]
    )
    m = metrics(g, r, F.Float16_b)
    assert m["max_ulp"] == 1 and m["exact_frac"] == pytest.approx(2 / 3)


# ---- negative controls of the comparison rules ----------------------------------------------------------------


@pytest.mark.negative_control
def test_negctl_exact_detects_one_ulp():
    a = make_operand(32, 32, F.Float16_b).tiled
    b = a.clone()
    b[100] = float(
        torch.tensor([b[100]], dtype=torch.bfloat16)
        .view(torch.int16)
        .add(1)
        .view(torch.bfloat16)[0]
    )
    assert not verdict(a, b, F.Float16_b, exact=True)[0]


@pytest.mark.negative_control
def test_negctl_pcc_detects_swapped_tiles():
    a = make_operand(32, 64, F.Float16_b).tiled
    b = torch.cat([a[TILE_DATUMS:], a[:TILE_DATUMS]])
    assert not verdict(a, b, F.Float16_b, pcc_min=0.9999)[0]


@pytest.mark.negative_control
def test_negctl_nan_mismatch_detected():
    a = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float64)
    b = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    assert not verdict(a, b, F.Float16_b, exact=True)[0]


@pytest.mark.negative_control
def test_negctl_tilize_transposed_faces_detected():
    rm = torch.arange(32 * 32, dtype=torch.float64).reshape(32, 32)
    assert not torch.equal(tilize(rm, 32, 32), tilize(rm.T.contiguous(), 32, 32))
