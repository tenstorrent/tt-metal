# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MLP half's HALF-HEIGHT form (MlpLayer.rows4: the partial outputs and F as [4, 32] row tiles, token rows 0..3)
against the 8-row program of the same object on the same streams, bit for bit, in the form the model runs the half
(tests/test_g50.py's ``build``: expert layout "tp8g4", arena, the expert matmuls at "p02").

    HY4_MOCK=1 pytest <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k solo        (the root alone: no fabric)
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x -k first       (32 chips)

Checkpoint layer 1, golden rows; per round: F is filled with 77, the 8-row program runs, its F is read; F is filled
with 77 again, the half-height program runs: token rows 0..3 of its F must be the 8-row program's in every bit, token
rows 4..7 zero (HY4_ROWS4_F unset / "sfpu": the reduce's last sum spreads its tiles in DEST) or still 77 ("noc": the
reduce cores write half faces). Then the 8-row program once more: its F must be the first one's (the half-height
program leaves nothing behind). HY4_ROWS4_OPT: the option set of test_g50.py (default "full"; with a row mask also
the rounds with only rows 0..3 decoding, as a pass of at most 4 rows runs). Lines start with HY4_ROWS4."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_mlp.program import HIDDEN, is_mock
from models.experimental.hy4_preview.fused.layer_mlp.tests import test_g50 as G
from models.experimental.hy4_preview.fused.layer_mlp.tests.test_mlp_layer import RUNGS, galaxy, golden_layer

OPT = os.environ.get("HY4_ROWS4_OPT", "full")
ROUNDS = int(os.environ.get("HY4_ROWS4_ROUNDS", "3"))


def run(mlp, rows4, label):
    mlp.set_f(torch.full((8, HIDDEN), 77.0))
    ttnn.synchronize_device(mlp.mesh)
    mlp.rows4 = rows4
    try:
        mlp.run(post=False)
    finally:
        mlp.rows4 = False
    ttnn.synchronize_device(mlp.mesh)
    status = mlp.status()
    assert not status, f"{label}: words not at rest: {status}"
    return mlp.read_root()["f"]


@galaxy
@pytest.mark.parametrize("rung", ["solo", "first"])
def test_rows4(mesh_device, rung):
    if is_mock() and RUNGS[rung] is not None:
        pytest.skip("the mock runs whole-mesh programs only")
    layer = 1
    mlp, w = G.build(mesh_device, OPT, None if is_mock() else layer, "sync", chips=RUNGS[rung])
    form = mlp.rows4_f
    label = f"rows4 [{OPT}, {rung}, F by {form}]"
    if is_mock():
        mlp.run(post=False)
        mlp.rows4 = True
        mlp.run(post=False)
        mlp.rows4 = False
        offsets = {mlp.site_offset}
        logger.info(f"HY4_ROWS4 {label}: both programs prepared on the mock; site offset {offsets}")
        return
    hf = golden_layer(layer)
    steps = hf["streams_mid"].shape[0] // 8
    rest = 0.0 if form == "sfpu" else 77.0
    for round_ in range(ROUNDS):
        rows = slice(8 * (round_ % steps), 8 * (round_ % steps) + 8)
        mlp.set_streams(hf["streams_mid"][rows].float())
        masks = [None] + ([0x0F] if mlp.row_mask else [])
        for mask in masks:
            if mlp.row_mask:
                mlp.set_rows(0xFF if mask is None else mask)
            where = f"{label} round {round_}{'' if mask is None else f' mask {mask:#04x}'}"
            f8 = run(mlp, False, where + " 8-row")
            offset8 = mlp.site_offset
            f4 = run(mlp, True, where + " half-height")
            assert mlp.site_offset == offset8, "the resident site's data lie elsewhere in the half-height program"
            again = run(mlp, False, where + " 8-row again")
            wrong = int((f4[:4] != f8[:4]).sum())
            other = int((f4[4:] != rest).sum())
            back = int((again != f8).sum())
            logger.info(
                f"HY4_ROWS4 {where}: token rows 0..3 of F: {wrong} of {f8[:4].numel()} values differ from the 8-row "
                f"program's (max abs {float(f8[:4].abs().max()):.3f}, non-zero {int((f8[:4] != 0).sum())}); rows 4..7: "
                f"{other} values are not {rest}; the 8-row program behind it: {back} values differ from its first run"
            )
            assert wrong == 0 and other == 0 and back == 0, where
        if mlp.row_mask:
            mlp.set_rows(0xFF)
