# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks of the matmul blockings the H3 VAE decoder registers for Blackhole's 11x10 grid."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import ttnn
from models.tt_dit.models.vae.minimax_h3 import decoder_minimax_h3  # noqa: F401  registers the blockings
from models.tt_dit.utils import matmul

GRID = ttnn.CoreCoord(11, 10)
FF1, TO_QKV, PROJ_OUT = (1824, 2048, 16384), (1824, 2048, 6144), (1824, 2048, 3072)
FF2, TO_OUT = (1824, 8192, 2048), (1824, 2048, 2048)
DEFAULT = (8, 8, 8, 2, 2)


def _blocking(shape):
    config = matmul.get_matmul_config(*shape, GRID)
    return (config.M_block_size, config.K_block_size, config.N_block_size, config.subblock_h, config.subblock_w)


@pytest.mark.parametrize(
    ("shape", "blocking"),
    [
        (FF1, (6, 8, 16, 2, 2)),
        (TO_QKV, (6, 8, 9, 1, 3)),
        (PROJ_OUT, (6, 8, 9, 1, 3)),
        (FF2, DEFAULT),
        (TO_OUT, DEFAULT),
    ],
    ids=["ff1", "to_qkv", "proj_out", "ff2", "to_out"],
)
def test_decoder_blockings(shape, blocking):
    assert _blocking(shape) == blocking


def test_switch_off_keeps_the_default():
    """The switch is read once, when the decoder module is imported: a fresh interpreter."""
    code = (
        "import ttnn; from models.tt_dit.models.vae.minimax_h3 import decoder_minimax_h3; "
        "from models.tt_dit.utils.matmul import get_matmul_config; "
        "c = get_matmul_config(1824, 2048, 16384, ttnn.CoreCoord(11, 10)); "
        "assert (c.M_block_size, c.K_block_size, c.N_block_size) == (8, 8, 8), c"
    )
    subprocess.run([sys.executable, "-c", code], env={**os.environ, "MINIMAX_H3_VAE_MM_BLOCKING": "0"}, check=True)
