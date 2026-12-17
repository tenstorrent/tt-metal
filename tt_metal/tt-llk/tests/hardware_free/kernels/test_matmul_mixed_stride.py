# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A matmul whose operands are of different formats strides in0 by the tile size of unpacker 1 and in1 by that of unpacker 0 (MATMUL_MIXED_STRIDE of sources/matmul_test.cpp);
without it the kernel strides in1 by the size of in0 and a block of more than one K tile reads its operand tiles from the wrong places (a mixed Float32 and Float16_b block returns
data of the wrong tiles). The bodies of test_matmul_mix and test_matmul_grid2_tiny build the templates of every mixed block; this runs them up to the TestConfig and
checks the templates, so a body that leaves the key out fails here and not on a card."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("CHIP_ARCH", "blackhole")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python_tests"))


class _Captured(Exception):
    def __init__(self, templates):
        self.templates = templates


def _capture(module):
    def config(*args, templates=None, **kwargs):
        raise _Captured(list(templates))

    module.TestConfig = config


def _templates(run):
    try:
        run()
    except _Captured as captured:
        return captured.templates
    raise AssertionError("the body never built a TestConfig")


@pytest.mark.skipif(
    os.environ.get("CHIP_ARCH") not in ("wormhole", "blackhole"),
    reason="Wormhole and Blackhole's matmul_test.cpp",
)
def test_mixed_format_blocks_take_the_mixed_stride():
    import test_matmul_grid2_tiny as grid2
    import test_matmul_mix as mix
    from helpers.llk_params import DestSync, MathFidelity
    from helpers.test_variant_parameters import MATMUL_MIXED_STRIDE

    _capture(mix)
    _capture(grid2)
    formats_a, acc_a, dims_a = mix.MIX_COMBINATIONS[0]
    assert formats_a.input_format != formats_a.input_format_B
    mixed = [
        c for c in mix.MIX_COMBINATIONS if c[0].input_format != c[0].input_format_B
    ]
    seen = 0
    for formats, dest_acc, dims in mixed[:: max(1, len(mixed) // 12)]:
        templates = _templates(
            lambda: (
                mix.test_matmul_mix.__wrapped__(
                    MathFidelity.LoFi, (formats, dest_acc, dims), DestSync.Half
                )
                if hasattr(mix.test_matmul_mix, "__wrapped__")
                else mix.test_matmul_mix(
                    MathFidelity.LoFi, (formats, dest_acc, dims), DestSync.Half
                )
            )
        )
        assert any(isinstance(t, MATMUL_MIXED_STRIDE) for t in templates), formats
        seen += 1
    cells = [
        ("B8", "F16b", "F16b", "N", "H", MathFidelity.LoFi, 32, 32, 2, 2, 2),
        ("F32", "B4", "F32", "Y", "H", MathFidelity.LoFi, 32, 32, 2, 2, 2),
        ("B8", "F32", "B8", "N", "H", MathFidelity.HiFi2, 32, 32, 5, 1, 2),
    ]
    for cell in cells:
        templates = _templates(lambda: grid2.test_matmul_grid2_tiny(cell))
        assert any(isinstance(t, MATMUL_MIXED_STRIDE) for t in templates), cell
        seen += 1
    same = ("B8", "B8", "B8", "N", "H", MathFidelity.LoFi, 32, 32, 2, 2, 2)
    templates = _templates(lambda: grid2.test_matmul_grid2_tiny(same))
    assert not any(isinstance(t, MATMUL_MIXED_STRIDE) for t in templates)
    assert seen >= 12
