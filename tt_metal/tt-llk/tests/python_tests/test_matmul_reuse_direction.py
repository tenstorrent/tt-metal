# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import os
from dataclasses import dataclass

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.device import LLKAssertException
from helpers.format_config import DataFormat
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, MathFidelity
from helpers.param_config import input_output_formats, parametrize_smoke
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    MATH_FIDELITY,
    MATMUL_ROW_MOP,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test

KT_DIM = 2
# Float16_b operands and result: these tests vary the block and the reuse direction, not the format
FORMATS = input_output_formats([DataFormat.Float16_b])[0]

# (init rt x ct, call rt x ct): the call narrows the block and keeps ct >= rt as it was at init
NARROWED_BLOCKS = [
    ((1, 4), (1, 1)),
    ((1, 4), (1, 3)),
    ((2, 4), (2, 2)),
    ((2, 4), (2, 3)),
    ((4, 1), (3, 1)),
    ((4, 2), (3, 2)),
    ((3, 2), (3, 1)),
]
# (init rt x ct, call rt x ct): ct >= rt at init and not in the call, and the reverse
FLIP_BLOCKS = [((2, 2), (2, 1)), ((2, 1), (1, 1))]
# the row MOP's row length and DEST stride follow a narrowed call
NARROWED_ROW_MOP_BLOCKS = [
    ((1, 8), (1, 7)),
    ((1, 8), (1, 5)),
    ((2, 4), (2, 3)),
    ((4, 2), (3, 2)),
    ((8, 1), (5, 1)),
    ((1, 4), (1, 1)),
]


def _alternate(blocks_list, blocks, fidelity):
    """Smoke runs every block at one fidelity, LoFi and HiFi4 in turn; the nightly runs the other."""
    return (blocks_list.index(blocks) % 2 == 0) == (fidelity == MathFidelity.LoFi)


@dataclass
class MATMUL_INIT_BLOCK(TemplateParameter):
    init_rt_dim: int
    init_ct_dim: int
    pack_result: bool = True
    reuse_dir: int = 0

    def convert_to_cpp(self) -> str:
        return "\n".join(
            [
                f"constexpr std::uint32_t INIT_RT_DIM = {self.init_rt_dim};",
                f"constexpr std::uint32_t INIT_CT_DIM = {self.init_ct_dim};",
                f"constexpr bool PACK_RESULT = {str(self.pack_result).lower()};",
                f"constexpr std::uint32_t REUSE_DIR = {self.reuse_dir};",
            ]
        )


def _configuration(
    init_block,
    block,
    pack_result,
    fidelity=MathFidelity.LoFi,
    reuse_dir=0,
    row_mop=False,
):
    formats = FORMATS
    (init_rt, init_ct), (rt, ct) = init_block, block
    a_shape, b_shape = (rt * 32, KT_DIM * 32), (KT_DIM * 32, init_ct * 32)
    # Small binary fractions keep every product and sum exact at LoFi with a 16-bit DEST.
    generator = torch.Generator().manual_seed(7)
    a = torch.randint(-1, 2, a_shape, generator=generator).to(torch.bfloat16) / 8
    b = torch.randint(-1, 2, b_shape, generator=generator).to(torch.bfloat16) / 8

    def tiled(tensor, shape):
        return tilize_block(
            tensor, dimensions=shape, stimuli_format=formats.input_format
        ).flatten()

    configuration = TestConfig(
        "sources/matmul_reuse_direction_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(fidelity),
            THROTTLE_LEVEL(0),
            MATMUL_INIT_BLOCK(init_rt, init_ct, pack_result, reuse_dir),
            *([MATMUL_ROW_MOP()] if row_mop else []),
        ],
        runtimes=[NUM_FACES(), TILE_COUNT(rt * ct), CRK_TILE_DIMM(ct, rt, KT_DIM)],
        variant_stimuli=StimuliConfig(
            tiled(a, a_shape),
            formats.input_format,
            tiled(b, b_shape),
            formats.input_format,
            formats.output_format,
            tile_count_A=rt * KT_DIM,
            tile_count_B=KT_DIM * init_ct,
            tile_count_res=rt * ct,
        ),
        dest_acc=DestAccumulation.No,
    )
    return configuration, a, b[:, : ct * 32]


def _check_block(blocks, fidelity, reuse_dir=0, row_mop=False):
    init_block, block = blocks
    configuration, a, b = _configuration(
        init_block, block, True, fidelity, reuse_dir, row_mop
    )
    rt, ct = block
    result = torch.tensor(configuration.run().result, dtype=torch.bfloat16)
    assert result.numel() == rt * ct * 1024
    expected = get_golden_generator(MatmulGolden)(
        a,
        b,
        FORMATS.output_format,
        fidelity,
        input_A_dimensions=(rt * 32, KT_DIM * 32),
        input_B_dimensions=(KT_DIM * 32, ct * 32),
        tilize=True,
        input_A_format=FORMATS.input_format,
        input_B_format=FORMATS.input_format,
    )
    assert passed_test(expected, result, FORMATS.output_format)


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, fidelity: _alternate(NARROWED_BLOCKS, blocks, fidelity),
    blocks=NARROWED_BLOCKS,
    fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
)
def test_matmul_narrowed_block(blocks, fidelity):
    """Blocks narrower than the init's in the same reuse direction."""
    _check_block(blocks, fidelity)


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, fidelity: _alternate(NARROWED_ROW_MOP_BLOCKS, blocks, fidelity),
    blocks=NARROWED_ROW_MOP_BLOCKS,
    fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
)
def test_matmul_narrowed_block_row_mop(blocks, fidelity):
    _check_block(blocks, fidelity, row_mop=True)


@skip_for_wormhole
@skip_for_quasar
# The trapped TRISC leaves its core wedged for every later test on that worker (the recovery's soft reset does not clear it), so
# only a run that asks for it trips the assert.
@pytest.mark.skipif(
    os.environ.get("TT_LLK_DISABLE_ASSERTS") == "1"
    or os.environ.get("LLK_ASSERT_TRAP_TESTS") != "1",
    reason="trips an LLK assert, which leaves the core wedged; LLK_ASSERT_TRAP_TESTS=1 runs it",
)
@parametrize_smoke(
    lambda blocks: True,
    blocks=FLIP_BLOCKS,
)
def test_matmul_reuse_direction_flip_asserts(blocks):
    """A call whose reuse direction differs from the init's stops at the LLK assert instead of desynchronising the threads."""
    init_block, block = blocks
    configuration, _, _ = _configuration(init_block, block, False)
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        LLKAssertException
    ):
        configuration.run()


# A forced reuse direction (1: in1 streamed through SrcA with in0 held, as ct >= rt does; 2: the other way; 3: the direction the init chose at run time)
# runs the tile MOP and gives the golden result for every block, also for a call narrower than the init's and, for the forced directions, for one
# that crosses ct >= rt. (Direction 3 keeps the init's direction for the narrowed calls; the flip test above covers direction 0.)
FORCED_DIRECTION_BLOCKS = [
    *NARROWED_BLOCKS,
    ((2, 2), (2, 2)),
    ((1, 4), (1, 4)),
    ((4, 1), (4, 1)),
    ((2, 4), (2, 4)),
    *FLIP_BLOCKS,
]


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, fidelity, reuse_dir: (
        (FORCED_DIRECTION_BLOCKS.index(blocks) + reuse_dir) % 2 == 0
    )
    == (fidelity == MathFidelity.LoFi),
    blocks=FORCED_DIRECTION_BLOCKS,
    fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
    reuse_dir=[1, 2, 3],
)
def test_matmul_forced_direction(blocks, fidelity, reuse_dir):
    _check_block(blocks, fidelity, reuse_dir)
