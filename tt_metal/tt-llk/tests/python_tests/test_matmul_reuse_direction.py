# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import os
from dataclasses import dataclass

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.device import LLKAssertException
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, MathFidelity, format_dict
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
    stream_z: int = (
        0  # faces of an in1 tile for a dense in1 stream (0: per row base addresses)
    )
    held_a: int = (
        -1  # the operand a reuse_dir 3 init is given to hold: 1 in0, 0 in1; -1 the one ct_dim >= rt_dim holds
    )

    def convert_to_cpp(self) -> str:
        held = "INIT_CT_DIM >= INIT_RT_DIM" if self.held_a < 0 else self.held_a
        return "\n".join(
            [
                f"constexpr std::uint32_t INIT_RT_DIM = {self.init_rt_dim};",
                f"constexpr std::uint32_t INIT_CT_DIM = {self.init_ct_dim};",
                f"constexpr bool PACK_RESULT = {str(self.pack_result).lower()};",
                f"constexpr std::uint32_t REUSE_DIR = {self.reuse_dir};",
                f"constexpr std::uint32_t STREAM_Z = {self.stream_z};",
                f"constexpr std::uint32_t HELD_A = {held};",
            ]
        )


def _configuration(
    init_block,
    block,
    pack_result,
    fidelity=MathFidelity.LoFi,
    reuse_dir=0,
    formats=FORMATS,
    throttle=0,
    stream_z=0,
    row_mop=False,
    held_a=-1,
    kernel_flags=None,
):
    (init_rt, init_ct), (rt, ct) = init_block, block
    a_shape, b_shape = (rt * 32, KT_DIM * 32), (KT_DIM * 32, init_ct * 32)
    # Small binary fractions keep every product and sum exact at LoFi with a 16-bit DEST.
    generator = torch.Generator().manual_seed(7)
    a = torch.randint(-1, 2, a_shape, generator=generator).to(torch.bfloat16) / 8
    b = torch.randint(-1, 2, b_shape, generator=generator).to(torch.bfloat16) / 8

    def tiled(tensor, shape, stimuli_format):
        dtype = torch.float32 if stimuli_format == DataFormat.Float32 else tensor.dtype
        return tilize_block(
            tensor.to(dtype), dimensions=shape, stimuli_format=stimuli_format
        ).flatten()

    configuration = TestConfig(
        "sources/matmul_reuse_direction_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(fidelity),
            THROTTLE_LEVEL(throttle),
            MATMUL_INIT_BLOCK(
                init_rt, init_ct, pack_result, reuse_dir, stream_z, held_a
            ),
            *([MATMUL_ROW_MOP()] if row_mop else []),
        ],
        runtimes=[NUM_FACES(), TILE_COUNT(rt * ct), CRK_TILE_DIMM(ct, rt, KT_DIM)],
        variant_stimuli=StimuliConfig(
            tiled(a, a_shape, formats.input_format),
            formats.input_format,
            tiled(b, b_shape, formats.input_format_B),
            formats.input_format_B,
            formats.output_format,
            tile_count_A=rt * KT_DIM,
            tile_count_B=KT_DIM * init_ct,
            tile_count_res=rt * ct,
        ),
        dest_acc=(
            DestAccumulation.Yes
            if DataFormat.Float32 in (formats.input_format, formats.input_format_B)
            else DestAccumulation.No
        ),
        kernel_flags=kernel_flags,
    )
    return configuration, a, b[:, : ct * 32]


def _check_block(
    blocks,
    fidelity,
    reuse_dir=0,
    formats=FORMATS,
    throttle=0,
    stream_z=0,
    row_mop=False,
    held_a=-1,
    kernel_flags=None,
):
    init_block, block = blocks
    configuration, a, b = _configuration(
        init_block,
        block,
        True,
        fidelity,
        reuse_dir,
        formats,
        throttle,
        stream_z,
        row_mop,
        held_a,
        kernel_flags,
    )
    rt, ct = block
    result = torch.tensor(
        configuration.run().result, dtype=format_dict[formats.output_format]
    )
    assert result.numel() == rt * ct * 1024
    # The golden quantises a Bfp8_b operand in blocks of 16 datums of the packed face order and untilizes the result itself, so it takes
    # that operand tilized as the stimuli are; a row major one is quantised in blocks across a row and then untilized out of order.
    golden_a, golden_b = (
        (
            tilize_block(
                tensor, dimensions=shape, stimuli_format=operand_format
            ).flatten()
            if operand_format == DataFormat.Bfp8_b
            else tensor
        )
        for tensor, shape, operand_format in (
            (a, (rt * 32, KT_DIM * 32), formats.input_format),
            (b, (KT_DIM * 32, ct * 32), formats.input_format_B),
        )
    )
    expected = get_golden_generator(MatmulGolden)(
        golden_a,
        golden_b,
        formats.output_format,
        fidelity,
        input_A_dimensions=(rt * 32, KT_DIM * 32),
        input_B_dimensions=(KT_DIM * 32, ct * 32),
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format_B,
    )
    assert passed_test(expected, result, formats.output_format)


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


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks: True,
    blocks=FLIP_BLOCKS,
)
def test_matmul_reuse_direction_flip_release(blocks):
    """Without the asserts a call whose ct_dim >= rt_dim differs from the init's runs the direction the init programmed (math and unpack), and gives the golden result."""
    # The harness compiles LLK asserts in by default and the flip stops at one, so this variant compiles them out itself.
    _check_block(blocks, MathFidelity.LoFi, kernel_flags=["-UENABLE_LLK_ASSERT"])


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


# Direction 3 holds the operand its init is given as held_a, not the one ct_dim >= rt_dim names: the unpack and the math init each keep it, and the
# calls hold it whatever the block. Both operands, for init blocks of either shape, give the golden result.
HELD_OPERAND_BLOCKS = [
    ((1, 4), (1, 3)),
    ((2, 4), (2, 2)),
    ((4, 1), (3, 1)),
    ((4, 2), (3, 2)),
    ((2, 2), (2, 2)),
]


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, fidelity, held_a: (HELD_OPERAND_BLOCKS.index(blocks) + held_a) % 2
    == 0,
    blocks=HELD_OPERAND_BLOCKS,
    fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
    held_a=[0, 1],
)
def test_matmul_direction3_held_operand(blocks, fidelity, held_a):
    _check_block(blocks, fidelity, 3, held_a=held_a)


# Production picks directions 1, 2 and 3 for a 32-bit operand against a fast one at LoFi: Float32 with Bfp8_b in either operand, a 32-bit DEST
# (half sync holds 4 tiles), the forced directions of the blocks that fit.
MIXED_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32, DataFormat.Bfp8_b),
    InputOutputFormat(DataFormat.Bfp8_b, DataFormat.Float32, DataFormat.Float32),
]
MIXED_BLOCKS = [
    ((1, 4), (1, 3)),
    ((2, 2), (2, 2)),
    ((4, 1), (3, 1)),
    ((2, 2), (2, 1)),
    ((2, 1), (1, 1)),
]


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda formats, blocks, reuse_dir: (
        MIXED_FORMATS.index(formats) + MIXED_BLOCKS.index(blocks) + reuse_dir
    )
    % 2
    == 0,
    formats=MIXED_FORMATS,
    blocks=MIXED_BLOCKS,
    reuse_dir=[1, 2, 3],
)
def test_matmul_forced_direction_float32_bfp8(formats, blocks, reuse_dir):
    _check_block(blocks, MathFidelity.LoFi, reuse_dir, formats)


# The throttled MOP takes the reuse direction as the unthrottled ones do (direction 0 for the blocks that keep ct >= rt or ct < rt from the init).
THROTTLED_BLOCKS = [
    ((1, 4), (1, 3)),
    ((2, 4), (2, 2)),
    ((4, 1), (3, 1)),
    ((2, 2), (2, 2)),
]


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, reuse_dir, throttle: (
        THROTTLED_BLOCKS.index(blocks) + reuse_dir + throttle
    )
    % 2
    == 0,
    blocks=THROTTLED_BLOCKS,
    reuse_dir=[0, 1, 2, 3],
    throttle=[1, 5],
)
def test_matmul_throttled_direction(blocks, reuse_dir, throttle):
    _check_block(blocks, MathFidelity.LoFi, reuse_dir, throttle=throttle)


# The dense in1 stream (the unpack's Z counter steps one in1 tile of four faces per UNPACR instead of a base address per tile) runs in direction 0
# only: the narrowed blocks, whose in1 tiles are dense in L1.
@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, fidelity: _alternate(NARROWED_BLOCKS, blocks, fidelity),
    blocks=NARROWED_BLOCKS,
    fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
)
def test_matmul_dense_in1_stream(blocks, fidelity):
    _check_block(blocks, fidelity, stream_z=4)


# The two-row scheme (LoFi only): 4 holds two rows of in0 in the two banks of SrcB and streams in1 once for both, 6 holds two columns of in1 in
# SrcA. An odd held dimension ends on one held tile.
TWO_ROW_BLOCKS = [
    ((2, 2), (2, 2)),
    ((3, 2), (3, 2)),
    ((2, 3), (2, 3)),
    ((1, 4), (1, 4)),
    ((4, 1), (4, 1)),
    ((4, 2), (4, 2)),
    ((3, 3), (3, 3)),
]


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, reuse_dir: (TWO_ROW_BLOCKS.index(blocks) + reuse_dir // 2) % 2 == 0,
    blocks=TWO_ROW_BLOCKS,
    reuse_dir=[4, 6],
)
def test_matmul_two_row_direction(blocks, reuse_dir):
    _check_block(blocks, MathFidelity.LoFi, reuse_dir)


# Float32 x Float32 at LoFi with a 32-bit DEST, the production cell of the two-row scheme: half sync holds four tiles, so the blocks are of up to
# four tiles (an odd held dimension of 3 and a call narrower than the init's included).
FLOAT32_FORMATS = InputOutputFormat(
    DataFormat.Float32, DataFormat.Float32, DataFormat.Float32
)
TWO_ROW_FLOAT32_BLOCKS = [
    ((2, 2), (2, 2)),
    ((1, 4), (1, 4)),
    ((4, 1), (4, 1)),
    ((3, 1), (3, 1)),
    ((1, 3), (1, 3)),
    ((1, 4), (1, 3)),
    ((4, 1), (3, 1)),
]


@skip_for_wormhole
@skip_for_quasar
@parametrize_smoke(
    lambda blocks, reuse_dir: (TWO_ROW_FLOAT32_BLOCKS.index(blocks) + reuse_dir // 2)
    % 2
    == 0,
    blocks=TWO_ROW_FLOAT32_BLOCKS,
    reuse_dir=[4, 6],
)
def test_matmul_two_row_direction_float32(blocks, reuse_dir):
    _check_block(blocks, MathFidelity.LoFi, reuse_dir, FLOAT32_FORMATS)
