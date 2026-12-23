# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The namespace copies of the matmul LLK against the matmul LLK they copy, on the same cells.

llk_unpack_AB_matmul_main_lib.h (mm_main) and llk_math_matmul_main_rm_lib.h (mm_main_rm, with and without the row MOP) run one block of
a matmul; llk_unpack_AB_matmul.h and llk_math_matmul.h run the same block with their default template arguments. Both results must
equal the golden and each other bit for bit.
"""

from dataclasses import dataclass

import pytest
import torch
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.format_config import DataFormat
from helpers.golden_generators import MatmulGolden, get_golden_generator
from helpers.llk_params import DestAccumulation, MathFidelity, format_dict
from helpers.param_config import input_output_formats
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    MATH_FIDELITY,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test

KT_DIM = 2
FLOAT16_B, FLOAT32 = (
    input_output_formats([DataFormat.Float16_b])[0],
    input_output_formats([DataFormat.Float32])[0],
)

# (rt, ct) of the block, both reuse directions and the one tile block: half sync holds 8 tiles in a 16-bit DEST and 4 in a 32-bit DEST
BLOCKS = {
    "Float16_b": (
        FLOAT16_B,
        [(1, 1), (1, 4), (4, 1), (2, 2), (2, 4), (4, 2), (3, 2), (1, 8), (8, 1)],
    ),
    "Float32": (FLOAT32, [(1, 1), (1, 4), (4, 1), (2, 2)]),
}


@dataclass
class MATMUL_MAIN_COPY(TemplateParameter):
    main_copy: bool
    copy_row_mop: bool = False

    def convert_to_cpp(self) -> str:
        return "\n".join(
            [
                f"#define MAIN_COPY {int(self.main_copy)}",
                f"constexpr bool COPY_ROW_MOP = {str(self.copy_row_mop).lower()};",
            ]
        )


def _configuration(block, formats, fidelity, throttle, main_copy, row_mop):
    rt, ct = block
    a_shape, b_shape = (rt * 32, KT_DIM * 32), (KT_DIM * 32, ct * 32)
    # Small binary fractions keep every product and sum exact at every fidelity with a 16-bit DEST.
    generator = torch.Generator().manual_seed(11)
    a = torch.randint(-1, 2, a_shape, generator=generator).to(torch.bfloat16) / 8
    b = torch.randint(-1, 2, b_shape, generator=generator).to(torch.bfloat16) / 8

    def tiled(tensor, shape):
        dtype = (
            torch.float32
            if formats.input_format == DataFormat.Float32
            else tensor.dtype
        )
        return tilize_block(
            tensor.to(dtype), dimensions=shape, stimuli_format=formats.input_format
        ).flatten()

    configuration = TestConfig(
        "sources/matmul_main_copy_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(fidelity),
            THROTTLE_LEVEL(throttle),
            MATMUL_MAIN_COPY(main_copy, row_mop),
        ],
        runtimes=[NUM_FACES(), TILE_COUNT(rt * ct), CRK_TILE_DIMM(ct, rt, KT_DIM)],
        variant_stimuli=StimuliConfig(
            tiled(a, a_shape),
            formats.input_format,
            tiled(b, b_shape),
            formats.input_format_B,
            formats.output_format,
            tile_count_A=rt * KT_DIM,
            tile_count_B=KT_DIM * ct,
            tile_count_res=rt * ct,
        ),
        dest_acc=(
            DestAccumulation.Yes
            if formats.input_format == DataFormat.Float32
            else DestAccumulation.No
        ),
    )
    return configuration, a, b


def _check(block, formats, fidelity, throttle, row_mop):
    rt, ct = block
    shared, a, b = _configuration(block, formats, fidelity, throttle, False, False)
    copy, _, _ = _configuration(block, formats, fidelity, throttle, True, row_mop)
    # build both first: compile-producer skips at run()
    shared.prepare()
    copy.prepare()
    torch_format = format_dict[formats.output_format]
    from_shared = torch.tensor(shared.run().result, dtype=torch_format)
    from_copy = torch.tensor(copy.run().result, dtype=torch_format)
    assert from_shared.numel() == from_copy.numel() == rt * ct * 1024
    bits = torch.int32 if torch_format == torch.float32 else torch.int16
    n_diff = int((from_shared.view(bits) != from_copy.view(bits)).sum())
    assert n_diff == 0, f"the copy differs from the matmul LLK in {n_diff} elements"
    expected = get_golden_generator(MatmulGolden)(
        a,
        b,
        formats.output_format,
        fidelity,
        input_A_dimensions=(rt * 32, KT_DIM * 32),
        input_B_dimensions=(KT_DIM * 32, ct * 32),
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format_B,
    )
    assert passed_test(expected, from_copy, formats.output_format)


def _cells():
    """(format, block, fidelity, throttle, row_mop): the row MOP is the unthrottled MOP, so it runs at throttle 0 only. The smoke run keeps every other cell."""
    cells = []
    for name, (formats, blocks) in BLOCKS.items():
        for block in blocks:
            for fidelity in (MathFidelity.LoFi, MathFidelity.HiFi4):
                for throttle, row_mop in ((0, False), (0, True), (3, False)):
                    cells.append(
                        pytest.param(
                            formats,
                            block,
                            fidelity,
                            throttle,
                            row_mop,
                            id=f"{name}-rt{block[0]}-ct{block[1]}-{fidelity.name}-throttle{throttle}{'-row_mop' if row_mop else ''}",
                            marks=(() if len(cells) % 2 == 0 else pytest.mark.nightly),
                        )
                    )
    return cells


@skip_for_wormhole
@skip_for_quasar
@pytest.mark.parametrize("formats,block,fidelity,throttle,row_mop", _cells())
def test_matmul_main_copy_equals_matmul_llk(
    formats, block, fidelity, throttle, row_mop
):
    _check(block, formats, fidelity, throttle, row_mop)
