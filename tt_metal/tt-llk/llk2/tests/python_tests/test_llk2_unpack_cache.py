# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 unpack: back-to-back ops whose unpack parameters differ only in one key field (verifier finding G-4).

llk-lib skips the unpack configure when the unpackers are still programmed for the same unpack configuration
(llk_lib/unpack.h, unpack_configure_once). test_llk2_matmul_cache and test_llk2_eltwise_cache change the key's stream
fields; this test changes, alone, the two fields they never change alone:
  counter_step   the walk's tiles per run across unpack_counter_step_max_tiles (85): a row sum of 4 tiles, of 86, of 4.
                 Only whether the walk steps by address counter differs (the key's counter_step_walk bit; the count
                 itself is execute's).
  per_tile       a matmul whose streamed in0 is a 2x2 grid (tile rows 2 apart), then a 2x2 window of a 2x3 grid (3
                 apart), then the grid again: only in0's per-tile step differs (set in a GPR by configure only).
The third field, the walk's held operand, never changes alone in a Plan the Resolvers make, so no sequence can change
only it: matmul's held operand comes with the per-tile steps (resolver/matmul.h: the held stream's per_tile is 0, the
streamed one's is not), reduce always holds SrcB (resolver/reduce.h), eltwise and copy never hold (resolver/
eltwise_binary.h, copy.h), and an eltwise and a reduce differ in other stream fields. The key keeps it (and pins it
with a static_assert in llk_lib/unpack.h) for Plans that might.

Oracle: slot i byte-identical to call i run alone (SOLO = i, which configures); each sequence's first two calls must
give different results.
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, MathFidelity, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    MATH_FIDELITY,
    TemplateParameter,
)
from llk2_common import TILE_DATUMS, TILE_DIM, tilize_operands, unwrap_case
from llk2_paths import cpp_source, include_dirs

TILES_A = 90  # buffer A: one row of 90 tiles
TILES_B = 2  # buffer B: two tiles
SLOT_TILES = 2  # every output slot: room for 2 tiles
SEQUENCES = {"counter_step": 0, "per_tile": 1}
CALL_TILES = {"counter_step": [1, 1, 1], "per_tile": [2, 2, 2]}
MUST_DIFFER = {"counter_step": [(0, 1)], "per_tile": [(0, 1)]}


@dataclass
class LLK2_UNPACK_CACHE(TemplateParameter):
    seq: int
    solo: int

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t SEQ = {self.seq};\n"
            f"constexpr int SOLO = {self.solo};\n"
            f"constexpr std::uint32_t SLOT_TILES = {SLOT_TILES};"
        )


F16B, F32, BFP8 = DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b
CASES = [
    # (sequence, formats, Dest accumulation, fidelity)
    ("counter_step", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("counter_step", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("per_tile", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("per_tile", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
    ("per_tile", InputOutputFormat(BFP8, F16B), DestAccumulation.No, MathFidelity.HiFi2),
]


def _stimuli(formats):
    dims_A = [TILE_DIM, TILES_A * TILE_DIM]
    dims_B = [TILE_DIM, TILES_B * TILE_DIM]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dims_A,
        stimuli_format_B=formats.input_B,
        input_dimensions_B=dims_B,
    )
    tilized_A, tilized_B = tilize_operands(src_A, dims_A, src_B, dims_B, formats.input_format)
    if formats.input_B != formats.input_format:
        _, tilized_B = tilize_operands(src_B, dims_B, src_B, dims_B, formats.input_B)
    return tilized_A, tile_cnt_A, tilized_B, tile_cnt_B


def _run(seq, solo, formats, dest_acc, fidelity, stimuli):
    tilized_A, tile_cnt_A, tilized_B, tile_cnt_B = stimuli
    calls = len(CALL_TILES[seq])
    configuration = TestConfig(
        cpp_source("llk2_unpack_cache_compute_api_test.cpp"),
        formats,
        templates=[
            MATH_FIDELITY(fidelity),
            DEST_SYNC(),
            LLK2_UNPACK_CACHE(SEQUENCES[seq], solo),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            tilized_A,
            formats.input_format,
            tilized_B,
            formats.input_B,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=calls * SLOT_TILES,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = torch.tensor(configuration.run().result, dtype=format_dict[formats.output_format])
    assert len(res) == calls * SLOT_TILES * TILE_DATUMS, "Result tensor does not hold every slot"
    return res.view(calls, SLOT_TILES * TILE_DATUMS)


def _bits(t):
    """A result as integers of the same width, so that the comparison is of bytes (NaN included)."""
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


@parametrize(case=CASES)
def test_llk2_unpack_cache(case):
    seq, formats, dest_acc, fidelity = unwrap_case(case)
    stimuli = _stimuli(formats)
    calls = CALL_TILES[seq]
    together = _run(seq, -1, formats, dest_acc, fidelity, stimuli)
    alone = [_run(seq, i, formats, dest_acc, fidelity, stimuli)[i] for i in range(len(calls))]

    def written(i, t):
        return _bits(t[: calls[i] * TILE_DATUMS])

    wrong = [i for i in range(len(calls)) if not torch.equal(written(i, together[i]), written(i, alone[i]))]
    assert not wrong, f"{seq}: slots that differ from the same call run alone (as the launch's first op): {wrong}"
    same = [(i, j) for i, j in MUST_DIFFER[seq] if torch.equal(written(i, together[i]), written(j, together[j]))]
    assert not same, f"{seq}: calls that should differ give the same result: {same}"
