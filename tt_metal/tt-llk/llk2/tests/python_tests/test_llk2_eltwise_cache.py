# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 eltwise binary: back-to-back ops that differ in one field of their configuration, in their tile count
only, or in nothing.

llk-lib skips the eltwise math configure when the math thread is still programmed for the same configuration
(llk_lib/eltwise_binary.h, eltwise_binary_configure_once; the tile count is not part of it), the unpack configure when
the unpackers are (llk_lib/unpack.h, unpack_configure_once; the walk's counts are not part of it), and on the pack
thread all but the MOP when only the tile count differs (llk_lib/pack.h, pack_configure_once). The kernel
(llk2_eltwise_cache_compute_api_test.cpp) runs a sequence of ops, each into its own output slot: a 4-tile round and a
1-tile tail alternating (ql2's hub), each broadcast, the Src formats swapped, mul with and without .accumulate.

Oracle: slot i of the sequence must be byte-identical to call i run alone (SOLO = i), the launch's first op, which
always configures. The whole slot is compared, the tiles a call does not write included: a pack that kept a 4-tile
MOP for a 1-tile call writes past its tile. Each sequence also checks that calls it alternates give different
results.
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

TILES = 5  # buffers A and B: one row of 5 tiles
SLOT_TILES = 4  # every output slot: room for 4 tiles
SEQUENCES = {"rounds": 0, "broadcast": 1, "formats": 2, "accumulate": 3, "mul_acc": 4, "copy": 5}
CALL_TILES = {
    "rounds": [1, 4, 1, 4, 1, 1, 4],
    "broadcast": [4, 4, 4, 4, 4, 4],
    "formats": [4, 4, 4, 4, 4],
    "accumulate": [4, 4, 4, 1],
    "mul_acc": [4, 4, 4],
    "copy": [4, 4, 4],
}
# Pairs of calls whose results must differ (the field the sequence changes matters).
MUST_DIFFER = {
    "rounds": [(1, 3), (4, 5)],
    "broadcast": [(0, 1), (0, 2), (0, 3), (0, 5)],
    "formats": [(2, 3)],
    "accumulate": [(0, 1)],
    "mul_acc": [(0, 1)],
    "copy": [(0, 1)],
}


@dataclass
class LLK2_ELTWISE_CACHE(TemplateParameter):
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
    ("rounds", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("rounds", InputOutputFormat(F16B, F16B), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("rounds", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi2),
    ("rounds", InputOutputFormat(BFP8, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("broadcast", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("broadcast", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
    ("formats", InputOutputFormat(F16B, F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    ("formats", InputOutputFormat(BFP8, F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("accumulate", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.HiFi4),
    ("accumulate", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
    # LoFi accumulate: the accumulate key field shows (verifier finding G-1; at HiFi4 a stale walking pass end equals
    # the zeroing clear)
    ("accumulate", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("accumulate", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
    ("mul_acc", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("mul_acc", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.LoFi),
    ("mul_acc", InputOutputFormat(F16B, F16B), DestAccumulation.Yes, MathFidelity.HiFi2),
    ("copy", InputOutputFormat(F16B, F16B), DestAccumulation.No, MathFidelity.LoFi),
    ("copy", InputOutputFormat(F32, F32), DestAccumulation.Yes, MathFidelity.HiFi4),
]


def _stimuli(formats):
    dims = [TILE_DIM, TILES * TILE_DIM]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dims,
        stimuli_format_B=formats.input_B,
        input_dimensions_B=dims,
    )
    tilized_A, tilized_B = tilize_operands(src_A, dims, src_B, dims, formats.input_format)
    if formats.input_B != formats.input_format:
        _, tilized_B = tilize_operands(src_B, dims, src_B, dims, formats.input_B)
    return tilized_A, tile_cnt_A, tilized_B, tile_cnt_B


def _run(seq, solo, formats, dest_acc, fidelity, stimuli):
    tilized_A, tile_cnt_A, tilized_B, tile_cnt_B = stimuli
    calls = len(CALL_TILES[seq])
    configuration = TestConfig(
        cpp_source("llk2_eltwise_cache_compute_api_test.cpp"),
        formats,
        templates=[
            MATH_FIDELITY(fidelity),
            DEST_SYNC(),
            LLK2_ELTWISE_CACHE(SEQUENCES[seq], solo),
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
def test_llk2_eltwise_cache(case):
    seq, formats, dest_acc, fidelity = unwrap_case(case)
    stimuli = _stimuli(formats)
    calls = CALL_TILES[seq]
    together = _run(seq, -1, formats, dest_acc, fidelity, stimuli)
    alone = [_run(seq, i, formats, dest_acc, fidelity, stimuli)[i] for i in range(len(calls))]

    wrong = [i for i in range(len(calls)) if not torch.equal(_bits(together[i]), _bits(alone[i]))]
    assert not wrong, f"{seq}: slots that differ from the same call run alone (as the launch's first op): {wrong}"

    def written(i):
        return _bits(together[i][: calls[i] * TILE_DATUMS])

    same = [(i, j) for i, j in MUST_DIFFER[seq] if torch.equal(written(i)[:TILE_DATUMS], written(j)[:TILE_DATUMS])]
    assert not same, f"{seq}: calls that should differ give the same result: {same}"
