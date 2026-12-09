# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 Dest views with a run-time length (llk-regen extension llk2.ext.dest_views_rt,
llk2_dest_views_rt_compute_api_test.cpp): add into n tiles of a Dest ring tensor from tile s (cols_up_to /
rows_up_to of the Dest tensor, s and n run-time parameters of one build), exp on that view, then pack the whole
rejoined tensor, the view (n tiles), and its last tile (a view of a Dest tensor holding a count).

Golden, per round: acc = A with tiles [s, s+n) replaced by exp(A + B); out = acc, acc[s, s+n), acc[s+n-1].
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import input_output_formats, parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    RuntimeParameter,
    TemplateParameter,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test
from llk2_common import DEST_HALF_TILES, TILE_DATUMS, TILE_DIM
from llk2_paths import cpp_source, include_dirs

ROUNDS = 2  # through both ring sections


@dataclass
class LLK2_DEST_VIEWS_RT_PARAMS(TemplateParameter):
    kind: int  # 0: [1 x N] Dest tensor, cols_up_to; 1: [N x 1], rows_up_to
    n_tiles: int  # N: the bound

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t KIND = {self.kind};\n"
            f"constexpr std::uint32_t N_TILES = {self.n_tiles};\n"
            f"constexpr std::uint32_t ROUNDS = {ROUNDS};"
        )


@dataclass
class LLK2_RT_START(RuntimeParameter):
    start: int

    def convert_to_cpp(self) -> str:
        return f"constexpr std::uint32_t START = {self.start};"

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return "std::uint32_t START;", "I"


@dataclass
class LLK2_RT_COUNT(RuntimeParameter):
    count: int

    def convert_to_cpp(self) -> str:
        return f"constexpr std::uint32_t COUNT = {self.count};"

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return "std::uint32_t COUNT;", "I"


def _windows(n_tiles):
    """(start, count) cases for a bound of n_tiles: all, an inner run, the last tile, one past the first."""
    return sorted({(0, n_tiles), (1, n_tiles - 2), (n_tiles - 1, 1), (1, 1)})


# (dest_acc, kind, n_tiles, start, count)
_CASES = [
    (dest_acc, kind, n, s, c)
    for dest_acc in (DestAccumulation.No, DestAccumulation.Yes)
    for kind in (0, 1)
    for n in sorted({4, DEST_HALF_TILES[dest_acc]})
    for s, c in _windows(n)
]


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    case=_CASES,
)
def test_llk2_dest_views_rt(formats, case):
    dest_acc, kind, n_tiles, start, count = case
    torch_format = format_dict[formats.output_format]
    dims = [TILE_DIM, n_tiles * TILE_DIM]
    spec = StimuliSpec.uniform(low=-1.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=dims,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=dims,
        spec_A=spec,
        spec_B=spec,
    )
    # A [1 x N] row and an [N x 1] column of tiles are the same bytes once tilized: N tiles one after the other.
    tiles_A = tilize_block(src_A, dimensions=dims, stimuli_format=formats.input_format).flatten()
    tiles_B = tilize_block(src_B, dimensions=dims, stimuli_format=formats.input_format).flatten()
    a = tiles_A.view(n_tiles, TILE_DATUMS).to(torch.float32)
    b = tiles_B.view(n_tiles, TILE_DATUMS).to(torch.float32)

    acc = [a[k] for k in range(n_tiles)]
    for k in range(start, start + count):
        acc[k] = torch.exp(a[k] + b[k])
    one_round = acc + acc[start : start + count] + [acc[start + count - 1]]
    golden = torch.cat(one_round).to(torch_format).repeat(ROUNDS)
    tiles_res = ROUNDS * (n_tiles + count + 1)

    configuration = TestConfig(
        cpp_source("llk2_dest_views_rt_compute_api_test.cpp"),
        formats,
        templates=[DEST_SYNC(), LLK2_DEST_VIEWS_RT_PARAMS(kind, n_tiles)],
        runtimes=[LLK2_RT_START(start), LLK2_RT_COUNT(count)],
        variant_stimuli=StimuliConfig(
            tiles_A,
            formats.input_format,
            tiles_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tiles_res,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )

    res = torch.tensor(configuration.run().result, dtype=torch_format)
    assert len(res) == len(golden), "Result tensor and golden tensor are not of the same length"
    assert passed_test(golden, res, formats.output_format), "Assert against golden failed"
