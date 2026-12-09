# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 Dest views (llk-regen extension llk2.ext.dest_views): ops on single tiles of one Dest ring tensor, named
by tile index as LLK 1.0 kernels name Dest tiles (llk2_dest_views_compute_api_test.cpp).

Per round, with acc a [1 x N] Dest tensor and A, B one tile row of N tiles:
  acc[N-1-i] = A_i, acc[0] = A_0 + B_0, acc[1] = exp(A_{N-2}); out = acc
packed as one rejoined tensor (pack_mode 0), as a tiles<N> view of it (1), or tile by tile in reverse order (2).
The exp runs on the math thread's SFPU, or on the pack thread's (per-tile packs only: a rejoin joins one thread).
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import input_output_formats, parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import DEST_SYNC, TemplateParameter
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test
from llk2_common import DEST_HALF_TILES, TILE_DATUMS, TILE_DIM
from llk2_paths import cpp_source, include_dirs

ROUNDS = 3  # through both ring sections, and back to the first


@dataclass
class LLK2_DEST_VIEWS_PARAMS(TemplateParameter):
    n_tiles: int
    pack_mode: int
    vec_on_pack: bool

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t N_TILES = {self.n_tiles};\n"
            f"constexpr std::uint32_t ROUNDS = {ROUNDS};\n"
            f"constexpr std::uint32_t PACK_MODE = {self.pack_mode};\n"
            f"constexpr bool VEC_ON_PACK = {str(self.vec_on_pack).lower()};"
        )


# (dest_acc, n_tiles, pack_mode, vec_on_pack)
_CASES = [
    (dest_acc, n, mode, on_pack)
    for dest_acc in (DestAccumulation.No, DestAccumulation.Yes)
    for n in (2, DEST_HALF_TILES[dest_acc])
    for mode, on_pack in ((0, False), (1, False), (2, False), (2, True))
]


@parametrize(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    case=_CASES,
)
def test_llk2_dest_views(formats, case):
    dest_acc, n_tiles, pack_mode, vec_on_pack = case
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
    tiles_A = tilize_block(src_A, dimensions=dims, stimuli_format=formats.input_format).flatten()
    tiles_B = tilize_block(src_B, dimensions=dims, stimuli_format=formats.input_format).flatten()
    a = tiles_A.view(n_tiles, TILE_DATUMS).to(torch.float32)
    b = tiles_B.view(n_tiles, TILE_DATUMS).to(torch.float32)

    acc = [a[n_tiles - 1 - k] for k in range(n_tiles)]
    acc[0] = a[0] + b[0]
    acc[1] = torch.exp(acc[1])
    golden = torch.cat(acc).to(torch_format).repeat(ROUNDS)

    configuration = TestConfig(
        cpp_source("llk2_dest_views_compute_api_test.cpp"),
        formats,
        templates=[
            DEST_SYNC(),
            LLK2_DEST_VIEWS_PARAMS(n_tiles, pack_mode, vec_on_pack),
        ],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            tiles_A,
            formats.input_format,
            tiles_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=ROUNDS * n_tiles,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )

    res = torch.tensor(configuration.run().result, dtype=torch_format)
    assert len(res) == len(golden), "Result tensor and golden tensor are not of the same length"
    assert passed_test(golden, res, formats.output_format), "Assert against golden failed"
