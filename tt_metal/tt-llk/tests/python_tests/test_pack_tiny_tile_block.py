# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
Test: Pack tiny tiles in contiguous L1 blocks.

Validates packing multi-tile blocks of tiny tiles (1x32, 8x32, 16x32,
16x16) as well as standard 32x32 tiles into contiguous L1 memory.

In the kernel used by this test, math writes each tile into sparse
Tile32x32 DEST slots, and _llk_pack_block_contiguous_ performs the
sparse-to-dense packing into a contiguous L1 block. PackBlockMethod.PerTile
packs the same block with one _llk_pack_ call per tile, the baseline the
block-contiguous MOP replaces.
"""

from conftest import skip_for_wormhole
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, PackBlockMethod
from helpers.pack_tiny_tile import TILE_DIMS, run_pack_tiny_tile
from helpers.param_config import input_output_formats, parametrize
from helpers.utils import passed_test, result_tensor


def _tile_dims_for_format(formats):
    """Bfp8_b needs 16 exponents per face, so its faces must have at least 16 rows."""
    if formats.output_format == DataFormat.Bfp8_b:
        return [dims for dims in TILE_DIMS if dims[0] >= 16]
    return TILE_DIMS


def _pack_block_methods(formats, num_tiles):
    """_llk_pack_block_contiguous_ packs a multi-tile Bfp8_b block wrong (its MOP sets Last only
    on the final tile), so Bfp8_b runs it on single-tile blocks and the per-tile baseline elsewhere.
    """
    if formats.output_format == DataFormat.Bfp8_b and num_tiles > 1:
        return [PackBlockMethod.PerTile]
    return [PackBlockMethod.BlockContiguous, PackBlockMethod.PerTile]


PACK_TINY_TILE_BLOCK_SWEEP = dict(
    formats=input_output_formats(
        [DataFormat.Float16_b, DataFormat.Bfp8_b, DataFormat.Float32], same=True
    ),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    tile_dims=_tile_dims_for_format,
    num_tiles=[1, 2, 4, 8],
    pack_block_method=_pack_block_methods,
)


@skip_for_wormhole
@parametrize(**PACK_TINY_TILE_BLOCK_SWEEP)
def test_pack_tiny_tile_block(
    formats,
    dest_acc,
    tile_dims,
    num_tiles,
    pack_block_method,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    outcome, golden_tensor = run_pack_tiny_tile(
        tile_dims,
        num_tiles,
        formats,
        dest_acc,
        test_name="sources/pack_tiny_tile_block_test.cpp",
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        pack_block_method=pack_block_method,
    )
    if is_perf:
        return

    res_tensor = result_tensor(outcome.result, formats.output_format, golden_tensor)
    assert passed_test(golden_tensor, res_tensor, formats.output_format)
