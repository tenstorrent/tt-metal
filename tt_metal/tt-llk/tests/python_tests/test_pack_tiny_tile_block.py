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

Float32 unpacks straight to DEST, so the block reaches the packer at full
32-bit precision and the result must match the golden bit for bit.
"""

import pytest
from conftest import skip_for_wormhole
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat
from helpers.llk_params import PackBlockMethod
from helpers.pack_tiny_tile import TILE_DIMS, run_pack_tiny_tile
from helpers.param_config import input_output_formats, parametrize
from helpers.utils import fp32_bits_as_int32, passed_test, result_tensor


def _tile_dims_for_format(formats):
    """Bfp8_b needs 16 exponents per face, so its faces must have at least 16 rows."""
    if formats.output_format == DataFormat.Bfp8_b:
        return [dims for dims in TILE_DIMS if dims[0] >= 16]
    return TILE_DIMS


# TODO: drop the xfail and the perf narrowing once tt-metal #69565 is fixed.
BFP8_BLOCK_MOP_REASON = (
    "_llk_pack_block_contiguous_ packs a multi-tile Bfp8_b block wrong on Blackhole "
    "(its MOP sets Last only on the final tile); tracked in tt-metal #69565"
)


def block_mop_packs_wrong(formats, num_tiles, pack_block_method):
    """True for the variants that hit the Bfp8_b block-MOP bug (BFP8_BLOCK_MOP_REASON)."""
    return (
        pack_block_method == PackBlockMethod.BlockContiguous
        and formats.output_format == DataFormat.Bfp8_b
        and num_tiles > 1
    )


PACK_TINY_TILE_BLOCK_SWEEP = dict(
    formats=input_output_formats(
        [DataFormat.Float16_b, DataFormat.Bfp8_b, DataFormat.Float32], same=True
    ),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dims=_tile_dims_for_format,
    num_tiles=[1, 2, 4, 8],
    pack_block_method=[PackBlockMethod.BlockContiguous, PackBlockMethod.PerTile],
)


@skip_for_wormhole
@parametrize(**PACK_TINY_TILE_BLOCK_SWEEP)
def test_pack_tiny_tile_block(
    formats,
    dest_acc,
    tile_dims,
    num_tiles,
    pack_block_method,
    request,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    if not is_perf and block_mop_packs_wrong(formats, num_tiles, pack_block_method):
        request.node.add_marker(
            pytest.mark.xfail(reason=BFP8_BLOCK_MOP_REASON, strict=True)
        )

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)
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
        unpack_to_dest=unpack_to_dest,
    )
    if is_perf:
        return

    res_tensor = result_tensor(outcome.result, formats.output_format, golden_tensor)
    if unpack_to_dest and formats.output_format == DataFormat.Float32:
        # No SrcA (Tf32) on the way: a 32-bit copy must keep every bit.
        differ = int(
            (fp32_bits_as_int32(res_tensor) != fp32_bits_as_int32(golden_tensor)).sum()
        )
        assert differ == 0, f"{differ} of {res_tensor.numel()} Float32 datums differ"
    assert passed_test(golden_tensor, res_tensor, formats.output_format)
