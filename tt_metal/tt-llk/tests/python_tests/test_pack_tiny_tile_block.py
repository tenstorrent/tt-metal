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

Float32 at dest_acc=Yes unpacks straight to DEST, so the block reaches the
packer at full 32-bit precision and the result must match the golden bit for
bit. At dest_acc=No Float32 goes through SrcA (Tf32), so it is not bit-exact.

Beyond the shared sweep (which the perf test reuses): the block can start at a
non-zero DEST tile, be packed as two calls of different tile counts without
re-init (BlockContiguousSplit), and convert between input and output formats.
"""

from conftest import skip_for_wormhole
from helpers.constraints import get_valid_dest_accumulation_modes
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat
from helpers.llk_params import PackBlockMethod
from helpers.pack_tiny_tile import BFP_FORMATS, TILE_DIMS, run_pack_tiny_tile
from helpers.param_config import input_output_formats, parametrize
from helpers.utils import fp32_bits_as_int32, passed_test, result_tensor


def _tile_dims_for_format(formats):
    """A BFP face needs 16 exponents, so its faces must have at least 16 rows."""
    if formats.output_format in BFP_FORMATS:
        return [dims for dims in TILE_DIMS if dims[0] >= 16]
    return TILE_DIMS


PACK_TINY_TILE_BLOCK_SWEEP = dict(
    formats=input_output_formats(
        [DataFormat.Float16_b, *BFP_FORMATS, DataFormat.Float32], same=True
    ),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dims=_tile_dims_for_format,
    num_tiles=[1, 2, 4, 8],
    pack_block_method=[PackBlockMethod.BlockContiguous, PackBlockMethod.PerTile],
)


# Functional-only axes: the DEST tile the block starts at, two calls per block with different tile
# counts (1 and n - 1: odd counts, no re-init), and input != output formats.
PACK_TINY_TILE_BLOCK_DEST_INDEX_SWEEP = dict(
    formats=input_output_formats(
        [DataFormat.Float16_b, DataFormat.Bfp8_b, DataFormat.Float32], same=True
    ),
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dims=_tile_dims_for_format,
    # 6 tiles at dest_index 1 keep a 3-tile block inside a 32-bit DEST half, so the split runs there too.
    num_tiles=[2, 4, 6, 8],
    dest_index=[1, 3],
    pack_block_method=[
        PackBlockMethod.BlockContiguous,
        PackBlockMethod.BlockContiguousSplit,
    ],
)

PACK_TINY_TILE_BLOCK_CONVERT_SWEEP = dict(
    formats=[
        f
        for f in input_output_formats(
            [DataFormat.Float16_b, DataFormat.Bfp8_b, DataFormat.Float32]
        )
        if f.input_format != f.output_format
    ],
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dims=lambda formats: [
        dims for dims in _tile_dims_for_format(formats) if dims[0] in (8, 16, 32)
    ],
    num_tiles=[1, 4],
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
    dest_index=0,
):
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
        dest_index=dest_index,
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


@skip_for_wormhole
@parametrize(**PACK_TINY_TILE_BLOCK_DEST_INDEX_SWEEP)
def test_pack_tiny_tile_block_dest_index(
    formats, dest_acc, tile_dims, num_tiles, dest_index, pack_block_method
):
    test_pack_tiny_tile_block(
        formats,
        dest_acc,
        tile_dims,
        num_tiles,
        pack_block_method,
        dest_index=dest_index,
    )


@skip_for_wormhole
@parametrize(**PACK_TINY_TILE_BLOCK_CONVERT_SWEEP)
def test_pack_tiny_tile_block_convert(formats, dest_acc, tile_dims, num_tiles):
    test_pack_tiny_tile_block(
        formats,
        dest_acc,
        tile_dims,
        num_tiles,
        PackBlockMethod.BlockContiguous,
    )
