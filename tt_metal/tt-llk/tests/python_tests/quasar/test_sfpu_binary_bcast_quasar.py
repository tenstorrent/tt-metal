# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

# The Quasar SFPU column-broadcast family of ckernel_sfpu_binary_bcast.h: the whole-tile binop
# (the reference path), the two partial-tile forms the Compute API exposes as
# sfpu_*_bcast_col(VectorMode::R) and sfpu_*_bcast_col_band, and the four fused normalisations
# (sfpu_normalize_bcast_col, ..._two_tiles, sfpu_residual_normalize_bcast_col and
# sfpu_normalize_bcast_scalar).
#
# Every variant stages four 32x32 tiles into Dest and packs back the one tile named by
# DST_TILE_IDX. The column-vector tiles carry unrelated values outside the column (or element)
# the kernel reads, so broadcasting the wrong column, row or lane fails instead of passing by
# coincidence; the partial-tile forms are checked over the whole tile, so the rows they must
# leave alone are checked too.
#
# Functional-only: the kernels write their result over an input tile, so a measured loop would
# feed on its own output. A perf peer needs a kernel that restages Dest per iteration.

from dataclasses import dataclass

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    SfpuBinaryBcast,
    SfpuModel,
    SfpuSpec,
    get_golden,
)
from helpers.llk_params import (
    BcastKernel,
    MathOperation,
    PerfRunType,
    UnpackerEngine,
    format_dict,
)
from helpers.param_config import (
    generate_quasar_sfpu_format_variants,
    input_output_formats,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_OP,
    NUM_FACES,
    SFPU_BCAST_KERNEL,
    SFPU_TILE_INDICES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_constants import MAX_NUM_FACES, MAX_TILE_ELEMENTS
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

_CPP_SOURCE = "sources/quasar/sfpu_binary_bcast_quasar_test.cpp"
_TILE_DIMS = [32, 32]
# Dest slots every variant stages; also the 32-bit-Dest SyncHalf maximum.
_TILE_CNT = 4
# The SFPU keeps FP32 intermediates and rounds once on the store, so the reference is exact
# apart from that rounding; one step covers a store that rounds the other way.
_MAX_ULP = 1


@dataclass(frozen=True)
class Kernel:
    """One entry point: its SFPU_BCAST_KERNEL index, the Dest tiles it writes, and the role of
    each staged Dest slot (see the C++ source's banner)."""

    index: BcastKernel
    written: tuple
    roles: tuple


KERNELS = {
    "col_full": Kernel(
        BcastKernel.COL_FULL, (0,), ("data", "column", "spare", "spare")
    ),
    "col_rows_0_15": Kernel(
        BcastKernel.COL_ROWS_0_15, (0,), ("data", "column", "spare", "spare")
    ),
    "col_band": Kernel(
        BcastKernel.COL_BAND, (0,), ("data", "column", "spare", "spare")
    ),
    "normalize_col": Kernel(
        BcastKernel.NORMALIZE_COL, (0,), ("data", "mean", "inv_std", "spare")
    ),
    "normalize_col_two_tiles": Kernel(
        BcastKernel.NORMALIZE_COL_TWO_TILES, (0, 1), ("data", "data", "mean", "inv_std")
    ),
    "residual_normalize_col": Kernel(
        BcastKernel.RESIDUAL_NORMALIZE_COL, (0,), ("data", "data", "mean", "inv_std")
    ),
    "normalize_scalar": Kernel(
        BcastKernel.NORMALIZE_SCALAR, (0,), ("data", "mean", "inv_std", "spare")
    ),
}

_BINOPS = {
    "add": MathOperation.SfpuElwadd,
    "sub": MathOperation.SfpuElwsub,
    "mul": MathOperation.SfpuElwmul,
}


def _format_variants():
    """Float16_b and Float32 over a 16-bit and a 32-bit Dest, through Unpack-to-Dest: the
    kernels are hand-written SFPLOAD / SFPSTORE over Dest, so the Dest format is what they see.
    fp32 unpacked into a 16-bit Dest is left out, as ttsim does not implement it."""
    return [
        variant
        for variant in generate_quasar_sfpu_format_variants(
            None,
            input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
        )
        if variant.unpack_to_dest and not variant.unpacks_fp32_into_16bit_dest
    ]


def _dest_tiles(kernel: str, data_format: DataFormat, seed: int) -> list:
    """The four staged 32x32 tiles, in fp32 but exactly representable in *data_format*.

    A statistics tile carries values the kernel must not read outside column 0 (element [0, 0]
    for the scalar form): a different magnitude per column, so picking the wrong one is visible
    well outside the tolerance.
    """
    torch_format = format_dict[data_format]
    generator = torch.Generator().manual_seed(seed)

    def uniform(low, high):
        values = low + (high - low) * torch.rand(
            (32, 32), generator=generator, dtype=torch.float32
        )
        return values.to(torch_format).to(torch.float32)

    def column_vector(low, high, decoys):
        """Column 0 in [low, high); every other column a decoy an order of magnitude away."""
        tile = uniform(*decoys)
        tile[:, 0] = uniform(low, high)[:, 0]
        return tile

    tiles = []
    for role in KERNELS[kernel].roles:
        if role == "data":
            tiles.append(uniform(-4.0, 4.0))
        elif role == "mean":
            tiles.append(column_vector(-1.0, 1.0, (-64.0, -32.0)))
        elif role == "inv_std":
            tiles.append(column_vector(0.25, 4.0, (32.0, 64.0)))
        elif role == "column":
            tiles.append(column_vector(-2.0, 2.0, (-64.0, -32.0)))
        else:
            tiles.append(uniform(-128.0, 128.0))

    if kernel == "normalize_scalar":
        # Only [0, 0] is read. Rows 1..31 of column 0 are decoys too, so a per-row broadcast
        # (the column form) cannot pass.
        for index in (1, 2):
            tiles[index][1:, 0] = tiles[index][1:, 1]
    return tiles


def _bcast_golden(kernel, format_variant, buffer_A, binop, data_band, bcast_band):
    """The four Dest tiles after the kernel, packed and untilized, as the heavyweight golden
    models them. Dest holds the SFPU source format of the variant. The Simplified model agrees
    with Granular bit for bit and is several times faster."""
    formats = format_variant.formats
    dest_format = format_variant.sfpu_src
    op = SfpuBinaryBcast(
        kernel, binop=_BINOPS[binop], data_band=data_band, bcast_band=bcast_band
    )
    packed = get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR).run(
        buffer_A,
        formats.input_format,
        formats.output_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        sfpu_model=SfpuModel.Simplified,
    )
    return [
        untilize_block(tile, formats.output_format, _TILE_DIMS).flatten()
        for tile in packed.reshape(_TILE_CNT, MAX_TILE_ELEMENTS)
    ]


def _run_sfpu_bcast(
    kernel: str,
    format_variant,
    *,
    binop: str = "mul",
    data_band: int = 0,
    bcast_band: int = 0,
    checked_tile: int = 0,
    poison_stats: bool = False,
    seed: int = 0x5FB0,
):
    formats = format_variant.formats
    spec = KERNELS[kernel]
    assert checked_tile in spec.written

    dest = _dest_tiles(kernel, formats.input_format, seed)
    if poison_stats:
        for index, role in enumerate(spec.roles):
            if role in ("column", "mean", "inv_std"):
                dest[index] = _poison_unread_lanes(dest[index], kernel)

    buffer_A = torch.cat(
        [
            tilize_block(
                tile.flatten().to(format_dict[formats.input_format]),
                _TILE_DIMS,
                formats.input_format,
            ).flatten()
            for tile in dest
        ]
    )

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs={
            "test_name": _CPP_SOURCE,
            "formats": formats,
            "templates": [
                SFPU_BCAST_KERNEL(spec.index, data_band, bcast_band),
                MATH_OP(mathop=_BINOPS[binop]),
                UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
                DEST_SYNC(),
                # In-place over a staged tile: a second pass would read its own output.
                LOOP_FACTOR(1),
            ],
            "runtimes": [
                TILE_COUNT(_TILE_CNT),
                NUM_FACES(MAX_NUM_FACES),
                TEST_FACE_DIMS(),
                SFPU_TILE_INDICES(0, 1, checked_tile),
            ],
            "variant_stimuli": StimuliConfig(
                buffer_A,
                formats.input_format,
                buffer_A[:MAX_TILE_ELEMENTS],  # dummy buffer_B, unread by this kernel
                formats.input_format,
                formats.output_format,
                tile_count_A=_TILE_CNT,
                tile_count_B=1,
                tile_count_res=1,
                num_faces=MAX_NUM_FACES,
                sfpu=True,
            ),
            "unpack_to_dest": True,
            "dest_acc": format_variant.dest_acc,
        },
    )
    format_variant.apply_formats(configuration.formats_config)

    skip_if_direct_golden_unsupported("the heavyweight SFPU golden")
    result = configuration.run().result
    golden = _bcast_golden(
        spec.index, format_variant, buffer_A, binop, data_band, bcast_band
    )[checked_tile]
    res_tensor = untilize_block(
        result_tensor(result, formats.output_format, golden),
        formats.output_format,
        _TILE_DIMS,
    ).flatten()

    assert passed_test(
        golden,
        res_tensor,
        formats.output_format,
        max_ulp=_MAX_ULP,
    ), (
        f"{kernel} (binop={binop}, data_band={data_band}, bcast_band={bcast_band}, "
        f"tile={checked_tile}, {formats.input_format}->{formats.output_format}, "
        f"dest_acc={format_variant.dest_acc}) does not match golden"
    )


@pytest.mark.quasar
@parametrize(
    format_variant=_format_variants(),
    kernel=["col_full", "col_rows_0_15", "col_band"],
    binop=["add", "sub", "mul"],
)
def test_sfpu_binary_bcast_col_quasar(format_variant, kernel, binop):
    """ADD / SUB / MUL against column 0 of a second Dest tile, over the whole tile, over rows
    0..15 only, and over one 4-row band. The two partial forms are checked over all 32 rows,
    so the rows outside their range must come back as staged."""
    _run_sfpu_bcast(kernel, format_variant, binop=binop)


@pytest.mark.quasar
@parametrize(
    format_variant=_format_variants()[:1],
    bands=[(0, 0), (0, 3), (3, 0), (2, 1)],
)
def test_sfpu_binary_bcast_col_band_indices_quasar(format_variant, bands):
    """sfpu_*_bcast_col_band addresses the data band and the column band independently: band b
    of the data tile takes column 0 of the column tile's band b', for every combination the
    Compute API range check allows."""
    data_band, bcast_band = bands
    _run_sfpu_bcast(
        "col_band",
        format_variant,
        binop="sub",
        data_band=data_band,
        bcast_band=bcast_band,
    )


@pytest.mark.quasar
@parametrize(
    format_variant=_format_variants(),
    kernel=[
        "normalize_col",
        "residual_normalize_col",
        "normalize_scalar",
    ],
)
def test_sfpu_normalize_bcast_quasar(format_variant, kernel):
    """(data - mean) * inv_std with column-vector statistics, with a residual folded in, and
    with scalar statistics taken from element [0, 0]."""
    _run_sfpu_bcast(kernel, format_variant)


@pytest.mark.quasar
@parametrize(
    format_variant=_format_variants(),
    checked_tile=[0, 1],
)
def test_sfpu_normalize_bcast_col_two_tiles_quasar(format_variant, checked_tile):
    """Two data tiles normalised in place against one pair of statistics broadcasts; each
    variant packs back one of them."""
    _run_sfpu_bcast(
        "normalize_col_two_tiles", format_variant, checked_tile=checked_tile
    )


def _poison_unread_lanes(tile: torch.Tensor, kernel: str) -> torch.Tensor:
    """+Inf, NaN and -Inf in lanes the broadcast must discard, leaving the lane it reads alone.

    Tile columns 2, 10 and 14 are SFPU lanes 1, 5 and 7 of the even-column load the fold masks
    off. For the scalar form, tile rows 1..3 of column 0 are discarded too: they survive the
    fold as sub-rows 1..3 and only SFPTRANSP drops them, so they catch a vertical broadcast
    that keeps the wrong sub-row.
    """
    poisoned = tile.clone()
    poisoned[0::3, 2] = float("inf")
    poisoned[1::3, 10] = float("nan")
    poisoned[2::3, 14] = -float("inf")
    if kernel == "normalize_scalar":
        poisoned[1, 0] = float("inf")
        poisoned[2, 0] = float("nan")
        poisoned[3, 0] = -float("inf")
    return poisoned


@pytest.mark.quasar
@parametrize(
    format_variant=_format_variants(),
    kernel=["col_full", "normalize_col", "normalize_scalar"],
)
def test_sfpu_bcast_col_nonfinite_ignored_lanes_quasar(format_variant, kernel):
    """A nonfinite value in a lane the broadcast discards must leave the output finite: the
    fold clears those lanes bitwise, where a multiply by a 0/1 mask would make Inf * 0 a NaN
    and the rotate-and-OR would then spread it across the row."""
    _run_sfpu_bcast(kernel, format_variant, poison_stats=True)
