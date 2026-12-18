# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
)
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    TILE_DIMENSIONS,
    DataCopyGolden,
    TilizeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    PerfRunType,
    Tilize,
)
from helpers.param_config import (
    DATACOPY_SHARED_INPUT_DIMENSIONS,
    generate_perf_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PRESERVE_ZERO_FLAG_FIRST,
    REINIT_PER_TILE,
    TILE_COUNT,
    TILIZE,
    generate_input_dim,
)
from helpers.tile_constants import get_tile_params
from helpers.utils import passed_test, result_tensor

# Sub-byte block-float formats need extra handling: tilize is unsupported and
# the golden must round-trip the input through the format's quantization to
# match what the hardware actually sees after unpack from L1.
SUB_BYTE_BFP_FORMATS = (DataFormat.Bfp4_b, DataFormat.Bfp2_b)


def get_valid_tilize_datacopy(formats):
    """
    Get valid tilize options for _llk_math_eltwise_unary_datacopy_

    - Blackhole and Wormhole have differing APIs:
        - Blackhole: Has tilize argument (SW workaround for HW bug)
        - Wormhole: No tilize argument (No SW workaround needed)
    - Tilize cannot be enabled if input format is Bfp8_b (HW limitation)

    Therefore we only test tilization on Blackhole
    """

    chip_arch = get_chip_architecture()

    if chip_arch == ChipArchitecture.WORMHOLE:
        return [Tilize.No]

    if formats.input_format == DataFormat.Bfp8_b:
        return [Tilize.No]

    if formats.input_format == DataFormat.Fp8_e4m3:
        return [Tilize.No]

    return [Tilize.No, Tilize.Yes]


def get_valid_tile_dimensions_datacopy(tilize):
    """
    Get valid tile shapes for _llk_math_eltwise_unary_datacopy_

    - The tile must be a full 32x32 (four faces) when tilization is enabled (SW limitation)
    - Otherwise it can be 16x16 (one face), 16x32 (two faces) or 32x32 (four faces)
    """

    if tilize == Tilize.Yes:
        return [[32, 32]]

    return [[16, 16], [16, 32], [32, 32]]


DATACOPY_FORMATS = input_output_formats(
    [
        DataFormat.Float32,
        DataFormat.Float16_b,
        DataFormat.Bfp8_b,
        DataFormat.Fp8_e4m3,
    ]
)

SUB_BYTE_DATACOPY_FORMATS = [
    fmt
    for fmt in input_output_formats(
        [
            *SUB_BYTE_BFP_FORMATS,
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
            DataFormat.Float32,
        ]
    )
    if fmt.input_format in SUB_BYTE_BFP_FORMATS
    or fmt.output_format in SUB_BYTE_BFP_FORMATS
]


def get_datacopy_input_dimensions(dest_acc, dest_sync, tile_dimensions):
    """The sizes shared with Quasar, plus the dest-full blocks for 32x32 tiles.

    The dest-full blocks follow ``dest_sync``: a Full-sync block fills the whole
    dest, twice the tiles of a Half-sync bank.

    16x16 and 16x32 tiles skip them: the block count is in 32x32 tile slots and
    the non-tilize kernel reads only the block counts, so their dest-full blocks
    repeat the [32, 256] and [64, 64] blocks.
    """
    if list(tile_dimensions) != [32, 32]:
        return DATACOPY_SHARED_INPUT_DIMENSIONS
    return DATACOPY_SHARED_INPUT_DIMENSIONS + [
        dims
        for dims in generate_perf_input_dimensions(dest_acc, dest_sync)
        if dims not in DATACOPY_SHARED_INPUT_DIMENSIONS
    ]


# Production reissues copy_tile_init before every tile when one loop alternates
# copies with other ops (layernorm welford's per-tile copy_init). Same-format
# Float16_b and Float32 copies over a multi-block input carry the per-tile
# reissue: three variants, Float16_b at both dest_acc modes (separate datacopy
# paths) and Float32 (unpack-to-dest with 32-bit dest). Everything else inits once.
REINIT_PER_TILE_FORMATS = (DataFormat.Float16_b, DataFormat.Float32)


def get_valid_reinit_per_tile_datacopy(
    formats, dest_sync, tile_dimensions, tilize, input_dimensions
):
    if (
        formats.input_format == formats.output_format
        and formats.input_format in REINIT_PER_TILE_FORMATS
        and dest_sync == DestSync.Half
        and list(tile_dimensions) == [32, 32]
        and tilize == Tilize.No
        and list(input_dimensions) == [128, 256]
    ):
        return [False, True]
    return [False]


# Shared with perf_eltwise_unary_datacopy.py so the two sweeps stay aligned.
DATACOPY_SWEEP = dict(
    formats=DATACOPY_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    dest_sync=[DestSync.Half, DestSync.Full],
    tile_dimensions=get_valid_tile_dimensions_datacopy,
    tilize=get_valid_tilize_datacopy,
    input_dimensions=get_datacopy_input_dimensions,
    reinit_per_tile=get_valid_reinit_per_tile_datacopy,
)
DATACOPY_SUB_BYTE_SWEEP = dict(
    formats=SUB_BYTE_DATACOPY_FORMATS,
    dest_acc=get_valid_dest_accumulation_modes,
    tile_dimensions=get_valid_tile_dimensions_datacopy,
    tilize=Tilize.No,
    input_dimensions=[[32, 32], [64, 64], [32, 256], [128, 256]],
)


# These copies start with the Src zero flag at preserve (PRESERVE_ZERO_FLAG_FIRST),
# so only the copy init's flush turns an fp8 zero into +0.0 rather than 2^-15 in
# fp32 Dest. Their stimuli carry exact +-0.0, and every golden zero must read back
# as +0.0 bit-exactly; 2^-15 would pass the tolerance check. Other copies leave
# the flag where hw_configure puts it, so their ELFs are unchanged.
FP8_ZERO_FLUSH_SOURCES = (DataFormat.Fp8_e4m3,)
FP8_ZERO_STRIDE = 37  # prime, so the zeros land in every face and column


def _checks_fp8_zero_flush(formats, dest_acc, tilize) -> bool:
    return (
        formats.input_format in FP8_ZERO_FLUSH_SOURCES
        and formats.output_format == DataFormat.Float32
        and dest_acc == DestAccumulation.Yes
        and tilize == Tilize.No
    )


def _with_signed_zeros(src: torch.Tensor) -> torch.Tensor:
    """Every FP8_ZERO_STRIDE-th element of *src*, alternating +0.0 and -0.0."""
    src = src.clone()
    flat = src.view(-1)
    idx = torch.arange(0, flat.numel(), FP8_ZERO_STRIDE)
    flat[idx] = torch.tensor([0.0, -0.0], dtype=flat.dtype)[
        torch.arange(idx.numel()) % 2
    ]
    return src


def _assert_zeros_flushed(golden_tensor, res_tensor):
    zeros = golden_tensor.flatten() == 0
    assert zeros.any(), "no zero reached the golden; the flush check is vacuous"
    bits = res_tensor.flatten()[zeros].to(torch.float32).contiguous().view(torch.int32)
    bad = torch.nonzero(bits != 0).flatten()
    assert bad.numel() == 0, (
        f"{bad.numel()} of {bits.numel()} zeros did not read back as +0.0, "
        f"first bits {[hex(b & 0xFFFFFFFF) for b in bits[bad[:4]].tolist()]}"
    )


def _run_unary_datacopy_test(
    formats,
    dest_acc,
    dest_sync,
    tile_dimensions,
    tilize,
    input_dimensions,
    *,
    reinit_per_tile: bool = False,
    quantize_golden_input: bool = False,
    is_perf: bool = False,
    perf_report=None,
    run_types=None,
    loop_factor: int = 1,
):
    """Shared body for the unary datacopy tests.

    When ``quantize_golden_input`` is True, the input is passed to
    :class:`DataCopyGolden` so it can apply the format-specific round-trip
    quantization (needed for sub-byte block-float inputs whose unpacked
    values differ from the raw stimuli).
    """

    if get_chip_architecture() == ChipArchitecture.WORMHOLE and (
        formats.input_format == DataFormat.Fp8_e4m3
        or formats.output_format == DataFormat.Fp8_e4m3
    ):
        pytest.skip("Fp8_e4m3 not supported on wormhole")

    # num_faces follows the tile shape: 16x16 is one face, 16x32 two, 32x32 four (face_r_dim 16).
    _, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    num_faces = num_faces_r_dim * num_faces_c_dim

    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )
    check_zero_flush = _checks_fp8_zero_flush(formats, dest_acc, tilize)
    if check_zero_flush:
        src_A = _with_signed_zeros(src_A)

    if tilize == Tilize.No:
        generate_golden = get_golden_generator(DataCopyGolden)
        golden_kwargs = (
            {"input_format": formats.input_format} if quantize_golden_input else {}
        )
        golden_tensor = generate_golden(
            src_A,
            formats.output_format,
            num_faces,
            input_dimensions,
            **golden_kwargs,
        )
    else:
        generate_golden = get_golden_generator(TilizeGolden)
        golden_tensor = generate_golden(src_A, input_dimensions, formats.output_format)

    unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc, tilize)

    blocks_calculation_algorithm = (
        BlocksCalculationAlgorithm.Standard
        if tilize == Tilize.No
        else BlocksCalculationAlgorithm.Tilize
    )
    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        blocks_calculation_algorithm,
    )

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    test_config_kwargs = {
        "test_name": "sources/eltwise_unary_datacopy_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(input_dimensions, input_dimensions),
            TILIZE(tilize),
            DEST_SYNC(dest_sync),
            REINIT_PER_TILE(reinit_per_tile),
            # Follows formats and dest_acc, so it needs no perf column of its own.
            compile_only(PRESERVE_ZERO_FLAG_FIRST(check_zero_flush)),
        ],
        "runtimes": [
            DEST_INDEX(0),
            TILE_COUNT(tile_cnt_A),
            NUM_FACES(num_faces),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    if check_zero_flush:
        _assert_zeros_flushed(golden_tensor, res_tensor)
    assert passed_test(golden_tensor, res_tensor, formats.output_format)


# Expected A2D end ops, written out from the ISA field layout rather than taken from the LLK macros and
# p_stall/p_setrwc constants, so a wrong stall or wait bit in the production code cannot also hide here.
# STALLWAIT: opcode 0xa2 in [31:24], stall_res in [23:15], wait_res in [14:0].
# SETRWC: opcode 0x37 in [31:24], clear_ab_vld in [23:22], rwc_cr/d/b/a in [21:6], BitMask in [5:0].
_STALLWAIT_OPCODE = 0xA2
_SETRWC_OPCODE = 0x37
_STALL_RES_MATH = 1 << 6  # stall the math (FPU) instruction stream
# wait_res bits for "math pipe idle" and "SrcB valid"; the condition bit order differs between the chips.
_WAIT_RES_MATH_SRCB_VLD = {
    ChipArchitecture.WORMHOLE: (1 << 7) | (1 << 11),
    ChipArchitecture.BLACKHOLE: (1 << 4) | (1 << 8),
}
# wait_res bits for "math pipe idle" and "SrcA valid".
_WAIT_RES_MATH_SRCA_VLD = {
    ChipArchitecture.WORMHOLE: (1 << 7) | (1 << 10),
    ChipArchitecture.BLACKHOLE: (1 << 4) | (1 << 7),
}
_SETRWC_CLR_AB = 0b11  # clear_ab_vld: release both SrcA and SrcB
_SETRWC_SET_AB = 0b11  # BitMask: reset the SrcA and SrcB counters


def _decode_stallwait(word):
    return {
        "opcode": word >> 24,
        "stall_res": (word >> 15) & 0x1FF,
        "wait_res": word & 0x7FFF,
    }


def _decode_setrwc(word):
    return {
        "opcode": word >> 24,
        "clear_ab_vld": (word >> 22) & 0x3,
        "rwc": (word >> 6) & 0xFFFF,
        "bitmask": word & 0x3F,
    }


@pytest.mark.skipif(
    get_chip_architecture()
    not in (ChipArchitecture.WORMHOLE, ChipArchitecture.BLACKHOLE),
    reason="The SrcB wait is in the Wormhole and Blackhole A2D math MOPs.",
)
def test_a2d_srcb_release_order():
    """A2D MOVA2D MOPs must wait for SrcB valid, and the B2D SCALAR MOVB2D MOP for SrcA valid,
    before SETRWC CLR_AB releases both banks.

    This checks the end ops the real MOP builders program; it does not run the MOP.
    """
    formats = input_output_formats([DataFormat.Int32])[0]
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=[32, 32],
        stimuli_format_B=formats.input_format,
        input_dimensions_B=[32, 32],
    )
    configuration = TestConfig(
        "sources/eltwise_unary_datacopy_srcb_release_test.cpp",
        formats,
        variant_stimuli=StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=1,
            twos_complement=True,
        ),
    )

    words = [int(word) & 0xFFFFFFFF for word in configuration.run().result]
    arch = get_chip_architecture()

    def expected_wait(wait_res):
        return {
            "opcode": _STALLWAIT_OPCODE,
            "stall_res": _STALL_RES_MATH,
            "wait_res": wait_res,
        }

    def expected_release(bitmask):
        return {
            "opcode": _SETRWC_OPCODE,
            "clear_ab_vld": _SETRWC_CLR_AB,
            "rwc": 0,
            "bitmask": bitmask,
        }

    # (path, waited source, expected STALLWAIT, expected SETRWC), in the order the kernel records them.
    paths = (
        (
            "MOVA2D DEST_NORM",
            "SRCB_VLD",
            expected_wait(_WAIT_RES_MATH_SRCB_VLD[arch]),
            expected_release(_SETRWC_SET_AB),
        ),
        (
            "MOVA2D DEST_32B_LOW",
            "SRCB_VLD",
            expected_wait(_WAIT_RES_MATH_SRCB_VLD[arch]),
            expected_release(_SETRWC_SET_AB),
        ),
        (
            "MOVB2D SCALAR",
            "SRCA_VLD",
            expected_wait(_WAIT_RES_MATH_SRCA_VLD[arch]),
            expected_release(0),
        ),
    )
    for index, (path, source, wait, release) in enumerate(paths):
        end_op0, end_op1 = words[2 * index : 2 * index + 2]
        assert _decode_stallwait(end_op0) == wait, (
            f"{path} end op 0 is {hex(end_op0)} = {_decode_stallwait(end_op0)}; "
            f"expected STALLWAIT(STALL_MATH, MATH | {source}) = {wait}"
        )
        assert _decode_setrwc(end_op1) == release, (
            f"{path} end op 1 is {hex(end_op1)} = {_decode_setrwc(end_op1)}; "
            f"expected SETRWC(CLR_AB, 0, 0, 0, 0, {release['bitmask']}) = {release}"
        )


@parametrize(**DATACOPY_SWEEP)
def test_eltwise_unary_datacopy(
    formats,
    dest_acc,
    dest_sync,
    tile_dimensions,
    tilize,
    input_dimensions,
    reinit_per_tile,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        dest_sync,
        tile_dimensions,
        tilize,
        input_dimensions,
        reinit_per_tile=reinit_per_tile,
    )


@parametrize(**DATACOPY_SUB_BYTE_SWEEP)
def test_eltwise_unary_datacopy_sub_byte_bfp(
    formats,
    dest_acc,
    tile_dimensions,
    tilize,
    input_dimensions,
):
    _run_unary_datacopy_test(
        formats,
        dest_acc,
        DestSync.Half,
        tile_dimensions,
        tilize,
        input_dimensions,
        quantize_golden_input=True,
    )
