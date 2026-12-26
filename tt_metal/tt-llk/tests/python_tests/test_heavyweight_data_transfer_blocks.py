# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side guards for the heavyweight golden's data-transfer blocks.

No kernel, no device. Each transfer boundary in
``helpers/golden_generator/heavyweight/data_transfer_blocks`` encodes a hardware rule:
how much mantissa survives, which format pairs are legal, what Dest can hold, how the
packer narrows a ReLU threshold. A wrong rule makes the golden confidently wrong.
These tests pin each rule in isolation, with every expected value written out here rather
than computed by the code under test.

They pin the rules as documented. Agreement with silicon is established end to end by
the tests that use the golden.
"""

import math
import warnings

import pytest
import torch
from helpers import unpack as unpack_module
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.data_transfer_blocks import (
    BlackholeDataTransferBlocks,
    EdgeMaskMode,
    Geometry,
    PackEdgeMask,
    QuasarDataTransferBlocks,
    UnmodelledHardwareWarning,
    WormholeDataTransferBlocks,
    apply_relu,
)
from helpers.golden_generator.heavyweight.data_transfer_blocks.l1_codec import (
    tile_bytes_for,
)
from helpers.golden_generator.heavyweight.data_transfer_blocks.storage import (
    FP32_MANTISSA_BITS,
    to_dest_storage,
    truncate_mantissa,
)
from helpers.golden_generator.heavyweight.data_transfer_blocks.units.sfpu import (
    AbsMod1,
    CastMod1,
    ConfigMod1,
    EnccMod1,
    GtMod1,
    IaddMod1,
    LaneConfig,
    MadMod1,
    Mod0,
    MovMod1,
    NonlinearMod1,
    RoundingMode,
    SetccMod1,
    SfpuReg,
    Shft2Mod1,
    ShftMod1,
    StochRndMod1,
    SwapMod1,
    VectorUnit,
)
from helpers.llk_params import (
    DestAccumulation,
    MathFidelity,
    MathOperation,
    PackerReluType,
    StochasticRounding,
    Transpose,
    format_dict,
)
from helpers.tilize_untilize import untilize_block

QUASAR = QuasarDataTransferBlocks()
WORMHOLE = WormholeDataTransferBlocks()
BLACKHOLE = BlackholeDataTransferBlocks()

TILE = 1024
ONE_TILE_GEOMETRY = Geometry(num_faces=4, face_r_dim=16)
# Two faces of a single row: a 1x32 tile, the smallest shape where BFP's
# 16-exponent minimum pads the stride beyond the datum count.
ONE_ROW_TILE_GEOMETRY = Geometry(num_faces=2, face_r_dim=1)


def _arch_id(blocks):
    """The architecture's name, for a parametrize id."""
    return blocks.chip_architecture.name.capitalize()


def _tile_of(*values):
    """A full tile whose leading datums are `values` and the rest zero."""
    tile = torch.zeros(TILE, dtype=torch.float32)
    tile[: len(values)] = torch.tensor(values, dtype=torch.float32)
    return tile


def _bits(t):
    return t.float().view(torch.int32)


# ---------------------------------------------------------------------------
# Architecture identity


def test_the_blocks_name_the_chip_their_pack_promotion_implies():
    """The chip these blocks model, and the invariant that reading it rests on.

    The operations layer resolves ``dest_acc`` with ``effective_dest_acc``,
    which promotes the outlier combination on every architecture but Quasar,
    while :meth:`Pack.check_outlier_promotion` keeps its own flag. The two
    agree only while every non-Quasar architecture sets that flag, so pin it
    here rather than meeting the disagreement as golden arithmetic.
    """
    for blocks, chip in (
        (QUASAR, ChipArchitecture.QUASAR),
        (WORMHOLE, ChipArchitecture.WORMHOLE),
        (BLACKHOLE, ChipArchitecture.BLACKHOLE),
    ):
        assert blocks.chip_architecture == chip
        assert blocks.arch.pack.promotes_outlier_to_32_bit_dest == (
            chip != ChipArchitecture.QUASAR
        )


# ---------------------------------------------------------------------------
# L1 -> src register precision


def test_float32_into_srca_truncates_to_ten_mantissa_bits():
    # 1 + 2^-10 + 2^-11 would round up to 1 + 2^-9, but the unpacker truncates.
    # Tf32 stated explicitly: a Float32 input does not name its own src family.
    l1 = QUASAR.pack_to_l1(
        _tile_of(1 + 2**-10 + 2**-11, -(1 + 2**-10 + 2**-23)), DataFormat.Float32
    )
    src = QUASAR.l1_to_srcA(l1, DataFormat.Float32, DataFormat.Tf32)
    assert src[0].item() == 1 + 2**-10
    assert src[1].item() == -(1 + 2**-10)


@pytest.mark.parametrize(
    "l1_format", [DataFormat.Float16_b, DataFormat.Float16, DataFormat.Float32]
)
def test_a_nan_keeps_its_sign_through_l1_and_dest(l1_format):
    """signbit reads the sign of a NaN, which the unpacker and Dest keep. The
    shared decoder gives every NaN one sign, and torch narrows every NaN to
    bf16 as a negative one."""
    nan = float("nan")
    tile = _tile_of(nan, -nan, 1.0)
    tile.view(torch.int32)[0] = 0x7FC00000
    tile.view(torch.int32)[1] = -0x00400000
    values = QUASAR.unpack_from_l1(QUASAR.pack_to_l1(tile, l1_format), l1_format)
    assert torch.signbit(values[:3]).tolist() == [False, True, False]
    stored = to_dest_storage(values.float(), DataFormat.Float16_b)
    assert torch.signbit(stored[:3]).tolist() == [False, True, False]
    assert bool(torch.isnan(stored[:2]).all())


def test_a_defaulted_wide_float_src_format_is_refused():
    """The device picks Float16 or Float16_b from the output format when
    dest_acc is off, and both clip where Tf32 would not, so the input alone
    does not determine the register family, exactly as dest_format_for says."""
    l1 = QUASAR.pack_to_l1(_tile_of(1.0), DataFormat.Float32)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="does not determine the src register family"
    ):  # allow-pytest.raises: host-only test
        QUASAR.l1_to_srcA(l1, DataFormat.Float32)
    # dest_acc on, the device really does use Tf32, so no caller input needed.
    assert (
        QUASAR.l1_to_srcA(l1, DataFormat.Float32, geometry=Geometry(dest_acc=True))[
            0
        ].item()
        == 1.0
    )


def test_srcs_is_refused_on_architectures_without_it():
    """SrcS is Quasar-only: no UNP_S unpacker and no _is_srcs_32bit_mode_ on
    Wormhole or Blackhole, so the blocks must not answer for it."""
    for blocks in (WORMHOLE, BLACKHOLE):
        with pytest.raises(  # allow-pytest.raises: host-only test
            ValueError, match="no SrcS register"
        ):  # allow-pytest.raises: host-only test
            blocks.srcs_format(DataFormat.Float16_b)


def test_float16_b_src_keeps_ten_mantissa_bits_not_seven():
    """Float16_b is an alias for Tf32 in a src register, not a bf16 truncation."""
    l1 = QUASAR.pack_to_l1(_tile_of(1 + 2**-10), DataFormat.Float32)
    src = QUASAR.l1_to_srcA(l1, DataFormat.Float32, DataFormat.Float16_b)
    assert src[0].item() == 1 + 2**-10


def test_float16_src_saturates_and_flushes_outside_its_range():
    l1 = QUASAR.pack_to_l1(
        _tile_of(70000.0, -70000.0, 2**-15, 2**-14), DataFormat.Float32
    )
    src = QUASAR.l1_to_srcA(l1, DataFormat.Float32, DataFormat.Float16).float()
    assert src[0].item() == float("inf")
    assert src[1].item() == float("-inf")
    assert src[2].item() == 0.0  # fp16 subnormal: flushed
    assert src[3].item() == 2**-14  # smallest fp16 normal: kept


@pytest.mark.parametrize("dest_acc", [False, True])
def test_float32_into_srcs_keeps_every_bit(dest_acc):
    x = _tile_of(1 + 2**-23, -(1 + 2**-10 + 2**-11), 3.14159265)
    l1 = QUASAR.pack_to_l1(
        x, DataFormat.Float32, geometry=Geometry(use_srcs=True, dest_acc=dest_acc)
    )
    srcs = QUASAR.l1_to_srcS(l1, DataFormat.Float32, dest_acc=dest_acc)
    assert torch.equal(_bits(srcs), _bits(x))


@pytest.mark.parametrize(
    "l1_format, dest_acc, expected",
    [
        (DataFormat.Float32, False, DataFormat.Float32),
        (DataFormat.Float32, True, DataFormat.Float32),
        (DataFormat.Float16_b, True, DataFormat.Float16_b),
        (DataFormat.Float16, True, DataFormat.Float16),
        (DataFormat.Fp8_e4m3, True, DataFormat.Float32),
        (DataFormat.MxFp8R, True, DataFormat.Float16_b),
        (DataFormat.MxFp4, False, DataFormat.Float16_b),
        (DataFormat.Int8, True, DataFormat.Int8),
    ],
)
def test_srcs_storage_format(l1_format, dest_acc, expected):
    assert QUASAR.srcs_format(l1_format, dest_acc) == expected


# ---------------------------------------------------------------------------
# Unpack transpose

# Float16 holds every integer below 2048 exactly, so the values double as their
# own L1 positions.


def _unpack_with(transpose, tile_count=1):
    values = torch.arange(1024.0 * tile_count)
    geometry = Geometry(tile_count=tile_count)
    l1 = QUASAR.pack_to_l1(values, DataFormat.Float16, geometry=geometry)
    got = QUASAR.l1_to_srcA(
        l1, DataFormat.Float16, transpose=transpose, geometry=geometry
    )
    return values, got


def _logical_tiles(values, tile_count):
    return untilize_block(
        values.float(),
        stimuli_format=DataFormat.Float32,
        dimensions=[32, 32 * tile_count],
        tile_dimensions=[32, 32],
    ).reshape(32, tile_count, 32)


def test_unpack_transpose_transposes_every_tile_in_place():
    """Faces 0, 2, 1, 3 with each face transposed is a 32x32 transpose, per tile."""
    values, got = _unpack_with(Transpose.Yes, tile_count=2)
    before, after = _logical_tiles(values, 2), _logical_tiles(got, 2)
    for tile in range(2):
        assert torch.equal(after[:, tile], before[:, tile].T)


def test_unpack_transpose_no_leaves_the_tile_alone():
    """Transpose.No is truthy, so a plain ``if`` would transpose it too."""
    values, got = _unpack_with(Transpose.No)
    assert torch.equal(got, values)


def test_unpack_transpose_refuses_a_partial_tile():
    l1 = QUASAR.pack_to_l1(
        torch.arange(512.0), DataFormat.Float16, geometry=Geometry(num_faces=2)
    )
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="full 32x32 tiles only"
    ):  # allow-pytest.raises: host-only test
        QUASAR.l1_to_srcA(
            l1,
            DataFormat.Float16,
            transpose=Transpose.Yes,
            geometry=Geometry(num_faces=2),
        )


# ---------------------------------------------------------------------------
# Legal and illegal format pairs, per architecture


@pytest.mark.parametrize(
    "l1_format, src_format",
    [
        (DataFormat.Int32, None),  # Int32 reaches Dest or SrcS only
        (DataFormat.Int32, DataFormat.Int32),
        (DataFormat.Float32, DataFormat.Float32),  # a 19-bit datum cannot hold fp32
        (DataFormat.Int8, DataFormat.Float16),  # an integer does not become a float
        (DataFormat.Float16_b, DataFormat.Int16),
    ],
)
def test_quasar_rejects_illegal_srca_pairs(l1_format, src_format):
    l1 = QUASAR.pack_to_l1(torch.ones(TILE), l1_format)
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        QUASAR.l1_to_srcA(l1, l1_format, src_format)


@pytest.mark.parametrize(
    "l1_format, src_format",
    [
        (DataFormat.Float32, DataFormat.Tf32),
        (DataFormat.Float32, DataFormat.Float16),
        (DataFormat.MxFp8P, DataFormat.Float16_b),
        (DataFormat.Int8, DataFormat.Int8),
        (DataFormat.UInt8, DataFormat.UInt8),
    ],
)
def test_quasar_accepts_legal_srca_pairs(l1_format, src_format):
    l1 = QUASAR.pack_to_l1(torch.ones(TILE), l1_format)
    QUASAR.l1_to_srcA(l1, l1_format, src_format)


@pytest.mark.parametrize(
    "l1_format, src_format",
    [
        (DataFormat.Float16_b, DataFormat.Float16),
        (DataFormat.Float16, DataFormat.Tf32),
    ],
)
def test_srcs_rejects_converting_fp16_under_dest_acc(l1_format, src_format):
    l1 = QUASAR.pack_to_l1(
        torch.ones(TILE), l1_format, geometry=Geometry(use_srcs=True, dest_acc=True)
    )
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        QUASAR.l1_to_srcS(l1, l1_format, src_format, dest_acc=True)


@pytest.mark.parametrize(
    "blocks, l1_format",
    [
        (QUASAR, DataFormat.Bfp8_b),  # Quasar has no block float
        (QUASAR, DataFormat.Bfp4_b),
        (WORMHOLE, DataFormat.MxFp8R),  # MX is Quasar-only
        (WORMHOLE, DataFormat.Fp8_e4m3),  # Wormhole's only fp8 is Lf8
        (BLACKHOLE, DataFormat.MxInt8),
        (BLACKHOLE, DataFormat.Int4),  # plain Int4 is Quasar-only
    ],
    ids=lambda v: getattr(v, "name", type(v).__name__),
)
def test_a_format_the_architecture_cannot_hold_is_refused(blocks, l1_format):
    assert not blocks.supports(l1_format)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="cannot read"
    ):  # allow-pytest.raises: host-only test
        blocks.src_format(l1_format)


@pytest.mark.parametrize(
    "blocks, l1_format",
    [(QUASAR, DataFormat.Tf32), (WORMHOLE, DataFormat.Bfp8)],
    ids=lambda v: getattr(v, "name", type(v).__name__),
)
def test_a_real_format_without_a_codec_says_so(blocks, l1_format):
    """Not a KeyError, and not a claim that the hardware cannot hold it."""
    assert not blocks.supports(l1_format)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="no L1 codec"
    ):  # allow-pytest.raises: host-only test
        blocks.src_format(l1_format)


def test_wormhole_without_a_pair_table_still_rejects_a_non_src_format():
    l1 = WORMHOLE.pack_to_l1(torch.ones(TILE), DataFormat.Float16_b)
    WORMHOLE.l1_to_srcA(l1, DataFormat.Float16_b, DataFormat.Tf32)
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        WORMHOLE.l1_to_srcA(l1, DataFormat.Float16_b, DataFormat.Int8)


def test_a_tensor_is_not_an_l1_buffer():
    with pytest.raises(TypeError):  # allow-pytest.raises: host-only test
        QUASAR.l1_to_srcA(torch.ones(TILE), DataFormat.Float16_b)


# ---------------------------------------------------------------------------
# Dest width and storage


@pytest.mark.parametrize(
    "l1_format, dest_acc, expected",
    [
        (DataFormat.Float16_b, False, DataFormat.Float16_b),
        (DataFormat.Float16, False, DataFormat.Float16),
        (DataFormat.MxFp8R, False, DataFormat.Float16_b),
        (DataFormat.Float16_b, True, DataFormat.Float32),
        (DataFormat.Float32, True, DataFormat.Float32),
        (DataFormat.Int8, False, DataFormat.Int8),
        (DataFormat.Int8, True, DataFormat.Int32),
    ],
)
def test_dest_format_follows_the_input_and_dest_acc(l1_format, dest_acc, expected):
    assert QUASAR.dest_format_for(l1_format, dest_acc) == expected


def test_a_wide_float_input_with_16_bit_dest_does_not_guess_the_family():
    """Tf32 is not parametrized in: it has no L1 codec, so it raises for that
    reason first and would pass this test without exercising the family check.
    ``test_a_real_format_without_a_codec_says_so`` covers it."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="does not determine the register family"
    ):  # allow-pytest.raises: host-only test
        QUASAR.dest_format_for(DataFormat.Float32, False)


@pytest.mark.parametrize(
    "dest_format, dest_acc",
    [
        (DataFormat.Float32, False),
        (DataFormat.Float16_b, True),
        (DataFormat.Int32, False),
    ],
)
def test_a_dest_format_that_contradicts_dest_acc_is_refused(dest_format, dest_acc):
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        QUASAR.resolve_dest_format(dest_format, DataFormat.Float16_b, dest_acc)


def test_a_float16_dest_holds_no_denormal():
    dest = QUASAR.src_to_dest(
        torch.tensor([2**-15, 2**-14, -(2**-20)]), DataFormat.Float16
    )
    assert dest.float().tolist() == [0.0, 2**-14, 0.0]


def test_dest_rounds_on_every_accumulating_write():
    """256 + 1 is not a bf16, so each pass lands back on 256 instead of reaching 259."""
    dest = QUASAR.src_to_dest(torch.tensor([256.0]), DataFormat.Float16_b)
    for _ in range(3):
        dest = QUASAR.src_to_dest(
            torch.tensor([1.0]), DataFormat.Float16_b, current=dest
        )
    assert dest.float().item() == 256.0


# ---------------------------------------------------------------------------
# Dest -> src feedback


def test_float16_b_dest_feeds_back_seven_mantissa_bits():
    back = QUASAR.dest_to_srcA(torch.tensor([1 + 2**-7 + 2**-9]), DataFormat.Float16_b)
    assert back.item() == 1 + 2**-7


def test_int16_dest_is_carried_unchanged():
    """Transport through the bf16 label, not a conversion: 257 must not become 256."""
    back = QUASAR.dest_to_srcA(
        torch.tensor([257.0, 1001.0, -32767.0]), DataFormat.Int16
    )
    assert back.tolist() == [257.0, 1001.0, -32767.0]


def test_int32_dest_saturates_to_int8_magnitude():
    back = QUASAR.dest_to_srcA(
        torch.tensor([300.0, -300.0, 127.0, -128.0, 5.0]), DataFormat.Int32
    )
    assert back.tolist() == [127.0, -127.0, 127.0, -127.0, 5.0]


def test_float32_dest_feeds_back_ten_mantissa_bits():
    back = QUASAR.dest_to_srcA(
        torch.tensor([1 + 2**-10 + 2**-11]), DataFormat.Float32, DataFormat.Tf32
    )
    assert back.item() == 1 + 2**-10


def test_float32_dest_into_a_float16_src_rebiases_into_the_fp16_range():
    back = QUASAR.dest_to_srcA(
        torch.tensor([1e-6, 1e5, 1.5]), DataFormat.Float32, DataFormat.Float16
    ).float()
    assert back.tolist() == [0.0, float("inf"), 1.5]


# ---------------------------------------------------------------------------
# L1 codecs: partial and multi-tile geometry


@pytest.mark.parametrize("num_faces, face_r_dim", [(1, 1), (1, 8), (2, 4), (4, 16)])
def test_partial_tiles_round_trip(num_faces, face_r_dim):
    n = num_faces * face_r_dim * 16
    x = (
        torch.arange(n, dtype=torch.float32) % 256 - 128
    ) / 8  # <= 8 bits: exact in bf16
    geometry = Geometry(num_faces=num_faces, face_r_dim=face_r_dim)
    l1 = QUASAR.pack_to_l1(x, DataFormat.Float16_b, geometry=geometry)
    assert len(l1) == 2 * n
    back = QUASAR.unpack_from_l1(l1, DataFormat.Float16_b, geometry=geometry)
    assert torch.equal(back.float(), x)


@pytest.mark.parametrize(
    "l1_format, low",
    [(DataFormat.Int4, -7), (DataFormat.UInt4, 0)],
    ids=["Int4", "UInt4"],
)
@pytest.mark.parametrize("decode", ["batched", "per_tile"])
@pytest.mark.parametrize("num_faces, face_r_dim", [(1, 1), (2, 1), (1, 8), (4, 16)])
def test_4bit_partial_tiles_round_trip(
    monkeypatch, l1_format, low, decode, num_faces, face_r_dim
):
    """A one-row 4-bit face is 8 B, padded to 16 B in L1. The padding must not
    decode as datums, on either decode path."""
    if decode == "per_tile":
        monkeypatch.delitem(unpack_module._ARRAY_DECODERS, l1_format)
    n = num_faces * face_r_dim * 16
    geometry = Geometry(num_faces=num_faces, face_r_dim=face_r_dim, tile_count=2)
    x = torch.arange(2 * n) % 15 + low
    l1 = QUASAR.pack_to_l1(x, l1_format, geometry=geometry)
    back = QUASAR.unpack_from_l1(l1, l1_format, geometry=geometry)
    assert torch.equal(back.long(), x)
    src = QUASAR.l1_to_srcA(l1, l1_format, geometry=geometry)
    assert torch.equal(src.long(), x)


def test_int4_is_sign_magnitude_two_per_byte_and_unpacks_to_int8():
    """Bit 3 is the sign and the even datum takes the low nibble, as
    ``pack_int4`` writes it. The unpacker widens it to Int8 unchanged."""
    x = torch.arange(2 * TILE) % 15 - 7
    l1 = QUASAR.pack_to_l1(x, DataFormat.Int4)
    assert len(l1) == TILE
    # Datums 0 and 1 are -7 and -6: sign set, magnitudes 7 and 6.
    assert l1[0] == 0xEF
    assert torch.equal(QUASAR.unpack_from_l1(l1, DataFormat.Int4).long(), x)
    assert QUASAR.src_format(DataFormat.Int4) == DataFormat.Int8
    src = QUASAR.l1_to_srcA(l1[: TILE // 2], DataFormat.Int4)
    assert src.dtype == torch.int8
    assert torch.equal(src.long(), x[:TILE])
    # 0x8 is sign-magnitude -0, which reads as 0.
    assert QUASAR.unpack_from_l1(bytes([0x98]) * (TILE // 2), DataFormat.Int4)[
        :2
    ].tolist() == [0, -1]


def test_uint4_is_unsigned_two_per_byte_and_unpacks_to_uint8():
    """0..15 with no sign bit, the even datum in the low nibble. The unpacker
    widens it to UInt8 unchanged."""
    x = torch.arange(2 * TILE) % 16
    l1 = QUASAR.pack_to_l1(x, DataFormat.UInt4)
    assert len(l1) == TILE
    # Datums 0 and 1 are 0 and 1.
    assert l1[0] == 0x10
    assert torch.equal(QUASAR.unpack_from_l1(l1, DataFormat.UInt4).long(), x)
    assert QUASAR.src_format(DataFormat.UInt4) == DataFormat.UInt8
    src = QUASAR.l1_to_srcA(l1[: TILE // 2], DataFormat.UInt4)
    assert torch.equal(src.long(), x[:TILE])
    # 0xF8 holds 8 and 15, where Int4 would read 0x8 as -0.
    assert QUASAR.unpack_from_l1(bytes([0xF8]) * (TILE // 2), DataFormat.UInt4)[
        :2
    ].tolist() == [8, 15]


def test_multi_tile_buffers_round_trip_tile_by_tile():
    x = torch.randn(3 * TILE, generator=torch.Generator().manual_seed(0))
    l1 = QUASAR.pack_to_l1(x, DataFormat.Float32, geometry=ONE_TILE_GEOMETRY)
    assert len(l1) == 3 * 4 * TILE
    back = QUASAR.unpack_from_l1(l1, DataFormat.Float32, geometry=ONE_TILE_GEOMETRY)
    assert torch.equal(_bits(back), _bits(x))


@pytest.mark.parametrize(
    "l1_format, geometry, expected_bytes",
    [
        # BFP holds at least 16 exponents: 48 bytes for a 1x32 tile, not 34.
        (DataFormat.Bfp8_b, ONE_ROW_TILE_GEOMETRY, 48),
        # MX dense vs the SrcS per-slice layout, and its 32-bit variant.
        (DataFormat.MxFp8R, ONE_TILE_GEOMETRY, 1056),
        (DataFormat.MxFp8R, Geometry(use_srcs=True), 1152),
        (
            DataFormat.MxFp8R,
            Geometry(use_srcs=True, dest_acc=True),
            1280,
        ),
    ],
)
def test_tile_stride_accounts_for_padding_and_layout(
    l1_format, geometry, expected_bytes
):
    got = tile_bytes_for(
        l1_format,
        geometry.num_faces,
        geometry.face_r_dim,
        geometry.use_srcs,
        geometry.dest_acc,
    )
    assert got == expected_bytes


def test_multi_tile_bfp8_reads_every_tile_at_the_padded_stride():
    """A datum-count stride (34 B) would misalign every tile after the first."""
    geometry = ONE_ROW_TILE_GEOMETRY
    tiles = [torch.full((32,), float(v)) for v in (0.5, -2.0, 8.0)]
    l1 = WORMHOLE.pack_to_l1(torch.cat(tiles), DataFormat.Bfp8_b, geometry=geometry)
    assert len(l1) == 3 * 48
    back = WORMHOLE.unpack_from_l1(l1, DataFormat.Bfp8_b, geometry=geometry).float()
    assert back.tolist() == torch.cat(tiles).tolist()


@pytest.mark.parametrize("datums", [TILE + 1, 2 * TILE - 1, TILE // 2])
def test_a_partial_tile_is_refused_rather_than_dropped(datums):
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="whole number"
    ):  # allow-pytest.raises: host-only test
        QUASAR.pack_to_l1(torch.ones(datums), DataFormat.Float32)


def test_an_explicit_tile_count_packs_a_prefix_but_not_past_the_end():
    x = torch.arange(2 * TILE, dtype=torch.float32)
    l1 = QUASAR.pack_to_l1(x, DataFormat.Float32, geometry=Geometry(tile_count=1))
    assert QUASAR.unpack_from_l1(l1, DataFormat.Float32).tolist() == x[:TILE].tolist()
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="tile_count=3"
    ):  # allow-pytest.raises: host-only test
        QUASAR.pack_to_l1(x, DataFormat.Float32, geometry=Geometry(tile_count=3))


# ---------------------------------------------------------------------------
# Packer ReLU and its 16-bit threshold field


def test_min_threshold_compares_against_the_truncated_bf16_threshold():
    """0.3 truncates to 0.298828125 in the register. A rounding bf16 cast would
    give 0.30078125 and wrongly zero 0.2995."""
    out = apply_relu(
        torch.tensor([0.29, 0.2995, 0.31, -1.0]),
        PackerReluType.MinThresholdRelu,
        0.3,
        DataFormat.Float16_b,
    )
    assert out.tolist() == pytest.approx([0.0, 0.2995, 0.31, 0.0])


def test_a_32_bit_dest_reads_the_threshold_as_bf16_too():
    out = apply_relu(
        torch.tensor([0.2995]), PackerReluType.MinThresholdRelu, 0.3, DataFormat.Float32
    )
    assert out.tolist() == pytest.approx([0.2995])


def test_a_float16_dest_reads_the_threshold_as_rounded_fp16():
    """0.3 rounds to fp16 0.30004883, so float32 0.3 sits below it and is zeroed."""
    out = apply_relu(
        torch.tensor([0.3, 0.3001]),
        PackerReluType.MinThresholdRelu,
        0.3,
        DataFormat.Float16,
    )
    assert out.tolist() == pytest.approx([0.0, 0.3001])


def test_max_threshold_clamps_to_zero_and_the_threshold():
    out = apply_relu(
        torch.tensor([-1.0, 0.5, 2.0]), PackerReluType.MaxThresholdRelu, 1.0
    )
    assert out.tolist() == [0.0, 0.5, 1.0]


def test_zero_relu_and_no_relu():
    x = torch.tensor([-1.0, 2.0])
    assert apply_relu(x, PackerReluType.ZeroRelu).tolist() == [0.0, 2.0]
    assert apply_relu(x, PackerReluType.NoRelu).tolist() == [-1.0, 2.0]


# ---------------------------------------------------------------------------
# Packer edge mask


ROW = [1.0] * 16
FIRST_ONLY = [1.0] + [0.0] * 15


@pytest.mark.parametrize(
    "masked_when_set, word, expected_row",
    [
        # Quasar: a set bit masks. 0xFFFE masks datums 1..15, 0x0000 passes all.
        (True, 0xFFFE, FIRST_ONLY),
        (True, 0x0000, ROW),
        (True, 0xFFFF, [0.0] * 16),
        # Wormhole/Blackhole: a set bit keeps. 0x0001 keeps datum 0, 0xFFFF passes all.
        (False, 0x0001, FIRST_ONLY),
        (False, 0xFFFF, ROW),
        (False, 0x0000, [0.0] * 16),
    ],
)
def test_mask_polarity(masked_when_set, word, expected_row):
    out = PackEdgeMask(masks=(word,)).apply(
        torch.ones(32), masked_when_set=masked_when_set
    )
    assert out.tolist() == expected_row * 2


@pytest.mark.parametrize(
    "blocks, keep_first_word",
    [(QUASAR, 0xFFFE), (WORMHOLE, 0x0001), (BLACKHOLE, 0x0001)],
    ids=["quasar", "wormhole", "blackhole"],
)
def test_dest_to_l1_uses_the_architectures_polarity(blocks, keep_first_word):
    """The register value each architecture's reduce uses to keep column 0."""
    dest = blocks.src_to_dest(torch.ones(TILE), DataFormat.Float16_b)
    l1 = blocks.dest_to_l1(
        dest,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        edge_mask=PackEdgeMask(masks=(keep_first_word,)),
    )
    back = blocks.unpack_from_l1(l1, DataFormat.Float16_b).float()
    assert back.tolist() == FIRST_ONLY * (TILE // 16)


def test_negative_saturate_mode_replaces_with_minus_inf():
    mask = PackEdgeMask(masks=(0x0001,), mode=EdgeMaskMode.NEG_SATURATE)
    out = mask.apply(torch.ones(16), masked_when_set=True)
    assert out[0].item() == float("-inf")
    assert out[1:].tolist() == [1.0] * 15


def test_the_selector_picks_one_mask_per_row():
    mask = PackEdgeMask(masks=(0x0000, 0xFFFF), select=[0, 1, 1, 0])
    out = mask.apply(torch.ones(64), masked_when_set=True)
    assert out.tolist() == ROW + [0.0] * 16 + [0.0] * 16 + ROW


@pytest.mark.parametrize(
    "word, rows_on_mask_1",
    [
        (0x00000000, []),  # EDGE_MASK_FACE_ALL_ROWS_MASK_0
        (0x00000001, [0]),  # EDGE_MASK_FACE_ROW0_MASK_1
        (0x00010001, [0, 8]),  # EDGE_MASK_FACE_ROW0_ROW8_MASK_1
        (0x55555555, list(range(16))),  # EDGE_MASK_FACE_ALL_ROWS_MASK_1
    ],
)
def test_face_select_words_expand_to_one_selector_per_row(word, rows_on_mask_1):
    mask = PackEdgeMask.from_face_select_words((0xFFFF, 0x0000), [word] * 4)
    face = [1 if row in rows_on_mask_1 else 0 for row in range(16)]
    assert list(mask.select) == face * 4


def test_quasar_reduce_col_keeps_rows_0_and_8_of_each_face():
    """Quasar's REDUCE_COL config: mask0 ALL, mask1 NONE on rows 0 and 8."""
    mask = PackEdgeMask.from_face_select_words((0xFFFF, 0x0000), [0x00010001] * 4)
    out = mask.apply(torch.ones(TILE), masked_when_set=True).reshape(64, 16)
    kept_rows = [r for r in range(64) if out[r].sum() == 16]
    assert kept_rows == [0, 8, 16, 24, 32, 40, 48, 56]
    assert out.sum().item() == 8 * 16


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(masks=(0xFFFF,) * 5),  # at most four masks
        dict(masks=()),
        dict(masks=(0x10000,)),  # each mask is 16 bits
        dict(masks=(0xFFFF, 0x0000), select=2),  # selects a mask that does not exist
        dict(masks=(0xFFFF, 0x0000), select=[0, 1, 2]),
        dict(masks=(0xFFFF,), select=[-1]),
    ],
)
def test_an_out_of_range_edge_mask_is_refused(kwargs):
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        PackEdgeMask(**kwargs)


def test_a_selector_shorter_than_the_rows_is_refused():
    with pytest.raises(ValueError, match="rows"):  # allow-pytest.raises: host-only test
        PackEdgeMask(masks=(0xFFFF,), select=[0]).apply(torch.ones(32))


@pytest.mark.parametrize("faces", [4, 2])
def test_face_select_words_repeat_for_every_tile(faces):
    """The packer reuses EDGE_MASK_SELECT_FACE0..3 for each tile it packs.

    The register set describes one tile, so a multi-tile pack applies the same
    pattern again rather than running off the end of the selector list.
    """
    rows_per_tile = faces * 16
    word = sum(1 << (2 * row) for row in range(16))  # every row picks mask 1
    mask = PackEdgeMask.from_face_select_words((0x0000, 0xFFFF), [word] * faces)
    assert mask.select_period == rows_per_tile

    kept = mask.keep(2 * rows_per_tile * 16).reshape(2 * rows_per_tile, 16)[:, 0]
    assert kept[:rows_per_tile].tolist() == kept[rows_per_tile:].tolist()


def test_a_period_that_does_not_tile_the_rows_is_refused():
    mask = PackEdgeMask.from_face_select_words((0xFFFF,), [0x0000] * 4)
    with pytest.raises(ValueError, match="tile"):  # allow-pytest.raises: host-only test
        mask.keep(100 * 16)


def test_data_that_is_not_whole_rows_is_refused():
    with pytest.raises(ValueError, match="rows"):  # allow-pytest.raises: host-only test
        PackEdgeMask(masks=(0xFFFF,)).apply(torch.ones(20))


# ---------------------------------------------------------------------------
# The pack block end to end


def test_dest_to_l1_applies_relu_then_packs():
    dest = QUASAR.src_to_dest(_tile_of(-2.0, 0.5, 3.0), DataFormat.Float16_b)
    l1 = QUASAR.dest_to_l1(
        dest,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        relu_type=PackerReluType.MaxThresholdRelu,
        relu_threshold=1.0,
    )
    back = QUASAR.unpack_from_l1(l1, DataFormat.Float16_b).float()
    assert back[:3].tolist() == [0.0, 0.5, 1.0]


def test_packing_an_int32_dest_to_uint8_saturates_instead_of_wrapping():
    """The L1 codec's uint8 cast would keep the low byte, so 1000 would land
    as 232. A negative keeps its magnitude, as on the simulator."""
    dest = QUASAR.src_to_dest(
        torch.tensor([1000, -5, 7] + [0] * (TILE - 3), dtype=torch.int32),
        DataFormat.Int32,
    )
    l1 = QUASAR.dest_to_l1(dest, DataFormat.UInt8, DataFormat.Int32)
    back = QUASAR.unpack_from_l1(l1, DataFormat.UInt8)
    assert back[:3].tolist() == [255, 5, 7]


def test_stochastic_rounding_warns_rather_than_pretending_to_reproduce_it():
    dest = QUASAR.src_to_dest(torch.ones(TILE), DataFormat.Float16_b)
    with pytest.warns(UnmodelledHardwareWarning, match="cannot be reproduced"):
        QUASAR.dest_to_l1(
            dest,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            stoch_rnd=StochasticRounding.Pack,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        QUASAR.dest_to_l1(dest, DataFormat.Float16_b, DataFormat.Float16_b)


# Exactly half an ULP of Float16_b above 1.0, so the two tie rules disagree on
# it and nothing else in the tile does.
BF16_TIE = 1.0 + 2**-8


def test_a_pack_that_rounds_an_unmeasured_tie_says_so():
    """The packer rounds to Dest precision for a caller that skipped Dest, so
    it holds the same unknown the FPU does and has to warn on the same datum."""
    tile = torch.full((TILE,), BF16_TIE)
    with pytest.warns(UnmodelledHardwareWarning, match="landed exactly on a tie"):
        WORMHOLE.dest_to_l1(tile, DataFormat.Float16_b, DataFormat.Float16_b)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        QUASAR.dest_to_l1(tile, DataFormat.Float16_b, DataFormat.Float16_b)


# An integer Dest narrows by saturation, not by wrapping. A plain torch cast
# gives 200 -> -56 for Int8, and a float beyond int32's range casts to an
# undefined value. The hardware clamps instead.
INTEGER_SATURATION_CASES = [
    (DataFormat.Int8, 200.0, 127),
    (DataFormat.Int8, -200.0, -127),
    # Sign-magnitude: the most negative two's-complement value has no encoding.
    (DataFormat.Int8, -128.0, -127),
    (DataFormat.Int16, 40000.0, 32767),
    (DataFormat.Int16, -40000.0, -32767),
    # Beyond float32's ability to even name int32's max, so the clamp has to
    # happen in a wider type or the cast is undefined.
    (DataFormat.Int32, 3e38, 2147483647),
    (DataFormat.Int32, -3e38, -2147483647),
    # Unsigned uses the full range, with no sign-magnitude adjustment.
    (DataFormat.UInt8, 300.0, 255),
    (DataFormat.UInt8, -5.0, 0),
]


@pytest.mark.parametrize(
    "dest_format, value, expected",
    INTEGER_SATURATION_CASES,
    ids=[f"{c[0].name}-{c[1]:g}" for c in INTEGER_SATURATION_CASES],
)
def test_integer_dest_saturates_instead_of_wrapping(dest_format, value, expected):
    got = to_dest_storage(torch.tensor([value]), dest_format)
    assert got.item() == expected


@pytest.mark.parametrize(
    "value, expected",
    [(float("nan"), 0), (float("inf"), 127), (float("-inf"), -127)],
    ids=["nan", "inf", "-inf"],
)
def test_non_finite_into_an_integer_dest_is_not_undefined(value, expected):
    """A NaN survives a clamp and makes the cast undefined, so it is mapped
    before the clamp rather than left to torch."""
    got = to_dest_storage(torch.tensor([value]), DataFormat.Int8)
    assert got.item() == expected


# dest_acc widens an 8-bit integer input to a 32-bit Dest, so the src tensor is
# int8 while the bounds are Int32's. clamp applies them in the tensor's own
# dtype and raises on one it cannot name, so the widening has to come first.
@pytest.mark.parametrize(
    "blocks", [QUASAR, BLACKHOLE, WORMHOLE], ids=["Quasar", "Blackhole", "Wormhole"]
)
@pytest.mark.parametrize(
    "l1_format", [DataFormat.Int8, DataFormat.UInt8], ids=["Int8", "UInt8"]
)
def test_a_narrow_integer_src_reaches_a_wide_dest(blocks, l1_format):
    l1 = blocks.pack_to_l1(_tile_of(100.0), l1_format)
    src = blocks.l1_to_srcA(l1, l1_format)
    dest_format = blocks.dest_format_for(l1_format, DestAccumulation.Yes)
    assert dest_format is DataFormat.Int32
    assert blocks.src_to_dest(src, dest_format)[0].item() == 100


# An integer Dest accumulates exactly on the device. float32 holds integers
# only to 2^24, so accumulating there drops the low bits of a wide Dest value
# before it is narrowed back, and can push an in-range sum past INT32_MAX,
# where the saturation clamp then pins it.
INTEGER_ACCUMULATE_CASES = [
    (16777217, 1, 16777218),
    (16777217, 0, 16777217),
    (-16777217, -1, -16777218),
    (2147483000, 600, 2147483600),
    # Genuinely out of range, so this one does saturate.
    (2000000000, 300000000, 2147483647),
]


@pytest.mark.parametrize(
    "current, addend, expected",
    INTEGER_ACCUMULATE_CASES,
    ids=[f"{c[0]}+{c[1]}" for c in INTEGER_ACCUMULATE_CASES],
)
def test_integer_dest_accumulates_exactly(current, addend, expected):
    got = QUASAR.src_to_dest(
        torch.tensor([addend], dtype=torch.int32),
        DataFormat.Int32,
        torch.tensor([current], dtype=torch.int32),
    )
    assert got.item() == expected


# A derived Dest format gets the same checks as an explicit one. Deriving it is
# not a reason to skip them: an Int32 input with accumulation off would
# otherwise produce a 32-bit Dest that resolve_dest_format rejects when the
# caller passes the identical format by hand.
@pytest.mark.parametrize(
    "blocks, l1_format, dest_acc",
    [
        (QUASAR, DataFormat.Int32, False),  # 32-bit Dest, accumulation off
        (QUASAR, DataFormat.Int16, True),  # Int16 cannot drive a 32-bit Dest
        (WORMHOLE, DataFormat.UInt16, False),  # readable from L1, not a Dest format
        (WORMHOLE, DataFormat.UInt32, False),
    ],
    ids=["int32-no-acc", "int16-acc", "wh-uint16", "wh-uint32"],
)
def test_a_derived_integer_dest_is_checked_like_an_explicit_one(
    blocks, l1_format, dest_acc
):
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        blocks.dest_format_for(l1_format, dest_acc)


@pytest.mark.parametrize(
    "l1_format, dest_acc, expected",
    [
        (DataFormat.Int8, False, DataFormat.Int8),
        (DataFormat.Int8, True, DataFormat.Int32),
        (DataFormat.UInt8, False, DataFormat.UInt8),
        (DataFormat.UInt8, True, DataFormat.Int32),
        (DataFormat.Int16, False, DataFormat.Int16),
        (DataFormat.Int32, True, DataFormat.Int32),
        # Int4 lands as Int8 in the src register, so Dest follows Int8.
        (DataFormat.Int4, False, DataFormat.Int8),
        (DataFormat.Int4, True, DataFormat.Int32),
        # And UInt4 as UInt8.
        (DataFormat.UInt4, False, DataFormat.UInt8),
        (DataFormat.UInt4, True, DataFormat.Int32),
    ],
    ids=lambda v: getattr(v, "name", str(v)),
)
def test_the_legal_integer_dest_pairings_still_resolve(l1_format, dest_acc, expected):
    assert QUASAR.dest_format_for(l1_format, dest_acc) == expected


# The unpack-to-Dest path has its own legality table, and it is narrower than
# the src one: the unpacker does not widen, so no narrow L1 format has a
# 32-bit Dest target.
@pytest.mark.parametrize(
    "l1_format",
    [DataFormat.Float16_b, DataFormat.Float16, DataFormat.MxFp4, DataFormat.Int8],
    ids=lambda f: f.name,
)
def test_the_unpacker_does_not_widen_into_a_32_bit_dest(l1_format):
    l1 = QUASAR.pack_to_l1(torch.zeros(TILE), l1_format, geometry=ONE_TILE_GEOMETRY)
    with pytest.raises(ValueError):  # allow-pytest.raises: host-only test
        QUASAR.l1_to_dest(l1, l1_format, dest_acc=True, geometry=ONE_TILE_GEOMETRY)


@pytest.mark.parametrize("fraction", [0.75, 0.6], ids=["0.75ulp", "0.6ulp"])
def test_unpack_to_dest_truncates_rather_than_rounding(fraction):
    """There is no rounding stage in the unpack datapath, unlike the FPU's
    write to Dest, so a value above half a bf16 ULP still truncates down."""
    value = 1.0 + fraction * 2.0**-7
    l1 = QUASAR.pack_to_l1(
        torch.full((TILE,), value, dtype=torch.float32),
        DataFormat.Float32,
        geometry=ONE_TILE_GEOMETRY,
    )
    got = QUASAR.l1_to_dest(
        l1, DataFormat.Float32, DataFormat.Float16_b, geometry=ONE_TILE_GEOMETRY
    ).float()[0]
    assert got.item() == 1.0
    assert torch.tensor([value]).to(torch.bfloat16).float()[0].item() != 1.0


# DestAccumulation has no __bool__, so the enum passed in the geometry used
# to pick the 32-bit SrcS layout for BOTH members, 1280 bytes where No wants
# 1152, and the read back then decoded one tile in the wrong layout without
# complaining.
@pytest.mark.parametrize(
    "dest_acc, expected_bytes",
    [
        (False, 1152),
        (DestAccumulation.No, 1152),
        (True, 1280),
        (DestAccumulation.Yes, 1280),
    ],
    ids=["bool-False", "enum-No", "bool-True", "enum-Yes"],
)
def test_geometry_dest_acc_accepts_the_enum(dest_acc, expected_bytes):
    packed = QUASAR.pack_to_l1(
        torch.zeros(TILE),
        DataFormat.MxFp8R,
        geometry=Geometry(use_srcs=True, dest_acc=dest_acc),
    )
    assert len(packed) == expected_bytes


def test_the_enum_and_the_bool_round_trip_identically():
    values = torch.randn(TILE)
    out = []
    for dest_acc in (False, DestAccumulation.No):
        buf = QUASAR.pack_to_l1(
            values,
            DataFormat.MxFp8R,
            geometry=Geometry(use_srcs=True, dest_acc=dest_acc),
        )
        out.append(
            QUASAR.unpack_from_l1(
                buf,
                DataFormat.MxFp8R,
                geometry=Geometry(use_srcs=True, dest_acc=dest_acc),
            ).float()
        )
    assert torch.equal(out[0], out[1])


# MxFp8R and MxFp8P are the only MX formats the packer lays out in SrcS slices.
# The others raise NotImplementedError for use_srcs.
@pytest.mark.parametrize(
    "l1_format", [DataFormat.MxFp8R, DataFormat.MxFp8P], ids=lambda f: f.name
)
def test_the_srcs_slice_layout_follows_the_src_width_not_dest_acc(l1_format):
    """MX lands in SrcS as Float16_b, so its buffer holds 144-byte slices
    whatever dest_acc says. Keying the layout on dest_acc would read a
    device-written buffer at the 80-byte stride."""
    values = torch.randn(TILE)
    buf = QUASAR.pack_to_l1(
        values, l1_format, geometry=Geometry(use_srcs=True, dest_acc=False)
    )
    read = [
        QUASAR.l1_to_srcS(
            buf, l1_format, None, dest_acc=acc, geometry=ONE_TILE_GEOMETRY
        )
        for acc in (False, True)
    ]
    assert read[0].numel() == TILE
    assert torch.equal(read[0].float(), read[1].float())


# ---------------------------------------------------------------------------
# The FPU's per-architecture constants
#
# These pin the values, they do not establish them. Whether the split is (4, 6)
# and the multiplier reaches 9 bits is a hardware question settled by card
# dumps, and it is recorded in `arch.py` beside each value. What these tests
# add is that nothing can change one of them silently: before them, swapping
# the split, widening the multiplier or flipping a tie rule left the whole
# host suite green, so the constants the package makes its claims about were
# resting on nothing.


def _mantissa_width(sliced, original):
    """How many mantissa bits of `original` survive in `sliced`."""
    return next(
        bits
        for bits in range(FP32_MANTISSA_BITS + 1)
        if torch.equal(truncate_mantissa(original, bits), sliced)
    )


#: Every mantissa bit set, so any truncation width shows up as a different value.
ALL_MANTISSA_BITS = torch.tensor([float.fromhex("0x1.fffffep0")])


@pytest.mark.parametrize(
    "blocks, srcA_bits, srcB_bits",
    [(QUASAR, 7, 7), (WORMHOLE, 4, 6), (BLACKHOLE, 4, 6)],
    ids=["Quasar", "Wormhole", "Blackhole"],
)
def test_the_multiplier_takes_this_many_mantissa_bits_per_phase(
    blocks, srcA_bits, srcB_bits
):
    """The first phase's window, which is the mantissa split written out.

    Swapping the two numbers is the mutation this catches: `(6, 4)` on
    Wormhole and Blackhole is as plausible as `(4, 6)` to a reader and gives a
    different answer on every multiply.
    """
    first_A, first_B = blocks.fpu_operand_halves(
        ALL_MANTISSA_BITS, ALL_MANTISSA_BITS, 0
    )
    assert _mantissa_width(first_A, ALL_MANTISSA_BITS) == srcA_bits
    assert _mantissa_width(first_B, ALL_MANTISSA_BITS) == srcB_bits


@pytest.mark.parametrize(
    "blocks, reach",
    [(QUASAR, None), (WORMHOLE, 9), (BLACKHOLE, 9)],
    ids=["Quasar", "Wormhole", "Blackhole"],
)
def test_the_multiplier_reaches_this_far_into_srcA(blocks, reach):
    """srcA is truncated before the split on some architectures, so the bits
    past the multiplier's reach are missing from *every* phase and no fidelity
    recovers them. Summing the halves shows what the multiplier ever saw."""
    halves = [
        blocks.fpu_operand_halves(ALL_MANTISSA_BITS, ALL_MANTISSA_BITS, phase)[0]
        for phase in (0, 1)
    ]
    seen = halves[0] + halves[1]
    expected = (
        ALL_MANTISSA_BITS
        if reach is None
        else truncate_mantissa(ALL_MANTISSA_BITS, reach)
    )
    assert torch.equal(seen, expected)


@pytest.mark.parametrize(
    "blocks, rounded",
    [(QUASAR, 1.0), (BLACKHOLE, 1.0 + 2**-7)],
    ids=["Quasar_to_even", "Blackhole_away"],
)
def test_a_16_bit_dest_write_rounds_a_tie_this_way(blocks, rounded):
    """`BF16_TIE` is an exact half ULP of bf16 above 1.0, whose kept bit is
    even, so the two rounding modes land on different values. Wormhole is left
    out on purpose: its rule is unmeasured, and
    `test_a_pack_that_rounds_an_unmeasured_tie_says_so` covers that it warns
    rather than picking one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnmodelledHardwareWarning)
        out = blocks.src_to_dest(torch.full((4,), BF16_TIE), DataFormat.Float16_b)
    assert out[0].item() == rounded


# ---------------------------------------------------------------------------
# The arithmetic itself


@pytest.mark.parametrize("blocks", [QUASAR, WORMHOLE, BLACKHOLE], ids=_arch_id)
def test_elementwise_keeps_its_operands_in_order(blocks):
    """Subtraction is the only one of the three that is not commutative, so it
    is the only one where swapping srcA and srcB is invisible to a test that
    checks the operation ran at all."""
    srcA = torch.tensor([5.0, 1.0, -2.0])
    srcB = torch.tensor([3.0, 1.0, 4.0])
    assert blocks.fpu_elementwise(MathOperation.Elwsub, srcA, srcB).tolist() == [
        2.0,
        0.0,
        -6.0,
    ]
    assert blocks.fpu_elementwise(MathOperation.Elwadd, srcA, srcB).tolist() == [
        8.0,
        2.0,
        2.0,
    ]
    assert blocks.fpu_elementwise(MathOperation.Elwmul, srcA, srcB).tolist() == [
        15.0,
        1.0,
        -8.0,
    ]


@pytest.mark.parametrize("blocks", [QUASAR, WORMHOLE, BLACKHOLE], ids=_arch_id)
def test_an_integer_product_is_computed_wide_enough_not_to_wrap(blocks):
    """torch's narrow integer types wrap, and the hardware's accumulator does
    not. 100 * 100 in Int8 wraps to 16."""
    srcA = torch.tensor([100, -100], dtype=torch.int8)
    srcB = torch.tensor([100, 100], dtype=torch.int8)
    assert blocks.fpu_elementwise(MathOperation.Elwmul, srcA, srcB).tolist() == [
        10000,
        -10000,
    ]


@pytest.mark.parametrize("blocks", [QUASAR, WORMHOLE, BLACKHOLE], ids=_arch_id)
def test_the_product_network_multiplies_srcB_rows_by_srcA_columns(blocks):
    """Transposing the two is the mutation this catches. Both operands are
    square here on purpose, so a transposed product still has the right shape
    and only the numbers give it away."""
    srcB_rows = torch.tensor([[1.0, 2.0], [0.0, 1.0]])
    srcA_cols = torch.tensor([[1.0, 0.0], [3.0, 1.0]])
    assert blocks.fpu_sum_of_products(srcB_rows, srcA_cols).tolist() == [
        [7.0, 2.0],
        [3.0, 1.0],
    ]


@pytest.mark.parametrize(
    "math_fidelity, phases",
    [
        (MathFidelity.LoFi, 1),
        (MathFidelity.HiFi2, 2),
        (MathFidelity.HiFi3, 3),
        (MathFidelity.HiFi4, 4),
    ],
    ids=lambda value: value.name if hasattr(value, "name") else str(value),
)
@pytest.mark.parametrize("blocks", [QUASAR, WORMHOLE, BLACKHOLE], ids=_arch_id)
def test_a_multiply_runs_this_many_phases_at_each_fidelity(
    blocks, math_fidelity, phases
):
    """What fidelity buys, which is the whole reason the phase loop exists.

    Collapsing every fidelity to one phase leaves a plausible-looking product
    and makes the setting do nothing, and the phase indices have to start at 0
    because that is the one phase a non-finite operand is carried on.
    """
    assert list(blocks.fpu_phases(math_fidelity)) == list(range(phases))


def test_an_accumulated_dest_write_rounds_once():
    """``sum_of_products`` accumulates wider than Dest so that the write is the
    only rounding. Narrowing the product to fp32 first rounds twice, and a
    Float32 Dest is where the two differ: ``2**-24 + 2**-50`` is just over half
    an ulp of 1.0, but on its own it rounds to ``2**-24``, which then ties to
    even and leaves Dest at 1.0 instead of ``1 + 2**-23``.
    """
    current = torch.tensor([1.0], dtype=torch.float32)
    product = torch.tensor([2.0**-24 + 2.0**-50], dtype=torch.float64)
    written = QUASAR.src_to_dest(product, DataFormat.Float32, current)
    assert written.item() == 1.0 + 2**-23


@pytest.mark.parametrize(
    "srcA_format, srcB_format, expected",
    [
        (DataFormat.Tf32, DataFormat.Tf32, (0, 1, 2, 3)),
        (DataFormat.Tf32, DataFormat.Float16_b, (0, 1)),
        (DataFormat.Float16_b, DataFormat.Tf32, (0, 2)),
        (DataFormat.Float16_b, DataFormat.Float16_b, (0,)),
    ],
    ids=["both_wide", "wide_srcA", "wide_srcB", "both_narrow"],
)
def test_quasar_issues_only_the_phases_an_operand_can_feed(
    srcA_format, srcB_format, expected
):
    """Phase 1 reads srcA's low mantissa bits, phase 2 srcB's and phase 3 both,
    so an operand carrying none drops the phase that would read it. The counts
    mirror the static_asserts on `math_fidelity_schedule` in cmath_common.h,
    and the asymmetry is the part a phase count alone would not catch.
    """
    assert (
        tuple(QUASAR.fpu_phases(MathFidelity.HiFi4, srcA_format, srcB_format))
        == expected
    )


@pytest.mark.parametrize("blocks", [WORMHOLE, BLACKHOLE], ids=_arch_id)
def test_only_quasar_schedules_phases_by_format(blocks):
    """`get_math_num_fidelity_phases` takes the fidelity alone here, so naming
    the src formats changes nothing and a narrow operand still runs them all."""
    assert list(
        blocks.fpu_phases(
            MathFidelity.HiFi4, DataFormat.Float16_b, DataFormat.Float16_b
        )
    ) == list(range(4))


# ----------------------------------------------------------------------
# SFPU
# ----------------------------------------------------------------------


def _vector_unit(passes=1):
    """A reset Vector Unit on an empty Dst."""
    dst = QUASAR.sfpu_dst()
    return dst, QUASAR.sfpu_vector_unit(dst, passes)


def _lane0(vu, vd=0):
    return vu.lreg[vd][0, 0].item()


@pytest.mark.parametrize(
    "dest_format, values",
    [
        (DataFormat.Float32, [1.0, -2.5, 3.0e-38, float("inf")]),
        (DataFormat.Float16_b, [1.0, -2.5, 0.0078125, -0.0]),
        (DataFormat.Int32, [0, -1, 2**31 - 1, -(2**31)]),
        (DataFormat.Int16, [0, -1, 32767, -32767]),
        (DataFormat.UInt16, [0, 1, 65535, 40000]),
        (DataFormat.Int8, [0, -1, 127, -127]),
        (DataFormat.UInt8, [0, 1, 255, 128]),
    ],
)
def test_dst_reads_back_the_values_written(dest_format, values):
    dst = QUASAR.sfpu_dst()
    tile = torch.tensor(values * 4, dtype=format_dict[dest_format])
    dst.write_values(tile, dest_format)
    assert torch.equal(dst.read_values(dest_format, 16), tile)


def test_dst_refuses_a_read_in_a_format_no_store_left():
    dst = QUASAR.sfpu_dst()
    dst.write_values(torch.ones(16), DataFormat.Float32)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Dest holds"
    ):  # allow-pytest.raises: host-only test
        dst.read_values(DataFormat.Int32, 16)


def test_sfpload_reads_four_rows_of_alternate_columns():
    """Lane L reads row L // 8 and column 2 * (L % 8), plus one at address 2."""
    dst, vu = _vector_unit(passes=2)
    dst.write_values(torch.arange(64, dtype=torch.int32), DataFormat.Int32)
    vu.sfpload(0, Mod0.INT32, torch.tensor([0, 2]))
    lanes = torch.arange(32)
    even = (lanes // 8) * 16 + (lanes % 8) * 2
    assert vu.lreg[0][0].tolist() == even.tolist()
    assert vu.lreg[0][1].tolist() == (even + 1).tolist()


def test_sfpload_in_mode_srcb_takes_the_format_dest_holds():
    dst, vu = _vector_unit()
    dst.write_values(torch.full((16,), 1.5, dtype=torch.bfloat16), DataFormat.Float16_b)
    vu.sfpload(0, Mod0.SRCB, torch.tensor([0]))
    assert _lane0(vu) == 1.5


def test_sfpload_refuses_a_mode_that_reads_another_format():
    dst, vu = _vector_unit()
    dst.write_values(torch.ones(16), DataFormat.Float32)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not modelled"
    ):  # allow-pytest.raises: host-only test
        vu.sfpload(0, Mod0.INT16, torch.tensor([0]))


@pytest.mark.parametrize(
    "mode, dest_format, value, loaded",
    [
        (Mod0.UINT16, DataFormat.Float16_b, -2.0, 0xC000),
        (Mod0.UINT16, DataFormat.Float16_b, 2.0**-130, 0x0008),
        (Mod0.INT32, DataFormat.Float32, -(2.0**-130), -(2.0**-130)),
    ],
    ids=["bf16_bits", "bf16_denormal", "fp32_denormal"],
)
def test_an_integer_mode_moves_a_float_dests_bits_opaquely(
    mode, dest_format, value, loaded
):
    """UINT16 loads a Float16_b datum's 16 bits, and INT32 an fp32 datum as it
    is. Stored back in the same mode, the datum keeps its bits, a denormal the
    float modes would flush included, and Dest keeps its format."""
    dst, vu = _vector_unit()
    dst.write_values(
        torch.full((16,), value, dtype=format_dict[dest_format]), dest_format
    )
    vu.sfpload(0, mode, torch.tensor([0]))
    assert _lane0(vu) == loaded
    vu.sfpstore(0, mode, torch.tensor([2]))
    assert dst.format == dest_format
    stored = dst.read_values(dest_format, 16)
    assert torch.equal(stored[1], stored[0]) and stored[1].item() != 0.0


def test_an_integer_store_of_a_value_not_loaded_opaquely_retypes_dest():
    """A typecast's integer goes into a Float32 Dest in the same INT32 mode, and
    Dest then holds Int32."""
    dst, vu = _vector_unit()
    dst.write_values(torch.full((16,), 3.0), DataFormat.Float32)
    vu.sfpload(0, Mod0.INT32, torch.tensor([0]))
    vu.sfpmov(0, 1, MovMod1(0))
    vu.sfpstore(1, Mod0.INT32, torch.tensor([0]))
    assert dst.format == DataFormat.Int32


def test_sfpstore_of_bf16_truncates():
    """1 + 2**-7 + 2**-8 + 2**-20 is above the tie, so rounding would go up. The
    store keeps the top 16 bits, 1 + 2**-7."""
    dst, vu = _vector_unit()
    vu.lreg[0] = 1.0 + 2**-7 + 2**-8 + 2**-20
    vu.sfpstore(0, Mod0.BF16, torch.tensor([0]))
    assert dst.read_values(DataFormat.Float16_b, 16)[0].item() == 1.0 + 2**-7


def test_sfpstore_of_fp32_flushes_a_denormal_to_a_signed_zero():
    dst, vu = _vector_unit()
    vu.lreg[0] = -(2.0**-130)
    vu.sfpstore(0, Mod0.FP32, torch.tensor([0]))
    stored = dst.read_values(DataFormat.Float32, 16)[0]
    assert stored.item() == 0.0 and bool(torch.signbit(stored))


@pytest.mark.parametrize(
    "mode, dest_format, value, expected",
    [
        (Mod0.UINT16, DataFormat.UInt16, 70000, 70000 - 65536),
        (Mod0.INT16, DataFormat.Int16, -40000, -(40000 - 32768)),
        (Mod0.UINT8, DataFormat.UInt8, 300, 300 - 256),
        (Mod0.INT8, DataFormat.Int8, -130, -2),
    ],
)
def test_sfpstore_of_a_narrow_integer_wraps_rather_than_saturating(
    mode, dest_format, value, expected
):
    """A signed store keeps the sign and the low bits of the magnitude, and
    Dest then holds the store's format."""
    dst, vu = _vector_unit()
    vu.lreg[0] = value
    vu.sfpstore(0, mode, torch.tensor([0]))
    assert dst.read_values(dest_format, 16)[0] == expected


@pytest.mark.parametrize(
    "dest_format, stored",
    [
        (DataFormat.Float32, 1.0 + 2**-20),
        (DataFormat.Float16_b, 1.0),
    ],
)
def test_sfpstore_in_mode_srcb_takes_the_format_dest_holds(dest_format, stored):
    """In a Float32 Dest 1 + 2**-20 survives. A Float16_b Dest keeps the top 16
    bits."""
    dst, vu = _vector_unit()
    dst.write_values(torch.zeros(16), dest_format)
    vu.lreg[1] = 1.0 + 2**-20
    vu.sfpstore(1, Mod0.SRCB, torch.tensor([0]))
    assert dst.read_values(dest_format, 16)[0].item() == stored


def test_sfpstore_leaves_its_format_for_a_later_srcb_load():
    dst, vu = _vector_unit()
    dst.write_values(torch.zeros(16), DataFormat.Float32)
    vu.lreg[0] = 5
    vu.sfpstore(0, Mod0.INT8, torch.tensor([0]))
    assert dst.format == DataFormat.Int8
    vu.sfpload(1, Mod0.SRCB, torch.tensor([0]))
    assert _lane0(vu, 1) == 5


@pytest.mark.parametrize(
    "value, mode, expected",
    [
        (0.5, StochRndMod1.FP32_TO_UINT16, 0),
        (3.5, StochRndMod1.FP32_TO_UINT16, 4),
        (2.503, StochRndMod1.FP32_TO_UINT16, 3),
        (65535.5, StochRndMod1.FP32_TO_UINT16, 65535),
        (float("inf"), StochRndMod1.FP32_TO_UINT16, 65535),
        (float("nan"), StochRndMod1.FP32_TO_UINT16, 0),
        (-200.0, StochRndMod1.FP32_TO_INT8, -127),
        (-2.5, StochRndMod1.FP32_TO_INT16, -2),
        (-7.0, StochRndMod1.FP32_TO_UINT8, 7),
    ],
)
def test_sfpstochrnd_float_to_int_rounds_to_nearest_even_and_saturates(
    value, mode, expected
):
    """Int8 stops at -127, as the register is sign-magnitude. An unsigned
    result drops the sign, which is why the kernel takes a ReLU first."""
    _, vu = _vector_unit()
    vu.lreg[0] = value
    vu.sfpstochrnd(RoundingMode.NEAREST, 0, 9, 0, 1, mode)
    assert _lane0(vu, 1) == expected


def test_sfpstochrnd_to_fp16b_rounds_ties_to_even():
    """257 and 259 are bf16 ties, which go to 256 and 260."""
    _, vu = _vector_unit(passes=2)
    vu.lreg[0][0] = 257.0
    vu.lreg[0][1] = 259.0
    vu.sfpstochrnd(RoundingMode.NEAREST, 0, 9, 0, 0, StochRndMod1.FP32_TO_FP16B)
    assert vu.lreg[0][:, 0].tolist() == [256.0, 260.0]


@pytest.mark.parametrize(
    "value, mode, expected",
    [
        (2**24 + 1, CastMod1.SM32_TO_FP32_RNE, 2.0**24),
        (2**24 + 3, CastMod1.SM32_TO_FP32_RNE, 2.0**24 + 4),
        (-5, CastMod1.SM32_TO_FP32_RNE, -5.0),
        (-5, CastMod1.SM32_TO_INT32, -5),
        (-(2**31), CastMod1.INT32_TO_SM32, -(2**31 - 1)),
        (32767.5, CastMod1.FP32_TO_SM32_RNE, 32768),
        (-1.0e10, CastMod1.FP32_TO_SM32_RNE, -(2**31 - 1)),
        (float("nan"), CastMod1.FP32_TO_SM32_RNE, 2**31 - 1),
    ],
)
def test_sfpcast_converts_as_quasar_does(value, mode, expected):
    _, vu = _vector_unit()
    vu.lreg[0] = value
    vu.sfpcast(0, 1, mode)
    assert _lane0(vu, 1) == expected


def _sfpmad(a, b, c, mod1=0):
    """LReg[3] after SFPMAD of `a`, `b` and `c`."""
    _, vu = _vector_unit()
    for vd, value in enumerate((a, b, c)):
        vu.lreg[vd] = value
    vu.sfpmad(0, 1, 2, 3, MadMod1(mod1))
    return vu.lreg[3][0, 0]


def test_sfpmul_rounds_the_product_to_nearest_even():
    """(1 + 2**-12)**2 is 1 + 2**-11 + 2**-24, half an ulp, a tie that goes
    to even. (1 + 3 * 2**-13)(1 + 5 * 2**-13) is 1 + 2**-10 and 1.875 ulps,
    which goes up to 2."""
    assert _sfpmad(1 + 2**-12, 1 + 2**-12, 0.0) == 1 + 2**-11
    assert _sfpmad(1 + 3 * 2**-13, 1 + 5 * 2**-13, 0.0) == 1 + 2**-10 + 2 * 2**-23


@pytest.mark.parametrize(
    "a, b, c, expected",
    [
        # A denormal input is zero.
        (1e-40, 2.0**100, 0.0, 0.0),
        # A result below the normal range is a zero of its sign.
        (-(2.0**-63), 2.0**-63.5, 0.0, -0.0),
        (2.0**-70, 2.0**-70, 0.0, 0.0),
        # An overflow is infinite, and plus the opposite infinity it is NaN.
        (2.0**100, 2.0**100, 0.0, float("inf")),
        (2.0**100, 2.0**100, float("-inf"), float("nan")),
        (float("inf"), 0.0, 1.0, float("nan")),
    ],
)
def test_sfpmad_edge_cases(a, b, c, expected):
    result = _sfpmad(a, b, c)
    expected = torch.tensor(expected, dtype=torch.float64)
    assert torch.equal(result.isnan(), expected.isnan())
    if not expected.isnan():
        assert result == expected and torch.signbit(result) == torch.signbit(expected)


def test_sfpmad_negates_its_operands():
    assert _sfpmad(2.0, 3.0, 1.0, MadMod1.NEGATE_VA) == -5.0
    assert _sfpmad(2.0, 3.0, 1.0, MadMod1.NEGATE_VC) == 5.0


def test_sfpabs_saturates_the_most_negative_integer():
    _, vu = _vector_unit()
    vu.lreg[0] = -(2**31)
    vu.sfpabs(0, 1, AbsMod1.INT)
    vu.sfpabs(0, 2, AbsMod1.FLOAT)
    assert _lane0(vu, 1) == 2**31 - 1
    assert _lane0(vu, 2) == 2**31


def test_lanes_follow_their_flags_once_enabled():
    """The kernel's v_if(value < 0) { value = 0 }: SFPGT sets the flags, the
    SFPMOV writes only flagged lanes, and SFPENCC sets every flag again."""
    _, vu = _vector_unit()
    vu.sfpencc(3, EnccMod1.EI | EnccMod1.RI)
    vu.lreg[0] = torch.where(torch.arange(32) % 2 == 0, -3.0, 4.0)
    vu.sfpgt(0, 9, GtMod1.SET_CC)
    vu.sfpmov(9, 0, 0)
    vu.sfpencc(3, EnccMod1.EI | EnccMod1.RI)
    assert vu.lreg[0][0, :4].tolist() == [0, 4, 0, 4]
    assert bool(vu.lane_enabled().all())


def test_sfpadd_adds_its_vb_and_vc():
    """SFPADD is SFPMAD with VA 10, which holds 1.0."""
    _, vu = _vector_unit()
    vu.lreg[0] = 1.5
    vu.lreg[1] = 2.0**-24
    vu.sfpadd(10, 0, 1, 2, MadMod1(0))
    assert _lane0(vu, 2) == 1.5


def test_sfpaddi_and_sfpmuli_take_a_bf16_immediate():
    """0x4000 is 2.0 and 0xBE80 is -0.25. A product of zero keeps its sign."""
    _, vu = _vector_unit()
    vu.lreg[0] = 1.5
    vu.sfpaddi(0x4000, 0)
    assert _lane0(vu) == 3.5
    vu.sfpmuli(0xBE80, 0)
    assert _lane0(vu) == -0.875
    vu.lreg[1] = -0.5
    vu.sfpmuli(0x0000, 1)
    assert torch.signbit(vu.lreg[1][0, 0])


@pytest.mark.parametrize(
    "imm12, mod1, expected",
    [
        (0, SetccMod1.LREG_NE0, [False, True, True, True]),
        (0x800, SetccMod1.LREG_NE0, [False, False, True, True]),
        (0, SetccMod1.LREG_EQ0, [True, False, False, False]),
        (0, SetccMod1.LREG_LT0, [False, True, True, False]),
        (0, SetccMod1.LREG_GTE0, [True, False, False, True]),
        (1, SetccMod1.IMM_BIT0, [True, True, True, True]),
        (0, SetccMod1.CLEAR, [False, False, False, False]),
    ],
)
def test_sfpsetcc_compares_the_32_bit_word_with_zero(imm12, mod1, expected):
    """0.0, -0.0, -2**31 and 3. The word of -0.0 is not zero unless bit 11 of
    the immediate says so, and its sign bit is set."""
    _, vu = _vector_unit(passes=4)
    vu.sfpencc(3, EnccMod1.EI | EnccMod1.RI)
    vu.lreg[0] = torch.tensor([0.0, -0.0, -(2.0**31), 3.0]).reshape(4, 1)
    vu.sfpsetcc(imm12, 0, mod1)
    assert vu.lane_flags[:, 0].tolist() == expected


def test_sfpsetcc_clears_the_flags_of_lanes_that_ignore_them():
    _, vu = _vector_unit()
    vu.lreg[0] = 3.0
    vu.sfpsetcc(0, 0, SetccMod1.LREG_NE0)
    assert not vu.lane_flags.any()


def test_dst_reads_and_writes_a_tile_at_a_row():
    dst = QUASAR.sfpu_dst()
    tile = torch.arange(64, dtype=torch.float32)
    dst.write_values(tile, DataFormat.Float32, row=8)
    assert not dst.values[:8].any()
    assert torch.equal(dst.read_values(DataFormat.Float32, 64, row=8), tile)


@pytest.mark.parametrize(
    "c, d, mod1, expected, flag",
    [
        (5, 7, IaddMod1.CC_NONE, 12, False),
        (2**31 - 1, 1, IaddMod1.CC_NONE, -(2**31), False),
        (-(2**31), -1, 0, 2**31 - 1, False),
        (5, 7, IaddMod1.ARG_2SCOMP_LREG_DST, -2, True),
        (5, 0xFFF, IaddMod1.ARG_IMM | IaddMod1.CC_GTE0, 4, True),
    ],
)
def test_sfpiadd_wraps_and_sets_flags_on_sign(c, d, mod1, expected, flag):
    """The sum wraps as a 32-bit integer, and the flags follow its sign
    unless CC_NONE leaves them clear, as reset left them. An immediate is
    signed: 0xFFF is -1."""
    _, vu = _vector_unit()
    vu.lreg[0] = c
    vu.lreg[1] = d
    vu.sfpiadd(d, 0, 1, mod1)
    assert _lane0(vu, 1) == expected
    assert bool(vu.lane_flags[0, 0]) == flag


@pytest.mark.parametrize(
    "op, d, c, expected",
    [
        (VectorUnit.sfpand, 0b1100, 0b1010, 0b1000),
        (VectorUnit.sfpor, 0b1100, 0b1010, 0b1110),
        (VectorUnit.sfpxor, 0b1100, 0b1010, 0b0110),
        (VectorUnit.sfpand, -1, -(2**31), -(2**31)),
        (VectorUnit.sfpxor, -(2**31), -1, 2**31 - 1),
    ],
    ids=["and", "or", "xor", "and_sign", "xor_sign"],
)
def test_bitwise_ops_act_on_the_twos_complement_word(op, d, c, expected):
    """LReg[VD] op= LReg[VC], on the words, so -1 is all ones."""
    _, vu = _vector_unit()
    vu.lreg[0] = d
    vu.lreg[1] = c
    op(vu, 1, 0)
    assert _lane0(vu) == expected


@pytest.mark.parametrize(
    "value, amount, mod1, expected",
    [
        (3, 4, ShftMod1(0), 48),
        (1, 31, ShftMod1(0), -(2**31)),
        (1, 32, ShftMod1(0), 0),
        (-8, -1, ShftMod1(0), 2**31 - 4),
        (-8, -1, ShftMod1.ARITHMETIC, -4),
        (-8, -33, ShftMod1.ARITHMETIC, -1),
        (8, -33, ShftMod1.ARITHMETIC, 0),
        (-8, -32, ShftMod1(0), 0),
    ],
)
def test_sfpshft_shifts_the_word_by_lreg_vc(value, amount, mod1, expected):
    """A positive amount shifts left and a negative one right. 32 places or
    more leave 0, or -1 for an arithmetic shift of a negative."""
    _, vu = _vector_unit()
    vu.lreg[0] = value
    vu.lreg[1] = amount
    vu.sfpshft(0, 1, 0, mod1)
    assert _lane0(vu) == expected


def test_sfpshft_takes_a_signed_immediate():
    """0xFFE is -2, a right shift by two places."""
    _, vu = _vector_unit()
    vu.lreg[0] = 64
    vu.sfpshft(0xFFE, 0, 0, ShftMod1.ARG_IMM)
    assert _lane0(vu) == 16


@pytest.mark.parametrize(
    "c, d, after_c, after_d",
    [
        (1.0, 3.0, 3.0, 1.0),
        (3.0, 1.0, 3.0, 1.0),
        (float("nan"), 1.0, None, 1.0),
        (1.0, float("nan"), 1.0, None),
        (-0.0, 0.0, -0.0, 0.0),
        (-5, 4, 4, -5),
    ],
    ids=["swaps", "stays", "nan_c", "nan_d", "zeros_equal", "int"],
)
def test_sfpswap_min_max_leaves_the_larger_in_vc(c, d, after_c, after_d):
    """A NaN is unordered, so it never moves, and -0 equals +0."""
    _, vu = _vector_unit()
    vu.lreg[0] = c
    vu.lreg[1] = d
    vu.sfpswap(1, 0, 1, SwapMod1.VEC_MIN_MAX)
    for vd, expected in ((0, after_c), (1, after_d)):
        out = _lane0(vu, vd)
        if expected is None:
            assert math.isnan(out)
        else:
            assert out == expected and math.copysign(1, out) == math.copysign(
                1, expected
            )


def test_sfpswap_swap_is_unconditional():
    _, vu = _vector_unit()
    vu.lreg[0] = 1.0
    vu.lreg[1] = 3.0
    vu.sfpswap(0, 0, 1, SwapMod1.SWAP)
    assert (_lane0(vu, 0), _lane0(vu, 1)) == (3.0, 1.0)


def _track_indices(vu):
    """init_max_pool_with_indices: ENABLE_DEST_INDEX set from LReg[0]."""
    vu.sfploadi(0, int(LaneConfig.ENABLE_DEST_INDEX))
    vu.sfpconfig(0, 15, ConfigMod1(0))


@pytest.mark.parametrize(
    "c, d, after", [(1.0, 3.0, (3.0, 1.0, 11, 10)), (3.0, 3.0, (3.0, 3.0, 10, 11))]
)
def test_sfpswap_with_dest_index_moves_the_index_with_its_value(c, d, after):
    """LReg[4] and LReg[5] follow LReg[0] and LReg[1], and a tie moves
    neither."""
    _, vu = _vector_unit()
    _track_indices(vu)
    vu.lreg[0], vu.lreg[1], vu.lreg[4], vu.lreg[5] = c, d, 10, 11
    vu.sfpswap(1, 0, 1, SwapMod1.VEC_MIN_MAX)
    assert tuple(_lane0(vu, vd) for vd in (0, 1, 4, 5)) == after


def test_sfpswap_with_dest_index_writes_no_value_past_lreg_3():
    """VC = LReg[4] swaps only the index registers, LReg[4] and LReg[5]."""
    _, vu = _vector_unit()
    _track_indices(vu)
    vu.lreg[1], vu.lreg[4], vu.lreg[5] = 3.0, 1.0, 11
    vu.sfpswap(1, 4, 1, SwapMod1.VEC_MIN_MAX)
    assert tuple(_lane0(vu, vd) for vd in (1, 4, 5)) == (1.0, 11, 1.0)


def test_sfpconfig_refuses_an_unmodelled_lane_config_field():
    _, vu = _vector_unit()
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not modelled"
    ):
        vu.sfpconfig(8, 15, ConfigMod1.IMM16_IS_VALUE)


def test_sfptransp_trades_row_i_of_register_j_with_row_j_of_register_i():
    """In both halves of the eight registers, column by column."""
    _, vu = _vector_unit()
    lane = torch.arange(32, dtype=torch.float64)
    for reg in range(8):
        vu.lreg[reg] = reg * 100 + lane
    vu.sfptransp()
    for reg in range(8):
        base, i = divmod(reg, 4)
        for j in range(4):
            for column in (0, 7):
                expected = (4 * base + j) * 100 + i * 8 + column
                assert vu.lreg[reg][0, j * 8 + column].item() == expected


def test_sfpshft2_rotates_each_row_of_8_lanes_right():
    _, vu = _vector_unit()
    vu.lreg[0] = torch.arange(32, dtype=torch.float64)
    vu.sfpshft2(0, 0, 1, Shft2Mod1.SUBVEC_SHFLROR1)
    out = vu.lreg[1][0].tolist()
    assert out[:8] == [7, 0, 1, 2, 3, 4, 5, 6]
    assert out[8:16] == [15, 8, 9, 10, 11, 12, 13, 14]


_INF = float("inf")


@pytest.mark.parametrize(
    "mod1, value, expected",
    [
        (NonlinearMod1.RELU, -3.0, 0.0),
        (NonlinearMod1.RELU, 3.0, 3.0),
        (NonlinearMod1.RECIP, 4.0, 0.25),
        (NonlinearMod1.RECIP, -0.0, -_INF),
        (NonlinearMod1.RECIP, 2.0**-130, _INF),
        (NonlinearMod1.RECIP, -_INF, -0.0),
        (NonlinearMod1.RECIP, 2.0**126, 0.0),
        (NonlinearMod1.EXP, 0.0, 1.0),
        (NonlinearMod1.EXP, 2.0**-11, 1.0),
        (NonlinearMod1.EXP, 128.0, _INF),
        (NonlinearMod1.EXP, -128.0, 0.0),
        (NonlinearMod1.EXP, -100.0, 0.0),
        (NonlinearMod1.EXP, -_INF, 0.0),
    ],
)
def test_sfpnonlinear_edges(mod1, value, expected):
    """The ranges where the estimators give a fixed result, and a result below
    the normal range, which is zero."""
    _, vu = _vector_unit()
    vu.lreg[0] = value
    vu.sfpnonlinear(0, 1, mod1)
    out = _lane0(vu, 1)
    assert out == expected and math.copysign(1, out) == math.copysign(1, expected)


@pytest.mark.parametrize("mod1", [NonlinearMod1.RECIP, NonlinearMod1.EXP])
def test_sfpnonlinear_takes_the_estimate_as_exact(mod1):
    """In range, the reciprocal and the exponential are rounded once to fp32.
    A NaN passes."""
    _, vu = _vector_unit()
    vu.lreg[0] = 3.0
    vu.lreg[0][0, 1] = float("nan")
    vu.sfpnonlinear(0, 1, mod1)
    exact = 1 / 3 if mod1 == NonlinearMod1.RECIP else math.exp(3.0)
    assert _lane0(vu, 1) == torch.tensor(exact, dtype=torch.float32).item()
    assert math.isnan(vu.lreg[1][0, 1].item())


def _srcs_unit(srcs_format, slices=2):
    """A reset Vector Unit with one pass per bank of a SrcS of `slices`."""
    srcs = QUASAR.sfpu_srcs(slices, srcs_format)
    return srcs, QUASAR.sfpu_vector_unit(QUASAR.sfpu_dst(), slices, srcs)


def test_srcs_reads_back_each_slice_from_its_bank():
    """A tile goes in slice by slice, one bank each, at the rows asked."""
    srcs = QUASAR.sfpu_srcs(2, DataFormat.Float16_b)
    tile = torch.arange(256, dtype=torch.bfloat16)
    srcs.write_values(tile, 8, 8)
    assert srcs.values[1, 8, 0].item() == 128
    assert torch.equal(srcs.read_values(8, 8), tile)


def test_sfpload_from_srcs_reads_each_pass_from_its_bank():
    srcs, vu = _srcs_unit(DataFormat.Float32)
    srcs.values[:, 4] = torch.tensor([[1.0], [2.0]])
    vu.sfpload(0, Mod0.FP32, torch.tensor([4, 4]), SfpuReg.SRCS)
    assert vu.lreg[0][:, 0].tolist() == [1.0, 2.0]


def test_sfpstore_to_srcs_keeps_the_store_rule():
    srcs, vu = _srcs_unit(DataFormat.Float16_b)
    vu.lreg[0] = 1.0 + 2**-7 + 2**-8
    vu.sfpstore(0, Mod0.BF16, torch.tensor([16, 16]), SfpuReg.SRCS)
    assert srcs.values[1, 16, 0].item() == 1.0 + 2**-7


@pytest.mark.parametrize(
    "srcs_format, mode, addr, match",
    [
        (DataFormat.Float32, Mod0.FP32, 12, "past SrcS row 11"),
        (DataFormat.Float16_b, Mod0.BF16, 24, "past SrcS row 23"),
        (DataFormat.Float32, Mod0.INT32, 0, "from a SrcS holding"),
    ],
)
def test_srcs_refuses_rows_and_formats_it_does_not_hold(srcs_format, mode, addr, match):
    """A 32-bit SrcS holds 12 rows, and a load reads the format it holds."""
    _, vu = _srcs_unit(srcs_format)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match=match
    ):  # allow-pytest.raises: host-only test
        vu.sfpload(0, mode, torch.tensor([addr, addr]), SfpuReg.SRCS)


def test_sfpu_rounding_with_the_prng_is_refused():
    _, vu = _vector_unit()
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="PRNG"
    ):  # allow-pytest.raises: host-only test
        vu.sfpstochrnd(RoundingMode.STOCH, 0, 9, 0, 0, StochRndMod1.FP32_TO_INT8)


@pytest.mark.parametrize("blocks", [WORMHOLE, BLACKHOLE], ids=_arch_id)
def test_only_quasar_models_the_sfpu(blocks):
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="SFPU is not modelled"
    ):  # allow-pytest.raises: host-only test
        blocks.sfpu_dst()
