# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Per-operand geometry of ``StimuliConfig`` (tiny tile matmul with operands of different formats and face counts) and block float
packing of partial faces. Host-only: no toolchain, no device."""

from __future__ import annotations

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.pack import pack_bfp4_b, pack_bfp8_b, pack_bfp16
from helpers.stimuli_config import StimuliConfig
from helpers.unpack import unpack_bfp4_b, unpack_bfp8_b


def _cfg(**kw):
    return StimuliConfig(
        None,
        DataFormat.Bfp8_b,
        None,
        DataFormat.Bfp4_b,
        DataFormat.Float16_b,
        tile_count_A=2,
        tile_count_B=3,
        **kw,
    )


def test_default_geometry_is_unchanged():
    cfg = _cfg()
    assert not cfg.per_operand_geometry
    assert cfg.operand_unpack_words is None
    assert (cfg.num_faces_A, cfg.num_faces_B, cfg.face_r_dim_A, cfg.face_r_dim_B) == (
        4,
        4,
        16,
        16,
    )
    assert cfg.tile_size_A_bytes == 1088 and cfg.tile_size_B_bytes == 576


def test_per_operand_tile_sizes_and_unpacker_words():
    cfg = _cfg(
        num_faces_A=2,
        face_r_dim_A=8,
        tile_dimensions_A=[8, 32],
        num_faces_B=2,
        tile_dimensions_B=[32, 16],
    )
    assert cfg.per_operand_geometry
    # Bfp8_b 8x32: 16 exponents + 256 mantissas; Bfp4_b 32x16: 32 exponents + 256 mantissa bytes
    assert cfg.tile_size_A_bytes == 16 + 256
    assert cfg.tile_size_B_bytes == 32 + 256
    assert cfg.operand_unpack_words == (
        cfg.tile_size_B_bytes // 16,
        cfg.tile_size_A_bytes // 16,
    )
    assert cfg.buf_b_addr == cfg.buf_a_addr + 2 * cfg.tile_size_A_bytes
    assert cfg.buf_res_addr == cfg.buf_b_addr + 3 * cfg.tile_size_B_bytes


@pytest.mark.parametrize(
    "pack,unpack,sizes",
    [(pack_bfp8_b, unpack_bfp8_b, 1), (pack_bfp4_b, unpack_bfp4_b, 0.5)],
)
@pytest.mark.parametrize(
    "num_faces,face_r_dim", [(1, 16), (2, 16), (2, 8), (2, 4), (2, 2), (2, 1), (1, 4)]
)
def test_partial_face_block_float_roundtrip(pack, unpack, sizes, num_faces, face_r_dim):
    torch.manual_seed(7)
    tile = torch.rand(1024, dtype=torch.bfloat16)
    n = num_faces * face_r_dim * 16
    packed = pack(tile, num_faces=num_faces, face_r_dim=face_r_dim)
    assert len(packed) == max(n // 16, 16) + int(n * sizes)
    got = unpack(bytes(packed), num_faces=num_faces, face_r_dim=face_r_dim)
    # the blocks are rows of 16, so a partial tile equals the head of the full tile's roundtrip
    ref = unpack(bytes(pack(tile)))[:n]
    assert torch.equal(got[:n], ref)


@pytest.mark.parametrize(
    "fmt,pack", [(DataFormat.Bfp8_b, pack_bfp8_b), (DataFormat.Bfp4_b, pack_bfp4_b)]
)
@pytest.mark.parametrize(
    "num_faces,face_r_dim", [(2, 16), (2, 8), (2, 1), (1, 4), (1, 16)]
)
def test_unpack_res_tiles_partial_block_float(fmt, pack, num_faces, face_r_dim):
    """Result tiles of a partial block float output sit at the full tile stride; each reads back its exponents, padding and mantissas."""
    from helpers.llk_params import format_tile_sizes
    from helpers.unpack import unpack_res_tiles

    torch.manual_seed(3)
    n = num_faces * face_r_dim * 16
    stride = format_tile_sizes[fmt]
    tiles = [torch.rand(1024, dtype=torch.bfloat16) for _ in range(3)]
    raw = bytearray(3 * stride)
    for i, t in enumerate(tiles):
        p = bytes(pack(t, num_faces=num_faces, face_r_dim=face_r_dim))
        raw[i * stride : i * stride + len(p)] = p
    got = unpack_res_tiles(bytes(raw), fmt, 3, False, num_faces, face_r_dim)
    assert len(got) == 3 * n
    for i, t in enumerate(tiles):
        ref = (unpack_bfp8_b if fmt == DataFormat.Bfp8_b else unpack_bfp4_b)(
            bytes(pack(t))
        )[:n]
        assert torch.equal(torch.as_tensor(got[i * n : (i + 1) * n]), ref)


def test_lone_tile_dimensions_derive_faces_and_rows():
    cfg = _cfg(tile_dimensions_A=[8, 32], tile_dimensions_B=[32, 16])
    assert cfg.per_operand_geometry
    assert (cfg.num_faces_A, cfg.face_r_dim_A) == (2, 8)
    assert (cfg.num_faces_B, cfg.face_r_dim_B) == (2, 16)
    assert cfg.tile_size_A_bytes == 16 + 256
    assert cfg.tile_size_B_bytes == 32 + 256


def test_result_geometry_sizes_the_res_tile():
    from helpers.tile_constants import calculate_tile_size_bytes

    cfg = _cfg(num_faces_res=2, face_r_dim_res=8, tile_dimensions_res=[8, 32])
    assert cfg._geometry("Res") == (2, 8, [8, 32])
    assert cfg._geometry("A") == (4, 16, [32, 32])
    from helpers.llk_params import format_tile_sizes

    res_bytes = calculate_tile_size_bytes(
        DataFormat.Float16_b, [8, 32], format_tile_sizes
    )
    assert res_bytes == 8 * 32 * 2
    assert cfg.buf_res_tile_size == res_bytes
    assert cfg._operand_tile_stride_bytes("Res", DataFormat.Float16_b) == res_bytes


def test_str_shows_the_per_operand_fields_only_with_a_per_operand_geometry():
    assert "num_faces_A" not in str(_cfg())
    shown = str(_cfg(num_faces_A=2, face_r_dim_A=8, tile_dimensions_A=[8, 32]))
    assert "num_faces_A: 2" in shown and "tile_dimensions_res: [32, 32]" in shown


@pytest.mark.parametrize("pack", ["pack_bfp8", "pack_bfp4", "pack_bfp2"])
def test_partial_face_a_exponent_tiles_are_packed_at_their_geometry(pack, monkeypatch):
    import helpers.pack as pack_module
    import helpers.stimuli_config as stimuli_config

    written = []
    monkeypatch.setattr(
        stimuli_config, "write_to_device", lambda loc, addr, data: written.append(data)
    )
    pack_function = getattr(pack_module, pack)
    tiles = torch.rand(2048, dtype=torch.float16)
    StimuliConfig.write_matrix(tiles, 2, pack_function, 0x1000, 1088, 1, 4)
    expected = [
        bytes(pack_function(tiles[i * 1024 : i * 1024 + 64], num_faces=1, face_r_dim=4))
        for i in range(2)
    ]
    assert [bytes(data) for data in written] == expected


@pytest.mark.parametrize(
    "fmt,pack,mantissa_bytes",
    [(DataFormat.Bfp4, "pack_bfp4", 2), (DataFormat.Bfp2, "pack_bfp2", 4)],
)
def test_unpack_res_tiles_partial_a_exponent_block_float(fmt, pack, mantissa_bytes):
    import helpers.pack as pack_module
    from helpers.llk_params import format_tile_sizes
    from helpers.unpack import unpack_bfp2, unpack_bfp4, unpack_res_tiles

    torch.manual_seed(5)
    num_faces, face_r_dim = 1, 4
    n = num_faces * face_r_dim * 16
    stride = format_tile_sizes[fmt]
    packed = bytes(
        getattr(pack_module, pack)(
            torch.rand(1024, dtype=torch.float16),
            num_faces=num_faces,
            face_r_dim=face_r_dim,
        )
    )
    assert len(packed) == 16 + n // mantissa_bytes
    raw = bytearray(2 * stride)
    raw[: len(packed)] = packed
    raw[stride : stride + len(packed)] = packed
    got = unpack_res_tiles(bytes(raw), fmt, 2, False, num_faces, face_r_dim)
    ref = (unpack_bfp4 if fmt == DataFormat.Bfp4 else unpack_bfp2)(
        packed, num_faces=num_faces, face_r_dim=face_r_dim
    )
    assert torch.equal(torch.as_tensor(got[:n]), ref)
    assert torch.equal(torch.as_tensor(got[n:]), ref)


@pytest.mark.parametrize("fmt", [DataFormat.Bfp4, DataFormat.Bfp2])
def test_unpack_res_tiles_sfpu_reads_dense_float16(fmt, monkeypatch):
    import helpers.unpack as unpack_module

    seen = []
    monkeypatch.setattr(
        unpack_module, "unpack_fp16", lambda data: seen.append(len(data)) or [0.0]
    )
    unpack_module.unpack_res_tiles(bytes(4096), fmt, 1, True, 4, 16)
    assert len(seen) == 1


@pytest.mark.parametrize(
    "fmt",
    [DataFormat.UInt4, DataFormat.UInt8, DataFormat.UInt16, DataFormat.UInt32],
)
def test_unsigned_matmul_stimuli_are_not_negative(fmt):
    from helpers.stimuli_generator.utils import generate_face_matmul_data

    torch.manual_seed(1)
    data = generate_face_matmul_data(4, fmt, [64, 64])
    assert int(data.min()) >= 0


@pytest.mark.parametrize("fmt", [DataFormat.Bfp4, DataFormat.Bfp2])
def test_a_exponent_sub_byte_output_from_a_32_bit_dest_packs_through_bfp8(fmt):
    from helpers.chip_architecture import ChipArchitecture
    from helpers.data_format_inference import infer_pack_in
    from helpers.llk_params import DestAccumulation

    def infer(acc, from_output):
        return infer_pack_in(
            input_format=DataFormat.Float16,
            output_format=fmt,
            unpack_out=DataFormat.Float16,
            is_fp32_dest_acc_en=acc,
            chip_arch=ChipArchitecture.BLACKHOLE,
            pack_src_from_output=from_output,
        )

    assert infer(DestAccumulation.Yes, True) == DataFormat.Bfp8
    assert infer(DestAccumulation.Yes, False) == DataFormat.Float32
    assert infer(DestAccumulation.No, True) == DataFormat.Float16


def test_llk_accepts_sees_the_low_nibble_of_the_formats():
    from helpers.pack_conversion_space import llk_accepts

    F = DataFormat
    accepted = [
        (F.Float32, F.UInt32),
        (F.Float16_b, F.UInt8),
        (F.Float16, F.UInt8),
        (F.Int32, F.UInt32),
        (F.UInt32, F.Float32),
        (F.UInt32, F.Int8),
        (F.Fp8_e4m3, F.Float16),
    ]
    assert all(llk_accepts(src, out) for src, out in accepted)
    assert not llk_accepts(F.UInt8, F.Float16_b)
    assert not llk_accepts(F.Float16_b, F.UInt32)


def test_pack_rmw_dest_setting_is_part_of_the_variant_repr(monkeypatch):
    from helpers.test_variant_parameters import PACK_RMW_DEST

    monkeypatch.setenv("LLK_PACK_RMW", "1")
    on = PACK_RMW_DEST()
    on_repr, on_cpp = repr(on), on.convert_to_cpp()
    monkeypatch.setenv("LLK_PACK_RMW", "0")
    off = PACK_RMW_DEST()
    assert on_repr == "PACK_RMW_DEST(rmw=True)" and on_repr != repr(off)
    assert on_cpp == "#define PACK_RMW_DEST" and off.convert_to_cpp() == ""


def test_bfp8a_exponent_zero_elements_flush_to_zero():
    """An fp16 element with exponent 0 has no hidden bit: the packer writes 0 for it and the golden returns 0."""
    from helpers.bfp_format_utils import bfp8a_to_float16
    from helpers.pack import float_to_bfp8a_block

    tiny = 2.0**-9
    block = [0.0] + [tiny] * 15
    exponent, mantissas = float_to_bfp8a_block(block)
    assert exponent == 6 and mantissas[0] == 0 and all(m != 0 for m in mantissas[1:])
    out = bfp8a_to_float16(torch.tensor(block, dtype=torch.float16))
    assert out[0].item() == 0.0 and out[1].item() == tiny
    assert float_to_bfp8a_block([0.0] * 16) == (0, [0] * 16)
    assert bfp8a_to_float16(torch.zeros(16, dtype=torch.float16)).eq(0).all()


# Blocks of 16 Float16 values (as bit patterns) and the values a Blackhole card packer wrote for them in Bfp8, Bfp4 and Bfp2 (A exponent),
# read back from the result tile on a Blackhole card, Float16 input at a 16 bit DEST through test_pack's pack kernel (sources/pack_test.cpp),
# every block of a tile alike, all rows and both halves of a row equal. The harness golden (helpers/bfp_format_utils.py) must give exactly
# these values: it rounds to nearest, ties away from zero, aligned to the shared exponent, and saturates at 127, as the packer does.
# fmt: off
CARD_A_EXPONENT_BLOCKS = {
    # elements one half step above a 7 bit mantissa (to nearest, ties away from zero: 1 + 8/1024 becomes 65/64, not the 1.0 truncation or ties to even give), both signs
    "tie": (
        [0x3c08, 0xbc08, 0x3c00, 0x3c18, 0xbc18, 0x3c28, 0x3d08, 0x3e08, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00],
        {
            "bfp8": [1.015625, -1.015625, 1.0, 1.03125, -1.03125, 1.046875, 1.265625, 1.515625, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp4": [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.25, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp2": [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        },
    ),
    # elements whose rounded 7 bit mantissa would be 128 saturate at 127 (1.984375, not 2.0)
    "saturation": (
        [0x3fff, 0xbfff, 0x3ff8, 0x3ff7, 0xbff8, 0x3ff0, 0x3fef, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00],
        {
            "bfp8": [1.984375, -1.984375, 1.984375, 1.984375, -1.984375, 1.984375, 1.984375, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp4": [1.75, -1.75, 1.75, 1.75, -1.75, 1.75, 1.75, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp2": [1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        },
    ),
    # elements of lower exponents whose rounding carries into the next power of two (0.2498 becomes 0.25, not 0.2344)
    "carry": (
        [0x3c00, 0x33ff, 0xb3ff, 0x37ff, 0x3bff, 0x2fff, 0x2bff, 0x33f0, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00],
        {
            "bfp8": [1.0, 0.25, -0.25, 0.5, 1.0, 0.125, 0.0625, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp4": [1.0, 0.25, -0.25, 0.5, 1.0, 0.0, 0.0, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp2": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        },
    ),
    # ties, saturation, carries and elements that flush to 0 in one block
    "mixed": (
        [0x3bff, 0x3c08, 0xbfff, 0x33ff, 0x3601, 0x2555, 0xfff, 0x155, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00],
        {
            "bfp8": [1.0, 1.015625, -1.984375, 0.25, 0.375, 0.015625, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp4": [1.0, 1.0, -1.75, 0.25, 0.25, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "bfp2": [1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        },
    ),
}
# fmt: on


@pytest.mark.parametrize("fmt", ["bfp8", "bfp4", "bfp2"])
@pytest.mark.parametrize("case", list(CARD_A_EXPONENT_BLOCKS))
def test_a_exponent_golden_gives_the_blocks_the_card_packer_wrote(case, fmt):
    from helpers.bfp_format_utils import (
        bfp2a_to_float16,
        bfp4a_to_float16,
        bfp8a_to_float16,
    )

    bits, expected = CARD_A_EXPONENT_BLOCKS[case]
    golden = {
        "bfp8": bfp8a_to_float16,
        "bfp4": bfp4a_to_float16,
        "bfp2": bfp2a_to_float16,
    }[fmt]
    block = torch.tensor(bits, dtype=torch.int32).to(torch.int16).view(torch.float16)
    assert golden(block).to(torch.float32).tolist() == expected[fmt]


def _res_cfg(**kw):
    return StimuliConfig(
        None,
        DataFormat.Float16_b,
        None,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        tile_count_A=1,
        tile_count_B=1,
        tile_count_res=2,
        **kw,
    )


def _collect_res(cfg, image, monkeypatch):
    """collect_results() of cfg with the device replaced by `image` (the bytes at buf_res_addr); returns (values, [(addr, num_bytes)] reads)."""
    import helpers.stimuli_config as stimuli_config_module

    reads = []

    def fake_read(location, addr, num_bytes):
        reads.append((addr, num_bytes))
        return image[addr - cfg.buf_res_addr :][:num_bytes]

    monkeypatch.setattr(stimuli_config_module, "read_from_device", fake_read)
    return torch.as_tensor(cfg.collect_results()), reads


def test_reduced_result_slot_is_decoded_at_its_own_stride(monkeypatch):
    """A result tile of a reduced tile_dimensions_res (default non dense layout) sits one reduced slot after the other in L1 and is decoded at that stride."""
    cfg = _res_cfg(tile_dimensions_res=[16, 16])
    assert cfg.buf_res_tile_size == 16 * 16 * 2
    tiles = [(torch.arange(256) % 64 + 64 * i).to(torch.bfloat16) for i in range(2)]
    image = b"".join(bytes(pack_bfp16(t)) for t in tiles)
    got, reads = _collect_res(cfg, image, monkeypatch)
    assert reads == [(cfg.buf_res_addr, 2 * 16 * 16 * 2)]
    assert torch.equal(got, torch.cat(tiles))


def test_full_result_slot_keeps_the_legacy_stride(monkeypatch):
    """Without a reduced result geometry the tiles stay one full 32x32 slot apart and only the faces of the tile are decoded (one face of 16 rows here)."""
    cfg = _res_cfg(num_faces=1)
    slot = 32 * 32 * 2
    assert cfg.buf_res_tile_size == slot
    tiles = [(torch.arange(256) % 64 + 64 * i).to(torch.bfloat16) for i in range(2)]
    image = b"".join(bytes(pack_bfp16(t)).ljust(slot, b"\xff") for t in tiles)
    got, reads = _collect_res(cfg, image, monkeypatch)
    assert reads == [(cfg.buf_res_addr, 2 * slot)]
    assert torch.equal(got, torch.cat(tiles))


def _raw_res_cfg(fmt, **kw):
    return StimuliConfig(
        None,
        fmt,
        None,
        fmt,
        fmt,
        tile_count_A=1,
        tile_count_B=1,
        tile_count_res=2,
        **kw,
    )


def _collect_raw_res(cfg, image, monkeypatch):
    """collect_raw_result_bytes() of cfg with the device replaced by `image`; returns (bytes, [(addr, num_bytes)] reads)."""
    import helpers.stimuli_config as stimuli_config_module

    reads = []

    def fake_read(location, addr, num_bytes):
        reads.append((addr, num_bytes))
        return image[addr - cfg.buf_res_addr :][:num_bytes]

    monkeypatch.setattr(stimuli_config_module, "read_from_device", fake_read)
    return cfg.collect_raw_result_bytes(), reads


def test_raw_result_bytes_cover_a_reduced_block_float_slot(monkeypatch):
    """The bit exact repeat check reads what the decode reads: a reduced block float result slot whole (its exponent bytes included), not the shorter
    prefix num_faces * face_r_dim * 16 elements would count."""
    cfg = _raw_res_cfg(DataFormat.Bfp8_b, tile_dimensions_res=[1, 32])
    slot = cfg.buf_res_tile_size
    assert slot < 1088
    image = bytes(range(slot)) + bytes(range(slot))[::-1]
    got, reads = _collect_raw_res(cfg, image, monkeypatch)
    assert reads == [(cfg.buf_res_addr, 2 * slot)]
    assert got == image


def test_raw_result_bytes_skip_the_padding_of_a_full_slot(monkeypatch):
    """A tile without a reduced geometry keeps its full 32x32 slot, of which only the faces of the tile are meaningful."""
    cfg = _raw_res_cfg(DataFormat.Float16_b, num_faces=1)
    slot = cfg.buf_res_tile_size
    assert slot == 32 * 32 * 2
    face = 16 * 16 * 2
    image = bytes(range(256)) * (2 * slot // 256)
    got, reads = _collect_raw_res(cfg, image, monkeypatch)
    assert reads == [(cfg.buf_res_addr, face), (cfg.buf_res_addr + slot, face)]
    assert got == image[:face] + image[slot : slot + face]


@pytest.mark.parametrize(
    "kw",
    [
        dict(tile_dimensions_A=[8, 32], num_faces_A=4),
        dict(tile_dimensions_A=[8, 32], face_r_dim_A=16),
        dict(tile_dimensions_B=[32, 16], num_faces_B=1),
        dict(tile_dimensions_res=[16, 16], num_faces_res=2, face_r_dim_res=16),
    ],
)
def test_explicit_faces_and_rows_must_agree_with_the_tile_dimensions(kw):
    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        ValueError, match="tile_dimensions"
    ):
        _cfg(**kw)


def test_explicit_faces_and_rows_that_agree_with_the_tile_dimensions_are_accepted():
    cfg = _cfg(
        tile_dimensions_A=[8, 32],
        num_faces_A=2,
        face_r_dim_A=8,
        tile_dimensions_res=[32, 16],
        num_faces_res=2,
    )
    assert (cfg.num_faces_A, cfg.face_r_dim_A) == (2, 8)
    assert (cfg.num_faces_res, cfg.face_r_dim_res) == (2, 16)


def test_parametrize_smoke_rejects_runtime_axes():
    from helpers.param_config import parametrize_smoke, runtime

    try:
        parametrize_smoke(lambda **params: True, size=runtime([1, 2]))
    except ValueError:
        return
    pytest.fail("parametrize_smoke took a runtime axis")


def test_parametrize_smoke_rejects_runtime_in_combo_axes():
    """parametrize takes runtime(...) elements inside the tuples of a combo axis; parametrize_smoke must not pass them on unwrapped."""
    from helpers.param_config import parametrize_smoke, runtime

    combos = [(1, runtime(2)), (3, runtime(4))]
    try:
        parametrize_smoke(lambda **params: True, size=combos)
    except ValueError:
        return
    pytest.fail("parametrize_smoke took a runtime element of a combo axis")
