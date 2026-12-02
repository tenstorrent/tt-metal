# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Getting tensors into and out of L1.

L1 holds bytes, so the blocks take bytes. There is no quantization step
anywhere in this package: storing a tensor as MxFp8R *is* the quantization,
and unpacking just reads back what is there.

A thin dispatch over the real codecs in :mod:`helpers.pack` and
:mod:`helpers.unpack`, with one entry point each way, so a chain of blocks can
hand L1 buffers to each other the way the hardware does.
"""

import functools
import inspect
from typing import Callable, Dict, FrozenSet, Optional, Sequence, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_tile_sizes
from helpers.pack import (
    TILE_BATCH_PACKERS,
    pack_bfp2_b,
    pack_bfp4_b,
    pack_bfp8_b,
    pack_bfp16,
    pack_dense_tiles,
    pack_fp8_e4m3,
    pack_fp16,
    pack_fp32,
    pack_int8,
    pack_int16,
    pack_int32,
    pack_mxfp4,
    pack_mxfp8p,
    pack_mxfp8r,
    pack_mxint2,
    pack_mxint4,
    pack_mxint8,
    pack_uint8,
    pack_uint16,
    pack_uint32,
)
from helpers.tile_constants import (
    FACE_C_DIM,
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
    MAX_NUM_FACES_C_DIM,
    calculate_tile_size_bytes,
)
from helpers.unpack import unpack_res_tiles

PACKERS: Dict[DataFormat, Callable] = {
    DataFormat.Float32: pack_fp32,
    DataFormat.Float16: pack_fp16,
    DataFormat.Float16_b: pack_bfp16,
    DataFormat.Fp8_e4m3: pack_fp8_e4m3,
    DataFormat.Bfp8_b: pack_bfp8_b,
    DataFormat.Bfp4_b: pack_bfp4_b,
    DataFormat.Bfp2_b: pack_bfp2_b,
    DataFormat.MxFp8R: pack_mxfp8r,
    DataFormat.MxFp8P: pack_mxfp8p,
    DataFormat.MxFp4: pack_mxfp4,
    DataFormat.MxInt8: pack_mxint8,
    DataFormat.MxInt4: pack_mxint4,
    DataFormat.MxInt2: pack_mxint2,
    DataFormat.Int32: pack_int32,
    DataFormat.UInt32: pack_uint32,
    DataFormat.Int16: pack_int16,
    DataFormat.UInt16: pack_uint16,
    DataFormat.Int8: pack_int8,
    DataFormat.UInt8: pack_uint8,
}


@functools.lru_cache(maxsize=None)
def _accepted_parameters(fn: Callable) -> frozenset:
    return frozenset(inspect.signature(fn).parameters)


#: Formats where a datum is one fixed-width field and a tile is nothing but its
#: datums, so packing a run of tiles is one call on the whole run.
FIXED_WIDTH_L1_FORMATS: FrozenSet[DataFormat] = frozenset(
    {
        DataFormat.Float32,
        DataFormat.Float16,
        DataFormat.Float16_b,
        DataFormat.Fp8_e4m3,
        DataFormat.Int32,
        DataFormat.UInt32,
        DataFormat.Int16,
        DataFormat.UInt16,
        DataFormat.Int8,
        DataFormat.UInt8,
    }
)


#: Every keyword `_call_accepted` is ever asked to forward. A packer may take
#: any subset.
PACKER_GEOMETRY_KEYWORDS = frozenset(
    {"num_faces", "face_r_dim", "use_srcs", "dest_acc", "twos_complement", "tile_count"}
)

#: Packer parameters this package deliberately leaves at their default, listed
#: so that a parameter arriving by accident is still caught.
#:
#: ``block_size``: a block float shares one exponent across 16 datums on every
#: architecture here, which is the packers' own default.
PACKER_DEFAULTED_KEYWORDS = frozenset({"block_size"})


def _check_packer_signatures(packers: Dict[DataFormat, Callable]) -> None:
    """Refuse a packer `_call_accepted` cannot be trusted to call correctly.

    Filtering by name is silent when it goes wrong: rename a packer's
    parameter and the call falls back to that parameter's default, and a
    packer declaring ``**kwargs`` accepts everything while receiving nothing.
    Both give a plausible-looking wrong answer. Checked once at import, so the
    failure lands on whoever changed the signature.
    """
    for l1_format, fn in packers.items():
        parameters = inspect.signature(fn).parameters
        var_keyword = [
            name
            for name, p in parameters.items()
            if p.kind is inspect.Parameter.VAR_KEYWORD
        ]
        if var_keyword:
            raise TypeError(
                f"{fn.__name__} ({l1_format}) declares **{var_keyword[0]}, so "
                f"_call_accepted cannot tell what it wants and would pass it "
                f"nothing. Name the geometry parameters it takes."
            )
        # The first parameter is the tensor; the rest must be nameable.
        unknown = sorted(
            set(list(parameters)[1:])
            - PACKER_GEOMETRY_KEYWORDS
            - PACKER_DEFAULTED_KEYWORDS
        )
        if unknown:
            raise TypeError(
                f"{fn.__name__} ({l1_format}) takes {unknown}, which "
                f"_call_accepted never passes, so it would silently default. "
                f"Pass it from the call sites and add it to "
                f"PACKER_GEOMETRY_KEYWORDS, or say it is meant to default by "
                f"adding it to PACKER_DEFAULTED_KEYWORDS."
            )


def _call_accepted(fn: Callable, tensor: torch.Tensor, **kwargs):
    """Call `fn` passing only the keyword arguments it declares.

    The packers take different subsets of the tile geometry, so filtering by
    signature keeps one call site instead of a branch per format group.
    Matching is by name, and `_check_packer_signatures` is what keeps those
    names honest.
    """
    accepted = _accepted_parameters(fn)
    return fn(tensor, **{k: v for k, v in kwargs.items() if k in accepted})


_check_packer_signatures(PACKERS)


def datums_per_tile(
    num_faces: int = MAX_NUM_FACES, face_r_dim: int = MAX_FACE_R_DIM
) -> int:
    """Datums one tile holds at this geometry."""
    return num_faces * face_r_dim * FACE_C_DIM


def tile_dimensions_for(num_faces: int, face_r_dim: int) -> list:
    """``[rows, cols]`` for a tile of `num_faces` faces of `face_r_dim` rows.

    Faces tile the 32-datum row before they stack, so up to two sit side by
    side and the rest go underneath.

    `num_faces` alone cannot tell ``(16, 32)`` from ``(32, 16)``, and this
    returns the first. Nothing downstream can tell either: every branch of
    `calculate_tile_size_bytes` keys on ``rows * cols`` but the 4-bit integer
    one, and that uses ``min(rows, 16)``, which lands on the same answer for
    both. Pass the shape itself if that ever stops being true.
    """
    faces_c = min(num_faces, MAX_NUM_FACES_C_DIM)
    if num_faces % faces_c:
        # Otherwise the floor divide drops a face and this disagrees with
        # datums_per_tile, which multiplies by all of them.
        raise ValueError(
            f"num_faces={num_faces} does not tile: faces fill rows of "
            f"{MAX_NUM_FACES_C_DIM} before they stack, so a tile holds a "
            f"multiple of {faces_c} of them."
        )
    return [(num_faces // faces_c) * face_r_dim, faces_c * FACE_C_DIM]


@functools.lru_cache(maxsize=None)
def tile_bytes_for(
    l1_format: DataFormat,
    num_faces: int = MAX_NUM_FACES,
    face_r_dim: int = MAX_FACE_R_DIM,
    use_srcs: bool = False,
    dest_acc: bool = False,
) -> int:
    """Bytes one tile of `l1_format` occupies in L1, as the harness sizes it.

    A datum count is not enough: the BFP packers hold a minimum of 16
    exponents, and ``use_srcs`` writes 16-byte-aligned slices. See `README.md`,
    "Multi-tile layout".
    """
    return calculate_tile_size_bytes(
        l1_format,
        tile_dimensions_for(num_faces, face_r_dim),
        format_tile_sizes,
        use_srcs=use_srcs,
        dest_acc=dest_acc,
    )


def pack_to_l1(
    tensor: torch.Tensor,
    l1_format: DataFormat,
    *,
    tile_count: Optional[int] = None,
    num_faces: int = MAX_NUM_FACES,
    face_r_dim: int = MAX_FACE_R_DIM,
    use_srcs: bool = False,
    dest_acc: bool = False,
    twos_complement: bool = False,
) -> bytearray:
    """Lay `tensor` out in L1 as `l1_format`, returning the bytes.

    This is where precision is lost for the block-scaled formats. The bytes
    that come back are the quantized truth, and nothing downstream requantizes.
    """
    packer = PACKERS.get(l1_format)
    if packer is None:
        raise ValueError(_no_codec_message(l1_format))
    if tensor.dtype is torch.bfloat16:
        # numpy has no bfloat16 and most packers go straight to .numpy().
        # float32 holds every bf16 value exactly, so this is lossless.
        tensor = tensor.to(torch.float32)

    flat = tensor.reshape(-1)
    per_tile = datums_per_tile(num_faces, face_r_dim)
    # A partial tile is refused rather than dropped or packed short: either way
    # the bytes would describe a different stimulus than the one handed in.
    if tile_count is None:
        tile_count, remainder = divmod(flat.numel(), per_tile)
        if remainder:
            raise ValueError(
                f"tensor has {flat.numel()} datums, which is not a whole number "
                f"of {per_tile}-datum tiles at num_faces={num_faces}, "
                f"face_r_dim={face_r_dim}. Pass tile_count to pack a prefix."
            )
    elif tile_count < 0:
        # Truthy, so it would sail past the `if tile_count` guards below and
        # slice a suffix off the tensor instead of a prefix.
        raise ValueError(f"tile_count={tile_count} is negative.")
    elif tile_count * per_tile > flat.numel():
        raise ValueError(
            f"tile_count={tile_count} needs {tile_count * per_tile} datums, but "
            f"the tensor has {flat.numel()}."
        )

    # Every tile at once where the format allows it. Both shortcuts produce the
    # bytes the loop below would: blocks and datums are packed independently
    # of which tile they sit in.
    whole = flat[: tile_count * per_tile]
    batch_packer = None if use_srcs else TILE_BATCH_PACKERS.get(l1_format)
    if tile_count and batch_packer is not None:
        return bytearray(batch_packer(whole, num_faces, face_r_dim, tile_count))
    if tile_count and l1_format in FIXED_WIDTH_L1_FORMATS:
        return bytearray(_call_accepted(packer, whole, twos_complement=twos_complement))
    if tile_count and not use_srcs:
        # The block floats, which neither shortcut above covers. Same function
        # the harness packs its stimuli with, so the golden's bytes and the
        # device's come from one place. Returns None for anything it does not
        # handle, which is the signal to fall through to the loop.
        dense = pack_dense_tiles(whole, tile_count, packer, num_faces, face_r_dim)
        if dense is not None:
            return bytearray(dense)

    packed = bytearray()
    for tile in range(tile_count):
        chunk = flat[tile * per_tile : (tile + 1) * per_tile]
        tile_bytes = _call_accepted(
            packer,
            chunk,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            use_srcs=use_srcs,
            dest_acc=dest_acc,
            twos_complement=twos_complement,
        )
        packed.extend(tile_bytes)
    return packed


# Every format that has a packer, since looping a dict yields its keys. Not the
# same question as what the hardware holds: a format can be real on the
# device and still have no codec here.
MODELLED_L1_FORMATS: FrozenSet[DataFormat] = frozenset(PACKERS)


def _no_codec_message(l1_format: DataFormat) -> str:
    return (
        f"{l1_format} has no L1 codec in this golden, so its bytes cannot be "
        f"written or read here. This is a gap in the model, not a statement "
        f"about the hardware. Modelled formats: "
        f"{sorted(str(f) for f in MODELLED_L1_FORMATS)}."
    )


def unpack_from_l1(
    packed: Union[Sequence[int], bytes],
    l1_format: DataFormat,
    *,
    tile_count: Optional[int] = None,
    tile_stride_bytes: Optional[int] = None,
    num_faces: int = MAX_NUM_FACES,
    face_r_dim: int = MAX_FACE_R_DIM,
    use_srcs: bool = False,
    dest_acc: bool = False,
    twos_complement: bool = False,
) -> torch.Tensor:
    """Read `packed` L1 bytes back as values, exactly as the unpacker sees them.

    `tile_stride_bytes` defaults to what :func:`pack_to_l1` actually writes at
    this geometry. Left alone, ``unpack_res_tiles`` assumes a full 32x32 stride
    for backward compatibility, which is only right when the geometry is 32x32.
    """
    if l1_format not in MODELLED_L1_FORMATS:
        # unpack_res_tiles would reach a bare dict lookup and raise KeyError
        # with nothing but the format name in it.
        raise ValueError(_no_codec_message(l1_format))
    if not isinstance(packed, (bytes, bytearray)):
        packed = bytes(packed)
    if tile_stride_bytes is None:
        tile_stride_bytes = tile_bytes_for(
            l1_format, num_faces, face_r_dim, use_srcs, dest_acc
        )
    if tile_count is None:
        # A partial trailing tile means the stride and the buffer disagree,
        # and rounding it away decodes plausible values from a wrong layout.
        # pack_to_l1 refuses one on the way in, so refuse it here too.
        tile_count, remainder = divmod(len(packed), tile_stride_bytes)
        if remainder or not tile_count:
            raise ValueError(
                f"{len(packed)} bytes is not a whole number of "
                f"{tile_stride_bytes}-byte {l1_format} tiles at "
                f"num_faces={num_faces}, face_r_dim={face_r_dim}, "
                f"use_srcs={use_srcs}, dest_acc={dest_acc}. Pass "
                f"tile_stride_bytes if the buffer uses a different stride, or "
                f"tile_count to read a prefix."
            )
    return unpack_res_tiles(
        packed,
        l1_format,
        tile_count=tile_count,
        tile_stride_bytes=tile_stride_bytes,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
        use_srcs=use_srcs,
        dest_acc=dest_acc,
        twos_complement=twos_complement,
    )
