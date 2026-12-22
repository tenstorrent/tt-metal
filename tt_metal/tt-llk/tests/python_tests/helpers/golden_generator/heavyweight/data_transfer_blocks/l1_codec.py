# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Getting tensors into and out of L1.

A thin dispatch over the codecs in :mod:`helpers.pack` and
:mod:`helpers.unpack`, one entry point each way. There is no quantization step
anywhere in this package: storing a tensor as MxFp8R *is* the quantization.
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
    pack_int4,
    pack_int8,
    pack_int16,
    pack_int32,
    pack_mxfp4,
    pack_mxfp8p,
    pack_mxfp8r,
    pack_mxint2,
    pack_mxint4,
    pack_mxint8,
    pack_uint4,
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

from .storage import cast_keeping_nan_sign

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
    DataFormat.Int4: pack_int4,
    DataFormat.UInt4: pack_uint4,
}


@functools.lru_cache(maxsize=None)
def _accepted_parameters(fn: Callable) -> frozenset:
    return frozenset(inspect.signature(fn).parameters)


#: Formats where each datum is one fixed-width field and a tile holds nothing
#: but its datums, so a run of tiles can be packed in one call.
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

#: Packer parameters that are deliberately left at their default. They are
#: listed so that a new parameter showing up by accident still gets caught.
#: ``block_size``: every architecture here shares one exponent across 16
#: datums, which is already the packers' default.
PACKER_DEFAULTED_KEYWORDS = frozenset({"block_size"})


def _check_packer_signatures(packers: Dict[DataFormat, Callable]) -> None:
    """Reject any packer that `_call_accepted` cannot be trusted to call correctly.

    Filtering arguments by name fails silently: a renamed parameter just falls
    back to its default, and a ``**kwargs`` packer looks like it accepts
    everything but receives nothing. This runs at import time, so the error
    shows up for whoever changed the signature.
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
        # The first parameter is the tensor. Every other one must be a known
        # keyword.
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

    The packers take different subsets of the tile geometry, so this keeps one
    call site instead of a branch per format group. Matching is by name, and
    `_check_packer_signatures` is what keeps those names honest.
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

    Faces fill the 32-datum row before they stack. `num_faces` alone cannot
    tell ``(16, 32)`` from ``(32, 16)``, so this returns the first. Nothing
    downstream can tell them apart either, since `calculate_tile_size_bytes`
    only looks at ``rows * cols``. If that ever changes, pass the shape in
    explicitly.
    """
    faces_c = min(num_faces, MAX_NUM_FACES_C_DIM)
    if num_faces % faces_c:
        # Without this check the floor division would drop a face and disagree
        # with datums_per_tile.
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

    For the block-scaled formats this is where precision is lost. The returned
    bytes are the quantized values, and nothing downstream quantizes them again.
    """
    packer = PACKERS.get(l1_format)
    if packer is None:
        raise ValueError(_no_codec_message(l1_format))
    if tensor.dtype is torch.bfloat16:
        # numpy has no bfloat16 and most packers go straight to .numpy().
        # Lossless: float32 holds every bf16 value exactly.
        tensor = tensor.to(torch.float32)

    flat = tensor.reshape(-1)
    per_tile = datums_per_tile(num_faces, face_r_dim)
    # A size mismatch is an error rather than being dropped or packed short,
    # because either way the bytes would describe a different stimulus than the
    # one passed in.
    if tile_count is None:
        tile_count, remainder = divmod(flat.numel(), per_tile)
        if remainder:
            raise ValueError(
                f"tensor has {flat.numel()} datums, which is not a whole number "
                f"of {per_tile}-datum tiles at num_faces={num_faces}, "
                f"face_r_dim={face_r_dim}. Pass tile_count to pack a prefix."
            )
    elif tile_count < 0:
        # A negative count is truthy, so it would pass the `if tile_count` checks
        # below and slice a suffix off the tensor instead of a prefix.
        raise ValueError(f"tile_count={tile_count} is negative.")
    elif tile_count * per_tile > flat.numel():
        raise ValueError(
            f"tile_count={tile_count} needs {tile_count * per_tile} datums, but "
            f"the tensor has {flat.numel()}."
        )

    # Every tile at once where the format allows it. Both shortcuts produce the
    # bytes the loop below would, since blocks and datums pack independently of
    # which tile they sit in.
    whole = flat[: tile_count * per_tile]
    batch_packer = None if use_srcs else TILE_BATCH_PACKERS.get(l1_format)
    if tile_count and batch_packer is not None:
        return bytearray(batch_packer(whole, num_faces, face_r_dim, tile_count))
    if tile_count and l1_format in FIXED_WIDTH_L1_FORMATS:
        return bytearray(_call_accepted(packer, whole, twos_complement=twos_complement))
    if tile_count and not use_srcs:
        # Block floats, which neither shortcut above covers. This is the same
        # function the harness uses to pack its stimuli. A None result means
        # falling through to the per-tile loop.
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


# Formats this golden has a codec for. This is a different question from what
# the hardware supports: a format can exist on the device and still have no
# codec here.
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

    `tile_stride_bytes` defaults to what :func:`pack_to_l1` writes at this
    geometry. ``unpack_res_tiles`` assumes a full 32x32 stride instead, which
    is right only when the geometry is 32x32.
    """
    if l1_format not in MODELLED_L1_FORMATS:
        # unpack_res_tiles would raise a bare KeyError with only the format.
        raise ValueError(_no_codec_message(l1_format))
    if not isinstance(packed, (bytes, bytearray)):
        packed = bytes(packed)
    if tile_stride_bytes is None:
        tile_stride_bytes = tile_bytes_for(
            l1_format, num_faces, face_r_dim, use_srcs, dest_acc
        )
    if tile_count is None:
        # A partial last tile means the stride and the buffer disagree. Ignoring
        # it would decode plausible-looking values from the wrong layout.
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
    values = unpack_res_tiles(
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
    return _with_nan_signs(
        values,
        packed,
        l1_format,
        tile_count,
        tile_stride_bytes,
        datums_per_tile(num_faces, face_r_dim),
    )


#: The plain float formats, with the dtype that reads their L1 words as they
#: are.
_RAW_FLOAT_VIEW = {
    DataFormat.Float16_b: torch.bfloat16,
    DataFormat.Float16: torch.float16,
    DataFormat.Float32: torch.float32,
}


def _with_nan_signs(
    values: torch.Tensor,
    packed: bytes,
    l1_format: DataFormat,
    tile_count: int,
    tile_stride_bytes: int,
    per_tile: int,
) -> torch.Tensor:
    """`values` with each NaN's sign read back from the L1 words.

    The shared decoder gives every NaN one sign, which is right for a result
    read off the device. Here the values feed the unpacker, which moves the
    sign bit of a NaN like any other, and signbit reads it.
    """
    raw_view = _RAW_FLOAT_VIEW.get(l1_format)
    if raw_view is None or not values.is_floating_point():
        return values
    nan = torch.isnan(values)
    if not bool(nan.any()):
        return values
    width = raw_view.itemsize
    tiles = torch.frombuffer(bytearray(packed), dtype=torch.uint8)
    tiles = tiles[: tile_count * tile_stride_bytes].reshape(tile_count, -1)
    raw = tiles[:, : per_tile * width].contiguous().view(raw_view).reshape(-1)
    if raw.numel() != values.numel():
        return values
    signed = cast_keeping_nan_sign(raw.to(torch.float32), values.dtype)
    return torch.where(nan, signed.reshape(values.shape), values)
