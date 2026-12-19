# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import ml_dtypes
import numpy as np
import torch

from .bfp_format_utils import _bf16_sign_exp_mantissa, _bfp8_mantissas_per_block
from .format_config import (
    E8M0_BIAS,
    E8M0_INF_CODE,
    E8M0_NAN_CODE,
    FOUR_BIT_INTEGER_RANGE,
    MX_FORMAT_BLOCK_SIZE,
    MX_FORMAT_MAX_NORMAL,
    DataFormat,
    e8m0_scale_factors,
    l1_align,
)
from .tile_constants import (
    FACE_C_DIM,
    MAX_TILE_ELEMENTS,
    MIN_BFP_EXPONENTS,
    SRCS_SLICE_32B_ELEMENT_COUNT,
    SRCS_SLICE_32B_ROW_DIM,
    SRCS_SLICE_ELEMENT_COUNT,
    SRCS_SLICE_ROW_DIM,
)


def _int_to_sign_magnitude(array, unsigned):
    """An already-narrow signed array as sign-magnitude bytes.

    The most negative value has no encoding and clips to ``min + 1``. Same
    bytes as clipping in a wider type and casting, minus the cast.
    """
    clipped = np.maximum(array, array.dtype.type(np.iinfo(array.dtype).min + 1))
    sign_bit = unsigned(1 << (array.dtype.itemsize * 8 - 1))
    return (
        (clipped.view(unsigned) & sign_bit) | np.abs(clipped).view(unsigned)
    ).tobytes()


def pack_bfp16(torch_tensor):
    fp32_array = torch_tensor.cpu().to(torch.float32).numpy()
    bfp16_array = fp32_array.astype(ml_dtypes.bfloat16)
    return bfp16_array.tobytes()


def pack_fp16(torch_tensor):
    return torch_tensor.cpu().numpy().astype(np.float16).tobytes()


def pack_fp32(torch_tensor):
    return torch_tensor.cpu().numpy().astype(np.float32).tobytes()


def pack_int32(torch_tensor, twos_complement=False):
    if twos_complement:
        return torch_tensor.cpu().numpy().astype(np.int32).tobytes()
    # INT32 uses sign-magnitude format in hardware (not two's complement)
    # Format: bit 31 = sign, bits 30:0 = magnitude
    # Sign-magnitude INT32 cannot represent -2147483648, so clip to [min+1, max]
    iinfo = torch.iinfo(torch.int32)
    array = torch_tensor.cpu().numpy()
    clipped = np.clip(array, iinfo.min + 1, iinfo.max).astype(np.int32)
    sign = clipped.view(np.uint32) & 0x80000000
    magnitude = np.abs(clipped).astype(np.uint32)
    return (sign | magnitude).tobytes()


def pack_uint32(torch_tensor):
    return torch_tensor.cpu().numpy().astype(np.uint32).tobytes()


def pack_int16(torch_tensor, twos_complement=False):
    if twos_complement:
        return torch_tensor.cpu().numpy().astype(np.int16).tobytes()
    # INT16 uses sign-magnitude format in hardware (not two's complement)
    # Format: bit 15 = sign, bits 14:0 = magnitude
    # Sign-magnitude INT16 cannot represent -32768, so clip to [min+1, max]
    iinfo = torch.iinfo(torch.int16)
    array = torch_tensor.cpu().numpy()
    if array.dtype == np.int16:
        return _int_to_sign_magnitude(array, np.uint16)
    clipped = np.clip(array, iinfo.min + 1, iinfo.max).astype(np.int16)
    sign = clipped.view(np.uint16) & 0x8000
    magnitude = np.abs(clipped).astype(np.uint16)
    return (sign | magnitude).tobytes()


def pack_uint16(torch_tensor):
    return torch_tensor.cpu().numpy().astype(np.uint16).tobytes()


def pack_fp8_e4m3(torch_tensor):
    fp32_array = torch_tensor.cpu().to(torch.float32).numpy()
    return fp32_array.astype(ml_dtypes.float8_e4m3fn).tobytes()


def pack_lf8(torch_tensor):
    # Lf8 is FP8 e5m2 (5-bit exponent)
    fp32_array = torch_tensor.cpu().to(torch.float32).numpy()
    return fp32_array.astype(ml_dtypes.float8_e5m2).tobytes()


def pack_int8(torch_tensor, twos_complement=False):
    if twos_complement:
        return torch_tensor.cpu().numpy().astype(np.int8).tobytes()
    # INT8 uses sign-magnitude format in hardware (not two's complement)
    # Format: bit 7 = sign, bits 6:0 = magnitude
    # Sign-magnitude INT8 cannot represent -128, so clip to [min+1, max]
    iinfo = torch.iinfo(torch.int8)
    array = torch_tensor.cpu().numpy()
    if array.dtype == np.int8:
        return _int_to_sign_magnitude(array, np.uint8)
    clipped = np.clip(array, iinfo.min + 1, iinfo.max).astype(np.int8)
    sign = clipped.view(np.uint8) & 0x80
    magnitude = np.abs(clipped).astype(np.uint8)
    return (sign | magnitude).tobytes()


def pack_uint8(torch_tensor):
    return torch_tensor.cpu().numpy().astype(np.uint8).tobytes()


def _pack_4bit_integer_datums(
    datums: np.ndarray, face_r_dim: int | None = None
) -> bytes:
    """Pack 4-bit integer datums two per byte, even index in the low nibble."""
    datums = datums.flatten().astype(np.uint8)
    if datums.size % 2:
        raise ValueError(f"4-bit packing needs an even datum count, got {datums.size}")
    packed = (((datums[1::2] & 0x0F) << 4) | (datums[0::2] & 0x0F)).tobytes()
    if face_r_dim is None:
        return packed
    # Tiles other than 32x32 start each face on a 16 B L1 boundary.
    face_bytes = face_r_dim * FACE_C_DIM // 2
    padding = bytes(l1_align(face_bytes) - face_bytes)
    return b"".join(
        packed[start : start + face_bytes] + padding
        for start in range(0, len(packed), face_bytes)
    )


def pack_int4(torch_tensor, num_faces=None, face_r_dim=None):
    # INT4 uses sign-magnitude format in hardware: bit 3 = sign, bits 2:0 = magnitude
    array = np.clip(
        torch_tensor.cpu().numpy(), *FOUR_BIT_INTEGER_RANGE[DataFormat.Int4]
    ).astype(np.int8)
    sign = (array < 0).astype(np.uint8) << 3
    return _pack_4bit_integer_datums(sign | np.abs(array).astype(np.uint8), face_r_dim)


def pack_uint4(torch_tensor, num_faces=None, face_r_dim=None):
    array = np.clip(
        torch_tensor.cpu().numpy(), *FOUR_BIT_INTEGER_RANGE[DataFormat.UInt4]
    ).astype(np.uint8)
    return _pack_4bit_integer_datums(array, face_r_dim)


# ============================================================================
# BFP (Block Floating-Point) Format Helpers
# ============================================================================

FP32_QUIET_NAN_BIT = 1 << 22
BFP8_MAGNITUDE_BITS = 7


def _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim):
    """Flatten, validate, and trim the input tensor for BFP packing.

    Args:
        tensor: Input tensor.
        block_size: Elements per BFP block (16 for all current BFP formats).
        num_faces: Number of tile faces to pack.
        face_r_dim: Rows per face.

    Returns:
        Flattened tensor trimmed to (face_r_dim * FACE_C_DIM * num_faces) elements.
    """
    flattened_tensor = tensor.flatten()
    elements_per_face = face_r_dim * FACE_C_DIM
    elements_to_pack = elements_per_face * num_faces
    assert (
        len(flattened_tensor) >= elements_to_pack
    ), f"Tensor has {len(flattened_tensor)} elements, but need at least {elements_to_pack} for {num_faces} face(s)"
    return flattened_tensor[:elements_to_pack]


def _bfp_collect_blocks(flattened_tensor, block_size, magnitude_bits):
    """Quantize BFP blocks in a batch, collecting shared exponents and mantissas.

    Args:
        flattened_tensor: Pre-processed tensor (output of _bfp_prepare_blocks).
        block_size: Elements per block (16 for all current BFP formats).
        magnitude_bits: Magnitude width (7 for BFP8, 3 for BFP4, 1 for BFP2).

    Returns:
        (exponents, all_mantissas) where exponents is padded to at least MIN_BFP_EXPONENTS.
    """
    num_blocks = len(flattened_tensor) // block_size
    if num_blocks == 0:
        return [0] * MIN_BFP_EXPONENTS, []

    values = (
        flattened_tensor[: num_blocks * block_size]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
    )
    # Quiet signaling NaNs as the former scalar float conversion did.
    bits = values.view(torch.int32)
    values = torch.where(torch.isnan(values), bits | FP32_QUIET_NAN_BIT, bits).view(
        torch.float32
    )
    signs, exps, mants = _bf16_sign_exp_mantissa(values)
    # Round with the shared BFP8 guard-bit rule before narrowing to BFP4/BFP2.
    shared_exps, bfp8_mants = _bfp8_mantissas_per_block(
        mants.reshape(num_blocks, block_size), exps.reshape(num_blocks, block_size)
    )
    magnitudes = bfp8_mants >> (BFP8_MAGNITUDE_BITS - magnitude_bits)
    # Drop the sign of zero magnitudes: a sign-only datum decodes to -inf in hardware.
    mantissas = torch.where(
        magnitudes != 0,
        (signs.reshape(num_blocks, block_size) << magnitude_bits) | magnitudes,
        0,
    )
    exponents = shared_exps.flatten().tolist()
    if len(exponents) < MIN_BFP_EXPONENTS:
        exponents.extend([0] * (MIN_BFP_EXPONENTS - len(exponents)))
    return exponents, mantissas.flatten().tolist()


def float_to_bfp8_block(block):
    """Encode one block using the same quantizer as pack_bfp8_b."""
    exponents, mantissas = _bfp_collect_blocks(
        torch.as_tensor(block, dtype=torch.float32),
        len(block),
        magnitude_bits=BFP8_MAGNITUDE_BITS,
    )
    return exponents[0], mantissas


def pack_bfp8_b(tensor, block_size=16, num_faces=4, face_r_dim=16):
    """Pack tensor into BFP8_b format.

    BFP8_b uses 16-element blocks, each with a shared exponent and 8-bit mantissas.
    Only the first (elements_per_face * num_faces) elements are packed.

    Hardware requires minimum 16 exponents total. If fewer blocks exist, pad with zeros.

    Args:
        tensor: Input tensor (typically 1024 elements for full tile)
        block_size: Elements per block (always 16 for BFP8_b)
        num_faces: Number of faces to pack (1, 2, or 4)
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16)

    Returns:
        List of packed bytes: [exponents...] + [mantissas...]
    """
    flattened_tensor = _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim)
    exponents, mantissas = _bfp_collect_blocks(
        flattened_tensor, block_size, magnitude_bits=BFP8_MAGNITUDE_BITS
    )
    return exponents + mantissas


def _truncate_bfp8_mantissas(bfp8_mantissas, magnitude_bits):
    """Narrow BFP8 mantissas (sign + 7 magnitude bits) to a BFP4 / BFP2 mantissa by dropping the low magnitude bits; a zero magnitude loses its sign."""
    shift = 7 - magnitude_bits
    mag_mask = (1 << magnitude_bits) - 1
    out = []
    for bfp8 in bfp8_mantissas:
        magnitude = (bfp8 >> shift) & mag_mask
        sign = (bfp8 >> 7) & 0x1
        out.append(((sign << magnitude_bits) | magnitude) if magnitude != 0 else 0)
    return out


def float_to_bfp8a_block(block):
    """One 16-element block of a BFP with an A exponent: float16 elements, 5-bit shared exponent, 7-bit mantissas (the 11 bit significand rounded to 7 bits,
    to nearest and ties away, aligned to the shared exponent for every element, saturating at 127).
    """
    bits = [int(v) for v in np.asarray(block, dtype=np.float16).view(np.uint16)]
    signs = [(b >> 15) & 1 for b in bits]
    exponents = [(b >> 10) & 0x1F for b in bits]
    significand = [(1024 | (b & 0x3FF)) if e else 0 for b, e in zip(bits, exponents)]
    shared_exponent = max(exponents)
    mantissas = []
    for i in range(len(bits)):
        shift = min(shared_exponent - exponents[i] + 4, 12)
        mantissa = min((significand[i] + (1 << (shift - 1))) >> shift, 0x7F)
        mantissas.append(((signs[i] << 7) | mantissa) if mantissa != 0 else 0)
    return shared_exponent, mantissas


def float_to_bfp4a_block(block):
    shared_exponent, bfp8_mantissas = float_to_bfp8a_block(block)
    return shared_exponent, _truncate_bfp8_mantissas(bfp8_mantissas, magnitude_bits=3)


def float_to_bfp2a_block(block):
    shared_exponent, bfp8_mantissas = float_to_bfp8a_block(block)
    return shared_exponent, _truncate_bfp8_mantissas(bfp8_mantissas, magnitude_bits=1)


def _bfp_collect_a_blocks(flattened_tensor, block_size, block_encoder):
    """Encode each block of a BFP with an A exponent with block_encoder; exponents padded to MIN_BFP_EXPONENTS."""
    exponents, mantissas = [], []
    for start in range(0, len(flattened_tensor) - block_size + 1, block_size):
        exponent, block_mantissas = block_encoder(
            flattened_tensor[start : start + block_size]
        )
        exponents.append(exponent)
        mantissas.extend(block_mantissas)
    exponents.extend([0] * (MIN_BFP_EXPONENTS - len(exponents)))
    return exponents, mantissas


def pack_bfp4_b(tensor, block_size=16, num_faces=4, face_r_dim=16):
    """Pack tensor into BFP4_b format.

    BFP4_b uses 16-element blocks, each with a shared exponent and 4-bit mantissas.
    Two mantissa datums are packed per byte (high nibble = even element, low nibble = odd).

    Args:
        tensor: Input tensor (typically 1024 elements for full tile)
        block_size: Elements per block (always 16 for BFP4_b)
        num_faces: Number of faces to pack (1, 2, or 4)
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16)

    Returns:
        List of packed bytes: [exponents...] + [packed_mantissas...]
    """
    flattened_tensor = _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim)
    exponents, all_mantissas = _bfp_collect_blocks(
        flattened_tensor, block_size, magnitude_bits=3
    )

    mantissas = np.asarray(
        all_mantissas + [0] * (-len(all_mantissas) % 2), dtype=np.uint8
    ).reshape(-1, 2)
    packed_mantissas = (mantissas[:, 0] | (mantissas[:, 1] << 4)).tolist()

    return exponents + packed_mantissas


def pack_bfp2_b(tensor, block_size=16, num_faces=4, face_r_dim=16):
    """Pack tensor into BFP2_b format.

    BFP2_b uses 16-element blocks, each with a shared exponent and 2-bit mantissas
    (1 sign bit + 1 magnitude bit per element). Four mantissa datums are packed
    per byte (bits[1:0] = first element, bits[3:2] = second, bits[5:4] = third,
    bits[7:6] = fourth).

    Args:
        tensor: Input tensor (typically 1024 elements for full tile)
        block_size: Elements per block (always 16 for BFP2_b)
        num_faces: Number of faces to pack (1, 2, or 4)
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16)

    Returns:
        List of packed bytes: [exponents...] + [packed_mantissas...]
    """
    flattened_tensor = _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim)
    exponents, all_mantissas = _bfp_collect_blocks(
        flattened_tensor, block_size, magnitude_bits=1
    )

    mantissas = np.asarray(
        all_mantissas + [0] * (-len(all_mantissas) % 4), dtype=np.uint8
    ).reshape(-1, 4)
    packed_mantissas = (
        mantissas[:, 0]
        | (mantissas[:, 1] << 2)
        | (mantissas[:, 2] << 4)
        | (mantissas[:, 3] << 6)
    ).tolist()

    return exponents + packed_mantissas


def pack_bfp8(tensor, block_size=16, num_faces=4, face_r_dim=16):
    """BFP8 with an A exponent: exponents then 8-bit mantissas."""
    flat = _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim)
    exponents, mantissas = _bfp_collect_a_blocks(flat, block_size, float_to_bfp8a_block)
    return exponents + mantissas


def pack_bfp4(tensor, block_size=16, num_faces=4, face_r_dim=16):
    """BFP4 with an A exponent: two 4-bit mantissas per byte, even element in the low nibble."""
    flat = _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim)
    exponents, m = _bfp_collect_a_blocks(flat, block_size, float_to_bfp4a_block)
    return exponents + [(m[i + 1] << 4) | m[i] for i in range(0, len(m), 2)]


def pack_bfp2(tensor, block_size=16, num_faces=4, face_r_dim=16):
    """BFP2 with an A exponent: four 2-bit mantissas per byte, first element in the low bits."""
    flat = _bfp_prepare_blocks(tensor, block_size, num_faces, face_r_dim)
    exponents, m = _bfp_collect_a_blocks(flat, block_size, float_to_bfp2a_block)
    return exponents + [
        (m[i + 3] << 6) | (m[i + 2] << 4) | (m[i + 1] << 2) | m[i]
        for i in range(0, len(m), 4)
    ]


def pack_dense_tiles(tensor, tile_count, pack_function, num_faces, face_r_dim):
    if pack_function not in (
        pack_bfp8_b,
        pack_bfp4_b,
        pack_bfp2_b,
        pack_bfp16,
        pack_fp16,
        pack_fp32,
    ):
        return None

    tile_elements = num_faces * face_r_dim * FACE_C_DIM
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 1
        or tile_count <= 0
        or tile_elements <= 0
        or tensor.numel() < tile_count * tile_elements
    ):
        return None

    values = tensor[: tile_count * tile_elements]
    magnitude_bits = {
        pack_bfp8_b: BFP8_MAGNITUDE_BITS,
        pack_bfp4_b: 3,
        pack_bfp2_b: 1,
    }.get(pack_function)
    if magnitude_bits is None:
        return pack_function(values)

    exponents, mantissas = _bfp_collect_blocks(values, FACE_C_DIM, magnitude_bits)
    blocks_per_tile = tile_elements // FACE_C_DIM
    exponents = np.asarray(
        exponents[: tile_count * blocks_per_tile], dtype=np.uint8
    ).reshape(tile_count, blocks_per_tile)
    mantissas = np.asarray(mantissas, dtype=np.uint8).reshape(tile_count, tile_elements)
    if magnitude_bits == 3:
        mantissas = mantissas[:, 0::2] | (mantissas[:, 1::2] << 4)
    elif magnitude_bits == 1:
        mantissas = (
            mantissas[:, 0::4]
            | (mantissas[:, 1::4] << 2)
            | (mantissas[:, 2::4] << 4)
            | (mantissas[:, 3::4] << 6)
        )

    exponent_bytes = max(MIN_BFP_EXPONENTS, blocks_per_tile)
    packed = np.zeros((tile_count, exponent_bytes + mantissas.shape[1]), dtype=np.uint8)
    packed[:, :blocks_per_tile] = exponents
    packed[:, exponent_bytes:] = mantissas
    return packed.tobytes()


# ============================================================================
# MX (Microscaling) Format Support - OCP Specification
# ============================================================================


def _pad_to_l1_alignment(data: list[int]) -> list[int]:
    """Pad a byte list to the next L1-aligned (16-byte) boundary."""
    aligned_len = l1_align(len(data))
    pad = aligned_len - len(data)
    return data if pad == 0 else data + [0] * pad


def _mx_tile_layout(scales, elements, tile_count: int = 1) -> bytes:
    """Lay MX blocks out as `tile_count` back-to-back L1 tiles.

    Each tile is [scales][elements], both zero-padded to the 16-byte L1 alignment.
    """
    scales = np.ascontiguousarray(scales, dtype=np.uint8).reshape(tile_count, -1)
    elements = np.ascontiguousarray(elements).view(np.uint8).reshape(tile_count, -1)
    scale_len = l1_align(scales.shape[1])
    tiles = np.zeros(
        (tile_count, scale_len + l1_align(elements.shape[1])), dtype=np.uint8
    )
    tiles[:, : scales.shape[1]] = scales
    tiles[:, scale_len : scale_len + elements.shape[1]] = elements
    return tiles.tobytes()


def _mx_shared_exponents(blocks, elem_exp_max_unbiased):
    """One block scale per 32 datums, derived the way the hardware packer does.

        scale = floor(log2(block max)) - elem_exp_max_unbiased + 127

    Always rounded *down*. A block whose largest value is too big for the element
    format saturates that one value rather than scaling the whole block down.

    Use ``np.frexp``, not ``log2()``: in float32 the largest value below 2^k
    rounds up to exactly k, which would pick the next scale up.
    """
    # amax is taken over finite datums only.
    finite = np.isfinite(blocks)
    all_finite = bool(finite.all())
    finite_blocks = blocks if all_finite else np.where(finite, blocks, 0.0)
    max_abs_values = np.max(np.abs(finite_blocks), axis=1)
    # amax = mantissa * 2^exp with mantissa in [0.5, 1), so floor(log2) = exp - 1
    _, frexp_exp = np.frexp(max_abs_values)
    shared_exp = np.where(max_abs_values == 0, 0, frexp_exp - 1)

    # The hardware can be told to round this exponent up instead. That is not
    # the default and no test turns it on, so we do not model it.
    shared_exp_adj = np.maximum(shared_exp - elem_exp_max_unbiased, -E8M0_BIAS)
    scales_e8m0_array = shared_exp_adj.astype(np.int32) + E8M0_BIAS

    # Two scales are reserved: 0xFF for a block that is all NaN, 0xFE for one
    # that holds an Inf and nothing else but Inf, NaN or zero. Neither can
    # happen without a NaN or an Inf, so ordinary data is already finished.
    if all_finite:
        return scales_e8m0_array
    all_nan_blocks = np.all(np.isnan(blocks), axis=1)
    inf_or_zero_or_nan = np.isinf(blocks) | np.isnan(blocks) | (blocks == 0)
    all_inf_or_zero = np.all(inf_or_zero_or_nan, axis=1)
    has_inf = np.any(np.isinf(blocks), axis=1)

    scales_e8m0_array = np.where(all_nan_blocks, E8M0_NAN_CODE, scales_e8m0_array)
    return np.where(all_inf_or_zero & has_inf, E8M0_INF_CODE, scales_e8m0_array)


def _pack_mxfp8(
    tensor,
    fp8_dtype,
    element_max_normal,
    num_faces=4,
    face_r_dim=16,
):
    """One MXFP8 tile as a list of bytes. See :func:`_pack_mxfp8_tiles`."""
    return list(
        _pack_mxfp8_tiles(tensor, fp8_dtype, element_max_normal, num_faces, face_r_dim)
    )


def _pack_mxfp8_tiles(
    tensor,
    fp8_dtype,
    element_max_normal,
    num_faces=4,
    face_r_dim=16,
    tile_count=1,
) -> bytes:
    """
    Internal helper to pack MXFP8 formats with FULLY SEPARATED layout.

    Packs `tile_count` tiles in one pass. Blocks are independent, so the bytes
    are the ones a tile-by-tile loop would produce back to back.

    Layout (similar to BFP8_b): [all_scales][all_elements], each section 16-byte aligned.
    Padding bytes (zeros) are appended after scales and after FP8 payload as needed.
    - Full tile: 32 scales (32 B, aligned) + 1024 FP8 (aligned) → 1056 B.
    - SrcS slice (8×16): 4 scales + pad to 16 B + 128 FP8 (aligned) → 144 B per slice.

    Element count must be a multiple of MX_FORMAT_BLOCK_SIZE (32).

    Args:
        tensor: Input tensor (first face_r_dim * FACE_C_DIM * num_faces elements used)
        fp8_dtype: ml_dtypes dtype (float8_e5m2 or float8_e4m3fn)
        element_max_normal: Maximum normal value for element format
        num_faces: Number of faces to pack (1, 2, or 4). Defaults to 4.
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16). Defaults to 16.
        tile_count: Number of tiles to pack. Defaults to 1.

    Returns:
        Packed bytes, per tile: [all scales][all elements]
    """
    # Convert to numpy and prepare data
    fp32_array = tensor.cpu().to(torch.float32).numpy().flatten()

    # Calculate elements per face based on face_r_dim
    elements_per_face = face_r_dim * FACE_C_DIM
    elements_per_tile = elements_per_face * num_faces
    elements_to_pack = elements_per_tile * tile_count
    assert (
        len(fp32_array) >= elements_to_pack
    ), f"Tensor has {len(fp32_array)} elements, need {elements_to_pack} for {num_faces} face(s) x {tile_count} tile(s)"
    # Per tile, not in total: a block never spans two tiles.
    assert elements_per_tile % MX_FORMAT_BLOCK_SIZE == 0, (
        f"Element count ({elements_per_tile}) must be a multiple of "
        f"MX_FORMAT_BLOCK_SIZE ({MX_FORMAT_BLOCK_SIZE})"
    )

    fp32_array = fp32_array[:elements_to_pack]

    # Reshape into blocks: (num_blocks, 32)
    num_blocks = len(fp32_array) // MX_FORMAT_BLOCK_SIZE
    blocks = fp32_array[: num_blocks * MX_FORMAT_BLOCK_SIZE].reshape(
        num_blocks, MX_FORMAT_BLOCK_SIZE
    )

    # E8M0 block scales, per the packer's floor(log2(amax)) rule
    scales_e8m0_array = _mx_shared_exponents(
        blocks,
        elem_exp_max_unbiased=ml_dtypes.finfo(fp8_dtype).maxexp - 1,
    )

    scale_factors = e8m0_scale_factors(scales_e8m0_array)

    # Rounding the block scale down can leave the largest datum above what fp8
    # can hold. Clamping makes it saturate, which is what the hardware does by
    # default; without the clamp the cast would give Inf or NaN instead.
    scaled_blocks = blocks / scale_factors[:, np.newaxis]
    scaled_blocks = np.clip(scaled_blocks, -element_max_normal, element_max_normal)
    fp8_blocks = scaled_blocks.astype(fp8_dtype)

    # FULLY SEPARATED layout: all scales first, then all elements (both 16B-aligned)
    return _mx_tile_layout(scales_e8m0_array, fp8_blocks, tile_count)


def _pack_mxfp8_srcs(
    tensor,
    fp8_dtype,
    element_max_normal,
    dest_acc: bool = False,
):
    """Pack a tensor into per-slice SrcS blocks for MX formats.

    Splits the tensor into SrcS slices and packs each independently as
    [scales][elements].  Slice geometry depends on *dest_acc*:
      - 16-bit (dest_acc=False): 8×16 = 128 elements/slice, 144 bytes
      - 32-bit (dest_acc=True):  4×16 =  64 elements/slice,  80 bytes
    """
    if dest_acc:
        slice_elem_count = SRCS_SLICE_32B_ELEMENT_COUNT
        slice_row_dim = SRCS_SLICE_32B_ROW_DIM
    else:
        slice_elem_count = SRCS_SLICE_ELEMENT_COUNT
        slice_row_dim = SRCS_SLICE_ROW_DIM

    flat = tensor.flatten()
    num_elements = flat.numel()
    out: list[int] = []
    for i in range(0, num_elements, slice_elem_count):
        out.extend(
            _pack_mxfp8(
                flat[i : i + slice_elem_count],
                fp8_dtype,
                element_max_normal,
                num_faces=1,
                face_r_dim=slice_row_dim,
            )
        )
    return out


def pack_mxfp8r(
    tensor,
    num_faces=4,
    face_r_dim=16,
    use_srcs: bool = False,
    dest_acc: bool = False,
):
    """
    Pack tensor into MXFP8R format (MXFP8 E5M2 variant).

    MXFP8 uses 32-element blocks per OCP MX spec, each with:
    - 1 shared E8M0 scale (8 bits)
    - 32 × float8_e5m2 elements (8 bits each)

    Element format E5M2:
    - 1 sign bit, 5 exponent bits (bias=15), 2 mantissa bits
    - Max normal: ±57,344
    - Has Inf and NaN support

    Args:
        tensor: Input tensor (at most one tile worth of elements).
        num_faces: Number of faces to pack (1, 2, or 4). Defaults to 4.
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16). Defaults to 16.
        use_srcs: If True, split into SrcS slices (per-slice blocks in L1).
        dest_acc: If True (with use_srcs), use 32-bit SrcS slice geometry
            (4×16, 80 bytes/slice) instead of 16-bit (8×16, 144 bytes/slice).

    Returns:
        List of packed bytes in FULLY SEPARATED layout: [all_scales][all_elements]
        Scale count = (face_r_dim * 16 * num_faces) // 32 (one per OCP 32-datum block).
    """
    assert tensor.numel() <= MAX_TILE_ELEMENTS, (
        f"pack_mxfp8r handles at most one tile ({MAX_TILE_ELEMENTS} elements), "
        f"got {tensor.numel()}"
    )
    if use_srcs:
        return _pack_mxfp8_srcs(
            tensor,
            ml_dtypes.float8_e5m2,
            MX_FORMAT_MAX_NORMAL[DataFormat.MxFp8R],
            dest_acc,
        )
    return _pack_mxfp8(
        tensor,
        ml_dtypes.float8_e5m2,
        MX_FORMAT_MAX_NORMAL[DataFormat.MxFp8R],
        num_faces,
        face_r_dim,
    )


def pack_mxfp8p(
    tensor,
    num_faces=4,
    face_r_dim=16,
    use_srcs: bool = False,
    dest_acc: bool = False,
):
    """
    Pack tensor into MXFP8P format (MXFP8 E4M3 variant).

    MXFP8 uses 32-element blocks per OCP MX spec, each with:
    - 1 shared E8M0 scale (8 bits)
    - 32 × float8_e4m3fn elements (8 bits each)

    Element format E4M3:
    - 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits
    - Max normal: ±448
    - No Inf support, NaN represented by 0bS1111111

    Args:
        tensor: Input tensor (at most one tile worth of elements).
        num_faces: Number of faces to pack (1, 2, or 4). Defaults to 4.
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16). Defaults to 16.
        use_srcs: If True, split into SrcS slices (per-slice blocks in L1).
        dest_acc: If True (with use_srcs), use 32-bit SrcS slice geometry
            (4×16, 80 bytes/slice) instead of 16-bit (8×16, 144 bytes/slice).

    Returns:
        List of packed bytes in FULLY SEPARATED layout: [all_scales][all_elements]
        Scale count = (face_r_dim * 16 * num_faces) // 32 (one per OCP 32-datum block).
    """
    assert tensor.numel() <= MAX_TILE_ELEMENTS, (
        f"pack_mxfp8p handles at most one tile ({MAX_TILE_ELEMENTS} elements), "
        f"got {tensor.numel()}"
    )
    if use_srcs:
        return _pack_mxfp8_srcs(
            tensor,
            ml_dtypes.float8_e4m3fn,
            MX_FORMAT_MAX_NORMAL[DataFormat.MxFp8P],
            dest_acc,
        )
    return _pack_mxfp8(
        tensor,
        ml_dtypes.float8_e4m3fn,
        MX_FORMAT_MAX_NORMAL[DataFormat.MxFp8P],
        num_faces,
        face_r_dim,
    )


def pack_mxfp4(
    tensor,
    num_faces=4,
    face_r_dim=16,
    use_srcs: bool = False,
    dest_acc: bool = False,
):
    """
    Pack tensor into MXFP4 format (E2M1 variant).
    Function is implemented based on the OCP MX specification and Tensix hardware documentation.

    MXFP4 uses 32-element blocks per OCP MX spec, each with:
    - 1 shared E8M0 scale (8 bits)
    - 32 × float4_e2m1fn elements (4 bits each = 16 bytes total)

    Element format E2M1:
    - 1 sign bit, 2 exponent bits (bias=1), 1 mantissa bit
    - Max normal: ±6.0
    - Min normal: ±1.0
    - Max/Min subnormal: ±0.5
    - No Inf or NaN support

    Per OCP MX spec Section 5.3.3 and Tensix hardware documentation:
    - Saturate on overflow, round to zero on underflow
    - NaN → Zero (per hardware spec)
    - Inf → Saturation with block_exp=0xFE (per hardware spec)

    Args:
        tensor: Input tensor (typically 1024 elements for full tile)
        num_faces: Number of faces to pack (1, 2, or 4). Defaults to 4.
        face_r_dim: Number of rows per face (1, 2, 4, 8, or 16). Defaults to 16.
        use_srcs: If True, split into SrcS slices (per-slice blocks in L1).
        dest_acc: If True (with use_srcs), use 32-bit SrcS slice geometry
            (4×16, 40 bytes/slice) instead of 16-bit (8×16, 72 bytes/slice).

    Returns:
        List of packed bytes in FULLY SEPARATED layout: [all_scales][all_elements]
    """
    # For now, use_srcs is not implemented for MxFp4
    # If needed in the future, implement similar to _pack_mxfp8_srcs
    if use_srcs:
        raise NotImplementedError("use_srcs=True not yet implemented for pack_mxfp4")
    return list(_pack_mxfp4_tiles(tensor, num_faces, face_r_dim))


def _pack_mxfp4_tiles(tensor, num_faces=4, face_r_dim=16, tile_count=1) -> bytes:
    """`tile_count` MXFP4 tiles in one pass, as the bytes a tile loop would give."""
    # Convert to numpy and prepare data
    fp32_array = tensor.cpu().to(torch.float32).numpy().flatten()

    # Calculate elements per face based on face_r_dim
    elements_per_face = face_r_dim * FACE_C_DIM
    elements_per_tile = elements_per_face * num_faces
    elements_to_pack = elements_per_tile * tile_count
    assert (
        len(fp32_array) >= elements_to_pack
    ), f"Tensor has {len(fp32_array)} elements, need {elements_to_pack} for {num_faces} face(s) x {tile_count} tile(s)"
    # Per tile, not in total: a block never spans two tiles.
    if elements_per_tile % MX_FORMAT_BLOCK_SIZE != 0:
        raise ValueError(
            "pack_mxfp4 requires a block-aligned geometry: "
            f"elements_to_pack={elements_per_tile} is not a multiple of "
            f"MX_FORMAT_BLOCK_SIZE={MX_FORMAT_BLOCK_SIZE} "
            f"(face_r_dim={face_r_dim}, num_faces={num_faces})"
        )

    fp32_array = fp32_array[:elements_to_pack]

    # Reshape into blocks: (num_blocks, 32)
    num_blocks = len(fp32_array) // MX_FORMAT_BLOCK_SIZE
    blocks = fp32_array.reshape(num_blocks, MX_FORMAT_BLOCK_SIZE)

    # Pre-process blocks for element conversion: NaN -> 0.0 (MXFP4 has no NaN)
    blocks_raw = blocks
    nan = np.isnan(blocks_raw)
    if nan.any():
        blocks = np.where(nan, 0.0, blocks_raw)

    # E8M0 block scales, per the packer's floor(log2(amax)) rule
    # (elem_exp_max_unbiased is 2 for E2M1: max normal 6.0 = 1.5 * 2^2)
    scales_e8m0_array = _mx_shared_exponents(blocks_raw, elem_exp_max_unbiased=2)

    scale_factors = e8m0_scale_factors(scales_e8m0_array)

    # Scale blocks and convert to FP4 using storage.py-style rounding.
    scaled_blocks = blocks / scale_factors[:, np.newaxis]
    fp4_nibbles = _quantize_fp4_storage_model(scaled_blocks)

    # Pack FP4 elements: 2 per byte (low nibble = element 0)
    packed_bytes = ((fp4_nibbles[1::2] & 0x0F) << 4) | (fp4_nibbles[0::2] & 0x0F)

    # FULLY SEPARATED layout: [scales padded to 16B][packed elements padded to 16B]
    return _mx_tile_layout(scales_e8m0_array, packed_bytes, tile_count)


def _quantize_fp4_storage_model(scaled_blocks: np.ndarray) -> np.ndarray:
    """Quantize scaled values to FP4 nibbles, via a lookup table.

    :func:`_quantize_fp4_bitwise` is the real definition; it fills the table at
    import. A table works because every place E2M1 rounds falls on one of a
    handful of values, so the sign, the exponent, three mantissa bits and one
    "is anything else set" bit are enough to pick the answer.
    """
    bits = np.ascontiguousarray(scaled_blocks, dtype=np.float32).ravel().view(np.uint32)
    sticky = ((bits & 0xFFFFF) != 0) & ((bits & 0x7FFFFFFC) != _FP4_QUARTER_BITS)
    return _FP4_NIBBLE_TABLE.take((bits >> 19) & ~np.uint32(1) | sticky)


#: float32 bits of 0.25. See the note in _quantize_fp4_storage_model.
_FP4_QUARTER_BITS = 0x3E800000


def _quantize_fp4_bitwise(scaled_blocks: np.ndarray) -> np.ndarray:
    """The FP4 quantization itself, one datum at a time in bit operations."""
    flat = scaled_blocks.astype(np.float32).ravel()
    ui32 = flat.view(np.uint32)
    sign = (ui32 >> 31) & 0x1
    exp_biased = (ui32 >> 23) & 0xFF
    mant = ui32 & 0x7FFFFF

    out = np.zeros_like(mant, dtype=np.uint8)

    is_nan = (exp_biased == 0xFF) & (mant != 0)
    is_inf = (exp_biased == 0xFF) & (mant == 0)
    is_zero = (exp_biased == 0) & (mant == 0)
    finite_nonzero = ~(is_nan | is_inf | is_zero)

    if np.any(is_inf):
        sat_vals = np.where(sign == 0, 0x7, 0xF).astype(np.uint8)
        out[is_inf] = sat_vals[is_inf]
    if np.any(is_zero):
        out[is_zero] = sign[is_zero].astype(np.uint8) << 3

    if np.any(finite_nonzero):
        exp_unbiased = exp_biased.astype(np.int32) - 127

        def _round_ties_to_even(
            input_mantissa: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            shift_out = 22  # 23 -> 1
            rounded_bits = input_mantissa & ((1 << shift_out) - 1)
            rounded_msb = (rounded_bits >> (shift_out - 1)) & 0x1
            rounded_lsbs = rounded_bits & ((1 << (shift_out - 1)) - 1)
            mantissa_lsb = (input_mantissa >> shift_out) & 0x1
            round_inc = (
                (rounded_msb == 1) & ((rounded_lsbs != 0) | (mantissa_lsb == 1))
            ).astype(np.uint32)
            new_mantissa = (input_mantissa >> shift_out) + round_inc
            mant_round = new_mantissa & 0x1
            expo_inc = new_mantissa >> 1
            return mant_round.astype(np.int32), expo_inc.astype(np.int32)

        mant_round, expo_inc = _round_ties_to_even(mant)
        elem_exp_unbiased = exp_unbiased + expo_inc

        subnormal = elem_exp_unbiased < 0
        if np.any(subnormal):
            mant_with_hb = mant | (1 << 23)
            shift = np.abs(exp_unbiased).astype(np.uint32)
            shift = np.minimum(shift, np.uint32(24))
            mant_exp_adjusted = mant_with_hb >> shift
            mant_round_sub, expo_inc_sub = _round_ties_to_even(mant_exp_adjusted)
            elem_exp_unbiased_sub = -1 + expo_inc_sub
            mant_round[subnormal] = mant_round_sub[subnormal]
            elem_exp_unbiased[subnormal] = elem_exp_unbiased_sub[subnormal]

        sat_mask = (elem_exp_unbiased > 2) | (
            (elem_exp_unbiased == 2) & (mant_round > 1)
        )
        sat_mask &= finite_nonzero
        if np.any(sat_mask):
            sat_vals = np.where(sign == 0, 0x7, 0xF).astype(np.uint8)
            out[sat_mask] = sat_vals[sat_mask]

        normal_mask = finite_nonzero & ~sat_mask
        if np.any(normal_mask):
            elem_exp_biased = elem_exp_unbiased + 1
            elem_bits = ((elem_exp_biased << 1) | (mant_round & 0x1)).astype(np.uint8)
            elem_bits |= sign.astype(np.uint8) << 3
            out[normal_mask] = elem_bits[normal_mask]

    return out


def _build_fp4_nibble_table() -> np.ndarray:
    """:func:`_quantize_fp4_bitwise` on one float32 per key.

    Key ``2 * top + sticky``: `top` is the upper twelve bits of the float32 and
    `sticky` says whether any of its lower twenty is set.
    """
    top = np.arange(1 << 12, dtype=np.uint32) << 20
    # For the "some lower bit is set" half of each pair, bit 19 stands in for
    # all twenty of them, because they all round the same way.
    representatives = np.stack([top, top | (1 << 19)], axis=1).reshape(-1)
    return _quantize_fp4_bitwise(representatives.view(np.float32))


_FP4_NIBBLE_TABLE = _build_fp4_nibble_table()


def _mxint_block_scale_and_quantize(
    tensor,
    num_faces,
    face_r_dim,
    *,
    elem_scale: int,
    elem_max: int,
    fmt_name: str,
    tile_count: int = 1,
):
    """
    Shared block-scale + symmetric quantization for MxInt formats.

    Computes the E8M0 shared exponent per block, then quantizes each scaled
    element to a signed int8 (the smaller-element formats clip to a narrower
    range via `elem_max` and reuse the int8 storage as a sign-extended carrier
    until the caller packs them at the actual bit width).

    Args:
      elem_scale: integer factor in `round(scaled * elem_scale)`. Reflects the
                  format's implicit 2^-k scale (64 for MxInt8's 2^-6;
                  4 for MxInt4's 2^-2; 1 for MxInt2's 2^0).
      elem_max:   symmetric clamp magnitude (127 for MxInt8; 7 for MxInt4;
                  1 for MxInt2).
      fmt_name:   for error messages only.

    Returns: (scales_e8m0 as np.uint8 array, shape (num_blocks,), int_values as
    np.int8 array, shape (num_blocks, 32)), covering all `tile_count` tiles.
    """
    fp32_array = tensor.cpu().to(torch.float32).numpy().flatten()
    elements_per_face = face_r_dim * FACE_C_DIM
    elements_per_tile = elements_per_face * num_faces
    elements_to_pack = elements_per_tile * tile_count
    assert len(fp32_array) >= elements_to_pack, (
        f"Tensor has {len(fp32_array)} elements, "
        f"need {elements_to_pack} for {num_faces} face(s) x {tile_count} tile(s)"
    )
    # Per tile, not in total: a block never spans two tiles.
    if elements_per_tile % MX_FORMAT_BLOCK_SIZE != 0:
        raise ValueError(
            f"{fmt_name} requires a block-aligned geometry: "
            f"elements_to_pack={elements_per_tile} is not a multiple of "
            f"MX_FORMAT_BLOCK_SIZE={MX_FORMAT_BLOCK_SIZE} "
            f"(face_r_dim={face_r_dim}, num_faces={num_faces})"
        )

    fp32_array = fp32_array[:elements_to_pack]
    num_blocks = len(fp32_array) // MX_FORMAT_BLOCK_SIZE
    blocks_raw = fp32_array.reshape(num_blocks, MX_FORMAT_BLOCK_SIZE)

    # Element-level NaN -> 0 (no NaN representation in MxInt).
    blocks = np.where(np.isnan(blocks_raw), 0.0, blocks_raw)

    # An MxInt element tops out just under 2, so the block scale is simply the
    # largest value's own power of two. Pass blocks_raw rather than blocks:
    # the all-NaN check needs to see the NaNs that were zeroed just above.
    scales_e8m0_array = _mx_shared_exponents(blocks_raw, elem_exp_max_unbiased=0)

    scales_e8m0 = scales_e8m0_array.astype(np.uint8)

    scale_factors = e8m0_scale_factors(scales_e8m0_array)

    # Scale blocks; saturate Inf to ±2.0 and replace NaN with 0 so that int
    # conversion below can't overflow.
    scaled_blocks = blocks / scale_factors[:, np.newaxis]
    scaled_blocks = np.nan_to_num(scaled_blocks, nan=0.0, posinf=2.0, neginf=-2.0)

    # Quantize: int_val = round(scaled * elem_scale), symmetric clamp.
    int_values = np.rint(scaled_blocks * float(elem_scale)).astype(np.int32)
    int_values = np.clip(int_values, -elem_max, elem_max).astype(np.int8)
    return scales_e8m0, int_values


def pack_mxint8(
    tensor,
    num_faces=4,
    face_r_dim=16,
    use_srcs: bool = False,
    dest_acc: bool = False,
):
    """
    Pack tensor into MxInt8 format (signed S1.6 elements with E8M0 block scale).

    MxInt8 uses 32-element blocks per OCP MX spec, each with:
    - 1 shared E8M0 scale (8 bits)
    - 32 signed-int8 elements (8 bits each), interpreted as 2's complement with
      an implicit 2^-6 scale. Range: ±127/64 ≈ ±1.984 (symmetric — the −2
      encoding 0x80 is left unused per OCP "preserve symmetry" guidance).

    Per OCP MX spec Section 5.3.4 and Tensix hardware documentation:
    - NaN element → 0 (MxInt has no NaN representation)
    - Inf element → saturating clamp (symmetric mode, no edge-mask -0)
    - Out-of-range after rounding → saturate to ±127

    Block-scale special cases match MxFp encoding:
    - All-NaN block → scale = 0xFF (unpacker NaNs the whole block: the gasket
      sets its NaN flag from the block exponent alone for MxInt, since an
      integer element cannot carry one)
    - Block with any Inf (else all-zero/Inf) → scale = 0xFE (max scale)
    """
    if use_srcs:
        raise NotImplementedError("use_srcs=True not yet implemented for pack_mxint8")
    return list(_pack_mxint8_tiles(tensor, num_faces, face_r_dim))


def _pack_mxint8_tiles(tensor, num_faces=4, face_r_dim=16, tile_count=1) -> bytes:
    """`tile_count` MxInt8 tiles in one pass, as the bytes a tile loop would give."""
    scales_e8m0, int_values = _mxint_block_scale_and_quantize(
        tensor,
        num_faces,
        face_r_dim,
        elem_scale=64,
        elem_max=127,
        fmt_name="pack_mxint8",
        tile_count=tile_count,
    )

    # Layout: [scales padded to 16B][int8 elements padded to 16B].
    return _mx_tile_layout(scales_e8m0, int_values, tile_count)


def pack_mxint4(
    tensor,
    num_faces=4,
    face_r_dim=16,
    use_srcs: bool = False,
    dest_acc: bool = False,
):
    """
    Pack tensor into MxInt4 format (signed S1.2 elements with E8M0 block scale).

    MxInt4 uses 32-element blocks, each with:
    - 1 shared E8M0 scale (8 bits)
    - 32 signed-int4 elements (4 bits each, 2 packed per byte), 2's complement
      with an implicit 2^-2 scale. Range: ±7/4 = ±1.75 (symmetric — the -8
      encoding 0b1000 is left unused).

    Element-pair layout per byte: low nibble = element at even index,
    high nibble = element at odd index (matches MxFp4 convention).

    Special-case handling (NaN→0 element, Inf→saturate, all-NaN/Inf block scale)
    mirrors pack_mxint8.
    """
    if use_srcs:
        raise NotImplementedError("use_srcs=True not yet implemented for pack_mxint4")
    return list(_pack_mxint4_tiles(tensor, num_faces, face_r_dim))


def _pack_mxint4_tiles(tensor, num_faces=4, face_r_dim=16, tile_count=1) -> bytes:
    """`tile_count` MxInt4 tiles in one pass, as the bytes a tile loop would give."""
    scales_e8m0, int_values = _mxint_block_scale_and_quantize(
        tensor,
        num_faces,
        face_r_dim,
        elem_scale=4,
        elem_max=7,
        fmt_name="pack_mxint4",
        tile_count=tile_count,
    )

    # Pack 2 nibbles per byte: low nibble = even index, high nibble = odd index.
    # int_values is signed int8 in [-7, +7]; mask to 4-bit 2's complement.
    nibbles = int_values.flatten().astype(np.uint8) & 0x0F
    packed_bytes = ((nibbles[1::2] & 0x0F) << 4) | (nibbles[0::2] & 0x0F)

    # Layout: [scales padded to 16B][packed nibbles padded to 16B].
    return _mx_tile_layout(scales_e8m0, packed_bytes, tile_count)


def pack_mxint2(
    tensor,
    num_faces=4,
    face_r_dim=16,
    use_srcs: bool = False,
    dest_acc: bool = False,
):
    """
    Pack tensor into MxInt2 format (signed S1.0 elements with E8M0 block scale).

    MxInt2 uses 32-element blocks, each with:
    - 1 shared E8M0 scale (8 bits)
    - 32 signed-int2 elements (2 bits each, 4 packed per byte), 2's complement
      with an implicit 2^0 scale. Range: ±1 (symmetric — the -2 encoding 0b10
      is left unused). Only three element values are representable: -1, 0, +1.

    Element-quad layout per byte (low bits to high): bits[1:0] = element at
    index i, bits[3:2] = i+1, bits[5:4] = i+2, bits[7:6] = i+3. This mirrors
    MxInt4's even-index-in-low convention extended to four elements.

    Special-case handling (NaN→0 element, Inf→saturate, all-NaN/Inf block scale)
    mirrors pack_mxint8.
    """
    if use_srcs:
        raise NotImplementedError("use_srcs=True not yet implemented for pack_mxint2")
    return list(_pack_mxint2_tiles(tensor, num_faces, face_r_dim))


def _pack_mxint2_tiles(tensor, num_faces=4, face_r_dim=16, tile_count=1) -> bytes:
    """`tile_count` MxInt2 tiles in one pass, as the bytes a tile loop would give."""
    scales_e8m0, int_values = _mxint_block_scale_and_quantize(
        tensor,
        num_faces,
        face_r_dim,
        elem_scale=1,
        elem_max=1,
        fmt_name="pack_mxint2",
        tile_count=tile_count,
    )

    # Pack 4 crumbs per byte: bits[1:0]=i, [3:2]=i+1, [5:4]=i+2, [7:6]=i+3.
    # int_values is signed int8 in [-1, +1]; mask to 2-bit 2's complement.
    crumbs = int_values.flatten().astype(np.uint8) & 0x03
    packed_bytes = (
        (crumbs[0::4] & 0x03)
        | ((crumbs[1::4] & 0x03) << 2)
        | ((crumbs[2::4] & 0x03) << 4)
        | ((crumbs[3::4] & 0x03) << 6)
    )

    # Layout: [scales padded to 16B][packed crumbs padded to 16B].
    return _mx_tile_layout(scales_e8m0, packed_bytes, tile_count)


#: Packers that take `tile_count` whole tiles in one call and return the bytes
#: the matching per-tile packer would produce back to back. Called as
#: ``fn(tensor, num_faces, face_r_dim, tile_count)``. The SrcS slice layout is
#: not covered: that one still goes tile by tile.
TILE_BATCH_PACKERS = {
    DataFormat.MxFp8R: lambda tensor, num_faces, face_r_dim, tile_count: (
        _pack_mxfp8_tiles(
            tensor,
            ml_dtypes.float8_e5m2,
            MX_FORMAT_MAX_NORMAL[DataFormat.MxFp8R],
            num_faces,
            face_r_dim,
            tile_count,
        )
    ),
    DataFormat.MxFp8P: lambda tensor, num_faces, face_r_dim, tile_count: (
        _pack_mxfp8_tiles(
            tensor,
            ml_dtypes.float8_e4m3fn,
            MX_FORMAT_MAX_NORMAL[DataFormat.MxFp8P],
            num_faces,
            face_r_dim,
            tile_count,
        )
    ),
    DataFormat.MxFp4: _pack_mxfp4_tiles,
    DataFormat.MxInt8: _pack_mxint8_tiles,
    DataFormat.MxInt4: _pack_mxint4_tiles,
    DataFormat.MxInt2: _pack_mxint2_tiles,
}
