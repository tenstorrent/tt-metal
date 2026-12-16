# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host codec for V4.1 served index keys (Frozen 554541d6bae, serving_contract.md P.39/P.44)."""

import torch


def pack_index_rows(values: torch.Tensor, scales: torch.Tensor, *, valid_rows: int) -> torch.Tensor:
    """Pack raw E4M3 bytes and FP32 scales from per_token_cast_to_fp8 on post-RoPE BF16 keys.

    Use round_scale_to_power_of_two=False. Frozen test_kv_layout._stock_rows takes
    the raw output because converting through floats can flush subnormals. The
    truncating Torch recipe in the serving notes differs from the stock cast.
    Only complete compressed positions carry a scale, even for a zero-valued key.
    """
    if values.device.type != "cpu" or values.dtype != torch.uint8 or values.ndim != 2 or values.size(1) != 128:
        raise ValueError("Expected CPU uint8 [rows, 128] raw E4M3 bytes")
    if scales.device.type != "cpu" or scales.dtype != torch.float32 or scales.shape != (len(values), 1):
        raise ValueError("Expected CPU FP32 [rows, 1] scales")
    if type(valid_rows) is not int or not 0 <= valid_rows <= len(values):
        raise ValueError("Expected valid_rows within the supplied rows")
    rows = torch.zeros((len(values), 192), dtype=torch.uint8, device="cpu")
    rows[:valid_rows, :128] = values[:valid_rows]
    rows[:valid_rows, 128:132] = scales[:valid_rows].contiguous().view(torch.uint8)
    return rows


def unpack_index_rows(rows: torch.Tensor, *, start: int, end: int) -> torch.Tensor:
    """Reconstruct index_keys.keys scoring values for compressed rows [start, end).

    Read the served bytes on every call, including after slot reuse. The FP32
    product rounds once to BFP8 (16 adjacent channels per shared exponent).
    Return those values as FP32, without the logical model's FP4 round trip.
    """
    if rows.device.type != "cpu" or rows.dtype != torch.uint8 or rows.ndim != 2 or rows.size(1) != 192:
        raise ValueError("Expected CPU uint8 [rows, 192] served keys")
    if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(rows):
        raise ValueError("Expected a range within the supplied rows")
    selected = rows[start:end]
    values = selected[:, :128].view(torch.float8_e4m3fn).float()
    scales = selected[:, 128:132].clone(memory_format=torch.contiguous_format).view(torch.float32)
    groups = (values * scales).unflatten(1, (8, 16))
    exponent = torch.frexp(groups.abs().amax(-1, keepdim=True)).exponent
    step = torch.ldexp(torch.ones_like(groups[..., :1]), exponent - 7)
    return ((groups / step).round().clamp(-127, 127) * step).flatten(1)
