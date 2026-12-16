# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Local V4.1 compression before the shared KV / index latent norm."""

from dataclasses import dataclass

import ttnn


@dataclass(frozen=True)
class CompressionPartial:
    """One unfinished pair owned by this sequence and source layer."""

    position: int
    value: ttnn.Tensor
    gate: ttnn.Tensor


@dataclass(frozen=True)
class CompressionResult:
    pooled: ttnn.Tensor | None
    positions: range
    partial: CompressionPartial | None


def pool_compression(
    values: ttnn.Tensor,
    gates: ttnn.Tensor | None = None,
    *,
    ratio: int,
    start: int,
    partial: CompressionPartial | None = None,
) -> CompressionResult:
    """Consume a nonempty [tokens, width] tiled projection starting at absolute token start.

    Ratio 1 passes values through by reference. Ratio 2 takes FP32 values and per-channel
    logits. Pass the returned partial back at the next start for the same source and sequence.
    Each completed row sits at its first token for RoPE. An unfinished pair alone returns
    no pooled tensor. The index projection consumes the same normalized latent as KV.
    """
    if type(start) is not int or start < 0 or type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("Expected a nonnegative start and compression ratio 1 or 2")
    if len(values.shape) != 2 or min(values.shape) < 1 or values.layout != ttnn.TILE_LAYOUT:
        raise ValueError("Expected nonempty tiled [tokens, width] values")
    rows, width = values.shape
    end = start + rows
    if ratio == 1:
        if gates is not None or partial is not None:
            raise ValueError("Ratio 1 has no gates or partial")
        return CompressionResult(values, range(start, end), None)

    if gates is None or gates.shape != values.shape or gates.layout != values.layout:
        raise ValueError("Expected one matching gate per value")
    if values.dtype != ttnn.float32 or gates.dtype != ttnn.float32:
        raise ValueError("Ratio 2 requires FP32 values and gates")
    if bool(start % 2) != (partial is not None):
        raise ValueError("Only odd starts require a partial")
    if partial is not None:
        if partial.position != start - 1 or any(
            tuple(t.shape) != (1, width) or t.dtype != values.dtype or t.layout != values.layout
            for t in (partial.value, partial.gate)
        ):
            raise ValueError("Expected a matching partial from the previous token")
        values = ttnn.concat([partial.value, values], dim=0)
        gates = ttnn.concat([partial.gate, gates], dim=0)

    positions = range(start - start % 2, end - end % 2, 2)
    count = len(positions)
    tail = None
    if end % 2:
        if count == 0:
            return CompressionResult(None, positions, CompressionPartial(start, values, gates))
        tail = CompressionPartial(end - 1, values[-1:, :], gates[-1:, :])
        values = values[: 2 * count, :]
        gates = gates[: 2 * count, :]

    def pairs(tensor: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        packed = ttnn.reshape(tensor, (count, 2 * width))
        return packed[:, :width], packed[:, width:]

    v0, v1 = pairs(values)
    g0, g1 = pairs(gates)
    peak = ttnn.maximum(g0, g1)
    a = ttnn.exp(ttnn.subtract(g0, peak))
    b = ttnn.exp(ttnn.subtract(g1, peak))
    denominator = ttnn.add(a, b)
    pooled = ttnn.add(ttnn.multiply(v0, ttnn.divide(a, denominator)), ttnn.multiply(v1, ttnn.divide(b, denominator)))
    return CompressionResult(pooled, positions, tail)
