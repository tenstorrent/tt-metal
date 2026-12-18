# SPDX-License-Identifier: Apache-2.0
"""CPU feasibility probe for reading one MXFP4 block as two lossless Blackhole operands."""

import argparse
import time

import torch

from . import fp32


def components(packed, scales):
    """Return BFP4_B and BFP2_B tiles in [output tile, K tile, bytes] order."""
    rows, k = scales.shape
    assert rows % 32 == 0 and packed.shape == (rows, k * 16)
    assert scales.min() >= 2 and scales.max() <= 252
    assert packed.dtype == scales.dtype == torch.uint8
    # Mantissas are signed magnitudes. Do not encode negative zero.
    codes = torch.arange(256)
    high = torch.tensor((0, 0, 1, 1, 2, 3, 4, 6))
    low = torch.tensor((0, 1, 0, 1, 0, 0, 0, 0))

    def lut(values, width):
        signed = torch.cat((values, values | (values.ne(0).long() << (width - 1))))
        return (signed[codes & 15] | (signed[codes >> 4] << width)).byte()

    # Split each 32-input group into the left and right face rows.
    n = rows // 32
    index = packed.view(n, 2, 16, k, 2, 8).permute(0, 3, 1, 4, 2, 5).reshape(n, k, 512).long()
    exp = scales.view(n, 2, 16, k).permute(0, 3, 1, 2).unsqueeze(3).expand(n, k, 2, 2, 16).reshape(n, k, 64)
    a = lut(high, 4)[index]
    b = lut(low, 2)[index]
    return torch.cat([exp + 2, a], -1), torch.cat([exp - 1, b[..., ::2] | (b[..., 1::2] << 4)], -1)


def restore(tiles, bits):
    """Apply the TT sign, shared exponent and implicit-bit normalization independently."""
    n, k, size = tiles.shape
    assert size == 64 + 128 * bits
    exponents = tiles[..., :64].int() - 127 - (bits - 2)
    values = tiles[..., 64:, None].int() >> torch.arange(0, 8, bits, dtype=torch.int32)
    values = values.reshape(n, k, 64, 16)
    mantissa = values & ((1 << (bits - 1)) - 1)
    signed = torch.where(values & (1 << (bits - 1)) != 0, -mantissa, mantissa)
    x = torch.ldexp(signed.float(), exponents[..., None])
    return x.view(n, k, 2, 2, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(32 * n, 32 * k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ckpt = fp32.Checkpoint(fp32.snapshot_path())
    values = hits = 0
    power = residual = 0.0
    start = time.monotonic()
    for i, kind in enumerate(ckpt.config["hybrid_layer_pattern"][1:]):
        if kind != "E":
            continue
        for side in (1, 2):
            name = f"layers.{i}.experts.{args.expert}.w{side}.weight"
            data, scale = ckpt.raw(name), ckpt.raw(name + "_scale")
            h, l = components(data, scale)
            high, low = restore(h, 4), restore(l, 2)
            full = fp32.unpack(data, scale)
            assert torch.equal(high + low, full)
            power += full.square().sum().item()
            residual += low.square().sum().item()
            hits += low.count_nonzero().item()
            values += full.numel()
    print(
        "checked",
        values,
        "signed half-units",
        hits,
        "relative residual",
        (residual / power) ** 0.5,
        "seconds",
        time.monotonic() - start,
    )


if __name__ == "__main__":
    main()
