# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU emulation of Tenstorrent block-float weights (bfloat8_b / bfloat4_b) for precision studies without a device.

A weight used as the B operand of y = x @ W ([K, N], tiled 32x32, faces 16x16) shares one 8-bit exponent per 16
consecutive values of a face row, i.e. per (k, 16 consecutive n). Mantissas keep 7 (bf8) or 3 (bf4) bits plus sign,
aligned to the block's max exponent. check_vs_ttnn() compares against ttnn's own host conversion.
"""
import torch


def quantize_rows16(w: torch.Tensor, mant_bits: int) -> torch.Tensor:
    """w [..., N] (N % 16 == 0): every 16 consecutive values along the last dim share an exponent."""
    shp = w.shape
    pad = (-shp[-1]) % 16
    if pad:
        return quantize_rows16(torch.nn.functional.pad(w.float(), (0, pad)), mant_bits)[..., : shp[-1]]
    x = w.float().reshape(-1, 16)
    amax = x.abs().amax(dim=1, keepdim=True)
    # shared exponent = exponent of the largest magnitude (floor(log2)), values aligned to it
    e = torch.floor(torch.log2(amax.clamp_min(1e-38)))
    # mantissa with `mant_bits` bits after the leading bit position: step = 2^(e - mant_bits + 1)
    step = torch.pow(2.0, e - (mant_bits - 1))
    q = torch.round(x / step)
    lim = 2**mant_bits - 1
    q = q.clamp(-lim, lim)
    out = q * step
    out[amax.expand_as(out) == 0] = 0
    return out.reshape(shp)


def bf8(w_kn: torch.Tensor) -> torch.Tensor:
    return quantize_rows16(w_kn, 7)


def bf4(w_kn: torch.Tensor) -> torch.Tensor:
    return quantize_rows16(w_kn, 3)


def quant_linear_weight(w_out_in: torch.Tensor, fmt: str) -> torch.Tensor:
    """HF nn.Linear weight [out, in] -> quantized as the device stores W = weight.T [in, out]."""
    if fmt in ("bf16", "fp32", None):
        return w_out_in.to(torch.bfloat16).float() if fmt == "bf16" else w_out_in.float()
    f = {"bf8": bf8, "bf4": bf4}[fmt]
    return f(w_out_in.float().t().contiguous()).t().contiguous()


def check_vs_ttnn():
    import ttnn

    torch.manual_seed(0)
    w = torch.randn(256, 512) * torch.exp(torch.randn(256, 1))
    for fmt, dt, f in (("bf8", ttnn.bfloat8_b, bf8), ("bf4", ttnn.bfloat4_b, bf4)):
        t = ttnn.from_torch(w, dtype=dt, layout=ttnn.TILE_LAYOUT)
        ref = ttnn.to_torch(t).float()
        mine = f(w)
        d = (ref - mine).abs()
        rel = d.max() / w.abs().max()
        print(f"{fmt}: exact={torch.equal(ref, mine)} frac_equal={(ref == mine).float().mean():.4f} maxrel={rel:.3e}")
        print("   rms err ttnn", ((ref - w) ** 2).mean().sqrt().item(), "mine", ((mine - w) ** 2).mean().sqrt().item())


if __name__ == "__main__":
    check_vs_ttnn()
