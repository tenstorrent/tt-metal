"""Packed store of on-grid BFP weights (GPTQ output) for DSv4.1 routed experts (jerrywang, local).

Per layer file layer_L.pt: {proj: {"codes": uint8 (E, K, N/2) two int4 codes per byte (low nibble first),
"exp": int8 (E, K, N/16) frexp exponent of each 16-output group's max, "mb": int8 (E,) mantissa bits (3 bfp4, 1 bfp2)}}
Values are logical device weights (K, N), gamma folded for w1/w3: q = code * 2^(exp - 1 - (mb - 1)).
"""
from __future__ import annotations

from pathlib import Path

import torch

MB = {2: 3, 1: 1}  # BitSculpt code -> mantissa bits


def pack(Q: torch.Tensor, fe: torch.Tensor) -> dict:
    E, K, N = Q.shape
    mb = torch.tensor([MB[int(c)] for c in fe], dtype=torch.int8)
    g = Q.reshape(E, K, N // 16, 16)
    amax = g.abs().amax(-1, keepdim=True)
    _, e = torch.frexp(amax)
    step = torch.ldexp(torch.ones_like(amax), e - 1 - (mb.view(E, 1, 1, 1).to(e.dtype) - 1))
    code = torch.round(g / step)
    code = torch.where(amax > 0, code, torch.zeros_like(code)).to(torch.int8)
    assert torch.equal(code.float() * step * (amax > 0), g), "values are not on the BFP grid"
    lim = (1 << mb.view(E, 1, 1, 1).long()) - 1
    assert (code.abs().long() <= lim).all()
    c = (code.reshape(E, K, N).to(torch.int16) & 0xF).to(torch.uint8)
    codes = c[..., 0::2] | (c[..., 1::2] << 4)
    return {"codes": codes, "exp": e.reshape(E, K, N // 16).to(torch.int8), "mb": mb}


def unpack_one(rec: dict, e: int) -> torch.Tensor:
    c = rec["codes"][e]
    K, N2 = c.shape
    lo = (c & 0xF).to(torch.int16)
    hi = (c >> 4).to(torch.int16)
    v = torch.stack([lo, hi], -1).reshape(K, N2 * 2)
    v = torch.where(v > 7, v - 16, v).float()
    mb = int(rec["mb"][e])
    ex = rec["exp"][e].to(torch.int32)
    step = torch.ldexp(torch.ones(ex.shape), ex - 1 - (mb - 1))
    return (v.reshape(K, -1, 16) * step.unsqueeze(-1)).reshape(K, N2 * 2)


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self._L, self._d = None, None

    def has(self, layer):
        return (self.root / f"layer_{layer}.pt").exists()

    def layer(self, layer):
        if self._L != layer:
            self._d = torch.load(self.root / f"layer_{layer}.pt")
            self._L = layer
        return self._d

    def logical(self, layer, e, proj):
        return unpack_one(self.layer(layer)[proj], e)

    def weight(self, layer, e, proj, gamma):
        """Checkpoint-order [out, in] fp32 weight whose device fold reproduces the stored grid values."""
        ql = self.logical(layer, e, proj)
        if proj in ("w1", "w3"):
            w = ql / gamma[:, None]
            # The device folds w * gamma in fp32 and rounds to the grid: keep |w * gamma| >= |q| so a one-ulp
            # shortfall never lowers a group's shared exponent.
            short = (w * gamma[:, None]).abs() < ql.abs()
            w = torch.where(short, torch.nextafter(w, torch.sign(w) * float("inf")), w)
            ql = w
        return ql.t().contiguous()
