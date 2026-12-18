"""Checkpoint access for NemoChonk-Nano (Mistral consolidated format): block table and weights at deployed values.

Deployed values (ARCH.md §7): BF16 linears with a `qscale_weight` are rounded to fp8 e4m3 per 1x32 block
(`W = e4m3_RNE(clamp(W/s, +-448)) * s`); routed experts are MXFP4 (e2m1, even element in the low nibble, e8m0 scale
per 32 inputs); everything else is BF16 as stored. All returned tensors are fp32 torch tensors in the checkpoint's
[out, in] orientation unless noted.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

import torch
from safetensors import safe_open

CKPT = os.environ.get(
    "NEMOCHONK_CKPT",
    "/home/ttuser/bringup-nemochonk-claude/hf/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/"
    "734979ee6f2e51b194a223139ce58b00f7a6dde2",
)
CACHE = os.environ.get("NEMOCHONK_CACHE", "/home/ttuser/bringup-nemochonk-claude/cache")

D = 3072
VOCAB = 262144
EPS = 1e-5
STREAMS = 3
MAX_FORGET = 0.1


@dataclass(frozen=True)
class Block:
    idx: int  # block index 0..39
    mixer: str  # "gdp" | "mqa"
    ffn: str  # "none" | "dense" | "moe"
    mixer_sub: int  # sublayer index of the mixer (weights layers.<mixer_sub>.attention.*)
    ffn_sub: int | None  # sublayer index holding the FFN weights (== mixer_sub for MoE blocks)


@lru_cache(None)
def params() -> dict:
    return json.load(open(os.path.join(CKPT, "params.json")))


@lru_cache(None)
def blocks() -> tuple[Block, ...]:
    pat = params()["hybrid_layer_pattern"]
    out = []
    for i, c in enumerate(pat):
        if c in "M*":
            out.append([("gdp" if c == "M" else "mqa"), "none", i, None])
        else:
            b = out[-1]
            b[1] = "dense" if c == "-" else "moe"
            b[3] = i if c == "-" else b[2]
    return tuple(Block(j, m, f, ms, fs) for j, (m, f, ms, fs) in enumerate(out))


@lru_cache(None)
def _index() -> dict:
    return json.load(open(os.path.join(CKPT, "consolidated.safetensors.index.json")))["weight_map"]


_handles: dict = {}


def _h(fname):
    if fname not in _handles:
        _handles[fname] = safe_open(os.path.join(CKPT, fname), "pt")
    return _handles[fname]


def has(name: str) -> bool:
    return name in _index()


def raw(name: str) -> torch.Tensor:
    """The stored tensor, as stored (bf16 / f32 / u8)."""
    return _h(_index()[name]).get_tensor(name)


_E4M3_MAX = 448.0


def fp8_round(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Deployed MXFP8 weight: e4m3 RNE of w/s per 1x32 block, times s. w [out,in] fp32, s [out,in/32] (powers of 2)."""
    out, inn = w.shape
    sb = s.float().repeat_interleave(inn // s.shape[1], dim=1)
    q = (w.float() / sb).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).float()
    return q * sb


def linear(name: str, deployed: bool = True) -> torch.Tensor:
    """A linear weight `<name>.weight` [out, in] in fp32 at deployed precision (fp8-rounded if it has a qscale)."""
    w = raw(name + ".weight").float()
    if deployed and has(name + ".qscale_weight"):
        w = fp8_round(w, raw(name + ".qscale_weight"))
    return w


_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def mxfp4(name: str) -> torch.Tensor:
    """Dequantized MXFP4 expert weight `<name>` (e.g. layers.5.experts.7.w1) [out, in] fp32."""
    packed = raw(name + ".weight")  # u8 [out, in/2]
    scale = raw(name + ".weight_scale")  # u8 [out, in/32]
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    codes = torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], packed.shape[1] * 2)
    vals = _E2M1[codes]
    exp = scale.float().sub(127).exp2().repeat_interleave(32, dim=1)
    return vals * exp


def vec(name: str) -> torch.Tensor:
    return raw(name).float()


def sub(block: Block, which: str) -> str:
    """Prefix for a block's weights: which in {'mixer', 'ffn'}."""
    s = block.mixer_sub if which == "mixer" else block.ffn_sub
    return f"layers.{s}."


if __name__ == "__main__":
    for b in blocks():
        print(b)
