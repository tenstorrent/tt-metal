# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Seeded, reproducible input generation per device format.

Usage: imported by compare.py / timing.py / case files; `python cmp_inputs.py` runs the offline self-test.

An input spec is a dict:
  {"shape": [1, 1, 256, 256], "dtype": "bfloat16",
   "dist": "normal" | "uniform" | "lognormal" | "constant" | "arange" | "reduce_scaler" | "recip_table" | <preset>,
   "params": {...},                      # mean/std, lo/hi, value, ... (defaults below)
   "special": {"fraction": 0.01, "values": ["nan", "inf", "-inf", "zero", "-zero", "denorm", "max", "-max"]}}
recip_table: a float32 tensor whose TILE-layout words read in L1 order (tile by tile, face by face, row by row) are
1/1, 1/2, 1/3, ... (IEEE float32 divisions): a reciprocal lookup table a kernel reads by address (Welford).
Presets (realistic ranges): activation = normal(0, 1); weight = normal(0, 0.02); positive = uniform(0.1, 4);
logits = normal(0, 3); small = normal(0, 1e-3); unit = uniform(-1, 1).
reduce_scaler: tt-metal's reduce scaler tile (prepare_reduce_scaler): row 0 of every 16x16 face = params.value, the
rest 0 (shape [.., 32k, 32m]).
dtype names: bfloat16 (= float16_b, bf16), bfloat8_b (= bfp8_b), bfloat4_b (= bfp4_b), float32 (= fp32), plus
uint32/int32/uint16/uint8 (dist must give integers: randint).

Seed: input i of a comparison draws from torch.Generator seeded with seed * 1000 + i (and special values from
seed * 1000 + 500 + i), on the CPU in float32, so the same (seed, spec) gives the same host tensor on any box.
The device-format quantization (e.g. bfp8_b shared exponents) happens in ttnn.from_torch and is identical for
A and B because both sides read the same device tensors; the quantized values are hashed into the JSON.
"""
from __future__ import annotations

import hashlib

import torch

DTYPE_ALIASES = {
    "bfloat16": "bfloat16",
    "float16_b": "bfloat16",
    "bf16": "bfloat16",
    "bfloat8_b": "bfloat8_b",
    "bfp8_b": "bfloat8_b",
    "bf8": "bfloat8_b",
    "bfloat4_b": "bfloat4_b",
    "bfp4_b": "bfloat4_b",
    "float32": "float32",
    "fp32": "float32",
    "uint32": "uint32",
    "int32": "int32",
    "uint16": "uint16",
    "uint8": "uint8",
}
# Bytes per 32x32 tile in each device format.
TILE_BYTES = {
    "bfloat16": 2048,
    "bfloat8_b": 1088,
    "bfloat4_b": 576,
    "float32": 4096,
    "uint32": 4096,
    "int32": 4096,
    "uint16": 2048,
    "uint8": 1024,
}
PRESETS = {
    "activation": ("normal", {"mean": 0.0, "std": 1.0}),
    "weight": ("normal", {"mean": 0.0, "std": 0.02}),
    "positive": ("uniform", {"lo": 0.1, "hi": 4.0}),
    "logits": ("normal", {"mean": 0.0, "std": 3.0}),
    "small": ("normal", {"mean": 0.0, "std": 1e-3}),
    "unit": ("uniform", {"lo": -1.0, "hi": 1.0}),
}
SPECIALS = {
    "nan": float("nan"),
    "inf": float("inf"),
    "-inf": float("-inf"),
    "zero": 0.0,
    "-zero": -0.0,
    "denorm": 1e-40,
    "max": 3.0e38,
    "-max": -3.0e38,
    "bf16_max": 3.3895e38,
    "one": 1.0,
}


def canon_dtype(name: str) -> str:
    try:
        return DTYPE_ALIASES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}; known {sorted(DTYPE_ALIASES)}") from None


def _recip_table(shape: list[int]) -> torch.Tensor:
    """Host tensor whose tilized words, in L1 order, are 1/(i + 1)."""
    *lead, h, w = shape
    if h % 32 or w % 32:
        raise ValueError(f"recip_table: shape {shape} must be whole 32x32 tiles")
    n = int(torch.tensor(shape).prod())
    vals = torch.ones(n, dtype=torch.float32) / torch.arange(1, n + 1, dtype=torch.float32)
    r = torch.arange(h).reshape(h, 1)
    c = torch.arange(w).reshape(1, w)
    tile = (r // 32) * (w // 32) + c // 32
    face = ((r % 32) // 16) * 2 + (c % 32) // 16
    word = tile * 1024 + face * 256 + (r % 16) * 16 + c % 16
    lead_n = n // (h * w)
    idx = torch.arange(lead_n).reshape(lead_n, 1, 1) * (h * w) + word.reshape(1, h, w)
    return vals[idx].reshape(shape)


def generate(spec: dict, seed: int, index: int) -> torch.Tensor:
    """Host tensor (float32, or int32 for integer formats) for input `index` of a comparison."""
    shape = [int(s) for s in spec["shape"]]
    dtype = canon_dtype(spec.get("dtype", "bfloat16"))
    dist = spec.get("dist", "activation")
    params = dict(spec.get("params") or {})
    if dist in PRESETS:
        d, p = PRESETS[dist]
        dist, params = d, {**p, **params}
    g = torch.Generator().manual_seed(seed * 1000 + index)
    if dist == "normal":
        x = torch.randn(shape, generator=g) * float(params.get("std", 1.0)) + float(params.get("mean", 0.0))
    elif dist == "uniform":
        lo, hi = float(params.get("lo", -1.0)), float(params.get("hi", 1.0))
        x = torch.rand(shape, generator=g) * (hi - lo) + lo
    elif dist == "lognormal":
        x = torch.exp(torch.randn(shape, generator=g) * float(params.get("sigma", 1.0)) + float(params.get("mu", 0.0)))
    elif dist == "constant":
        x = torch.full(shape, float(params.get("value", 1.0)))
    elif dist == "arange":
        x = torch.arange(int(torch.tensor(shape).prod())).reshape(shape).float() * float(
            params.get("step", 1.0)
        ) + float(params.get("start", 0.0))
    elif dist == "reduce_scaler":
        x = torch.zeros(shape)
        x[..., ::16, :] = float(params.get("value", 1.0))
    elif dist == "recip_table":
        x = _recip_table(shape)
    elif dist == "randint":
        x = torch.randint(int(params.get("lo", 0)), int(params.get("hi", 100)), shape, generator=g, dtype=torch.int32)
    else:
        raise ValueError(
            f"unknown dist {dist!r}; use normal/uniform/lognormal/constant/arange/reduce_scaler/randint or a preset "
            f"{sorted(PRESETS)}"
        )
    if dtype in ("uint32", "int32", "uint16", "uint8") and x.dtype != torch.int32:
        x = x.round().to(torch.int32)
    sp = spec.get("special")
    if sp:
        frac = float(sp.get("fraction", 0.01))
        values = [SPECIALS[v] if isinstance(v, str) else float(v) for v in sp.get("values", ["zero"])]
        gs = torch.Generator().manual_seed(seed * 1000 + 500 + index)
        n = x.numel()
        k = max(1, int(round(frac * n))) if frac > 0 else 0
        pos = torch.randperm(n, generator=gs)[:k]
        flat = x.reshape(-1).clone().float()
        vals = torch.tensor(values, dtype=torch.float32)
        flat[pos] = vals[torch.arange(k) % len(values)]
        x = flat.reshape(shape)
    return x.contiguous()


def sha256_tensor(t: torch.Tensor) -> str:
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy().tobytes()
    else:
        raw = t.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _selftest() -> None:
    s = {"shape": [2, 64, 64], "dtype": "bf16", "dist": "activation"}
    a, b = generate(s, 42, 0), generate(s, 42, 0)
    assert torch.equal(a, b) and not torch.equal(a, generate(s, 42, 1)) and not torch.equal(a, generate(s, 43, 0))
    sp = generate({**s, "special": {"fraction": 0.01, "values": ["nan", "inf", "-inf", "zero"]}}, 42, 0)
    assert int(torch.isnan(sp).sum()) > 0 and int(torch.isinf(sp).sum()) > 0
    w = generate({"shape": [256, 256], "dist": "weight"}, 1, 0)
    assert abs(float(w.std()) - 0.02) < 0.002
    p = generate({"shape": [256, 256], "dist": "positive"}, 1, 0)
    assert float(p.min()) >= 0.1
    print("cmp_inputs self-test OK", sha256_tensor(a)[:12])


if __name__ == "__main__":
    _selftest()
