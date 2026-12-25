# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint access for the NemoChonk-Flash CPU reference.

The checkpoint is Mistral-native (`consolidated-000NN-of-00013.safetensors`, names like
`layers.<sublayer>.attention.wq.weight`). Router biases are FP32, other float tensors are BF16; routed experts are MXFP4 (uint8 E2M1 pairs,
even element in the low nibble, plus a uint8 E8M0 scale per 32 inputs).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from .config import load_config

# OCP MX E2M1 values by 4-bit code, sign in the high bit (the checkpoint's modeling code, _E2M1_VALUES).
_E2M1 = torch.tensor(
    (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0), dtype=torch.float32
)


def _byte_table() -> torch.Tensor:
    """int32 [256]: both nibbles of a byte decoded to bf16 bit patterns, the low nibble (the even element) in the low
    half, so ``table[byte].view(bfloat16)`` yields (even, odd) in memory order. Every E2M1 value is exact in bf16."""
    b = torch.arange(256)
    pair = torch.stack((_E2M1[b & 0xF], _E2M1[b >> 4]), -1).to(torch.bfloat16).contiguous()  # [256, 2]
    return pair.view(torch.int32).reshape(256).clone()


_BYTE_TABLE = _byte_table()


def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:
    """E8M0 (uint8 biased exponent) -> fp32 2**(e - 127); 255 is NaN."""
    e = scale.to(torch.int32)
    out = torch.exp2((e - 127).to(torch.float32))
    return torch.where(e == 255, torch.full_like(out, float("nan")), out)


def dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """MXFP4 [..., N, K/2] uint8 + E8M0 [..., N, K/32] -> [..., N, K] in ``dtype``.

    Bit-identical to the checkpoint's ``dequantize_mxfp4`` (fp32 value x fp32 scale, then cast), about 5x faster:
    a byte -> bf16-pair table instead of two int64 nibble lookups."""
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise TypeError("MXFP4 requires uint8 codes and uint8 E8M0 scales")
    if packed.ndim < 2 or packed.shape[-1] % 16 or scale.shape != (*packed.shape[:-1], packed.shape[-1] // 16):
        raise ValueError("Expected one E8M0 scale per 32 input values")
    if torch.any(scale == 255):
        raise ValueError("Invalid E8M0 scale 255")
    lead = packed.shape[:-1]
    k = packed.shape[-1] * 2
    vals = _BYTE_TABLE.index_select(0, packed.reshape(-1).to(torch.int32)).view(torch.bfloat16)
    vals = vals.reshape(*scale.shape, 32).float() * e8m0_to_float(scale).unsqueeze(-1)
    return vals.reshape(*lead, k).to(dtype)


class Checkpoint:
    """Lazy reader over the consolidated shards: ``ckpt[name]`` loads one tensor (in its stored dtype)."""

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        index = self.path / "consolidated.safetensors.index.json"
        if not index.exists():
            index = self.path / "model.safetensors.index.json"
        self.weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
        self._files: dict[str, object] = {}
        self.config = load_config(self.path)

    def _file(self, shard: str):
        f = self._files.get(shard)
        if f is None:
            f = self._files[shard] = safe_open(str(self.path / shard), framework="pt")
        return f

    def __contains__(self, name: str) -> bool:
        return name in self.weight_map

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._file(self.weight_map[name]).get_tensor(name)

    def get(self, name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = self[name]
        return t if dtype is None or not t.is_floating_point() else t.to(dtype)

    def close(self) -> None:
        self._files.clear()


def mem_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class RoutedExperts:
    """One MoE layer's 512 routed experts: w1 [E, F, L] (latent -> expert hidden), w2 [E, L, F].

    ``dense=True`` dequantizes every expert once at load into ``dtype`` (bf16: 22.5 GB per layer, exact);
    ``dense=False`` keeps the MXFP4 bytes (6 GB per layer) and dequantizes an expert when it is used, for runs over
    more MoE layers than host memory holds dequantized."""

    def __init__(self, ckpt: Checkpoint, prefix: str, n_experts: int, dtype: torch.dtype, dense: bool) -> None:
        self.dtype, self.dense, self.n = dtype, dense, n_experts
        names = [
            f"{prefix}.experts.{e}.{w}.{p}"
            for e in range(n_experts)
            for w in ("w1", "w2")
            for p in ("weight", "weight_scale")
        ]
        missing = [n for n in names if n not in ckpt]
        if missing:
            raise KeyError(f"{len(missing)} routed-expert tensors missing, e.g. {missing[:2]}")
        self.ckpt, self.prefix = ckpt, prefix
        if dense:
            self.w1 = self.w2 = None
            batch = 32
            for e0 in range(0, n_experts, batch):
                es = range(e0, min(e0 + batch, n_experts))
                for w in ("w1", "w2"):
                    pk = torch.stack([ckpt[f"{prefix}.experts.{e}.{w}.weight"] for e in es])
                    sc = torch.stack([ckpt[f"{prefix}.experts.{e}.{w}.weight_scale"] for e in es])
                    deq = dequantize_mxfp4(pk, sc, dtype)
                    if getattr(self, w) is None:
                        setattr(self, w, torch.empty(n_experts, *deq.shape[1:], dtype=dtype))
                    getattr(self, w)[e0 : e0 + len(es)] = deq

    def weight(self, e: int, w: str) -> torch.Tensor:
        if self.dense:
            return (self.w1 if w == "w1" else self.w2)[e]
        name = f"{self.prefix}.experts.{e}.{w}"
        pk, sc = self.ckpt[name + ".weight"], self.ckpt[name + ".weight_scale"]
        return dequantize_mxfp4(pk, sc, self.dtype)
