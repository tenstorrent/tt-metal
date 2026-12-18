# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""CPU reader for the original HF Inkling 2 Mini checkpoint, in native row order."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_E2M1 = torch.cat((_E2M1, -_E2M1))
_BYTES = torch.arange(256)
_PAIRS = torch.stack((_E2M1[_BYTES % 16], _E2M1[_BYTES // 16]), dim=-1)


def dequantize(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor | None = None,
    denominator: torch.Tensor | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize [expert, output, packed_input] in bounded chunks. Round only at the end."""
    n, rows, packed = weight.shape
    if amax is None:
        if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8 or denominator is not None:
            raise ValueError("Expected MXFP8 with E8M0 scales")
        width, block = packed, 32
    else:
        if weight.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn or denominator is None:
            raise ValueError("Expected packed NVFP4 with E4M3 scales and outer denominator")
        width, block = packed * 2, 16
        factors = amax.float() / denominator.float()
    if scale.shape != (n, rows, width // block) or width % block:
        raise ValueError(f"Scale shape {scale.shape} does not match {weight.shape} and block size {block}")

    out = torch.empty(n, rows, width, dtype=dtype)
    for start in range(0, n, 4):
        sl = slice(start, start + 4)
        scales = scale[sl].float()
        if amax is None:
            decoded = weight[sl].float().view(*scales.shape, block)
            decoded.mul_(torch.exp2(scales - 127).unsqueeze(-1))
        else:
            decoded = _PAIRS[weight[sl].long()].view(*scales.shape, block)
            decoded.mul_(scales.unsqueeze(-1)).mul_(factors[sl, None, None, None])
        out[sl].copy_(decoded.flatten(-2))
    return out


class Checkpoint:
    """Use names relative to model.llm. Expert rows in w13 alternate gate and up."""

    def __init__(self, snapshot_dir: str | Path):
        self.path = Path(snapshot_dir)
        self.config = json.loads((self.path / "config.json").read_text())["text_config"]
        index = json.loads((self.path / "model.safetensors.index.json").read_text())
        self.files = {
            k.removeprefix("model.llm."): self.path / v
            for k, v in index["weight_map"].items()
            if k.startswith("model.llm.")
        }

    def raw(self, name: str) -> torch.Tensor:
        with safe_open(self.files[name], framework="pt", device="cpu") as handle:
            return handle.get_tensor("model.llm." + name)

    def tensor(self, name: str, *, dtype: torch.dtype = torch.float32, experts: slice = slice(None)) -> torch.Tensor:
        """Return a single cast or dequantized tensor, optionally restricted to a range of experts."""
        weight = self.raw(name)
        if ".mlp.experts." not in name or not name.endswith("_weight"):
            return weight.to(dtype)
        scale = self.raw(name + "_scale")
        amax = denominator = None
        if name + "_amax" in self.files:
            amax = self.raw(name + "_amax")[experts]
            denominator = self.raw(name + "_outer_scale_denominator")
        return dequantize(weight[experts], scale[experts], amax, denominator, dtype=dtype)

    def layer(self, i: int, *, dtype: torch.dtype = torch.float32, experts: slice | None = slice(None)) -> dict:
        """Return one layer with relative names. Pass experts=None to omit expert matrices."""
        if not 0 <= i < self.config["num_hidden_layers"]:
            raise IndexError(i)
        prefix = f"layers.{i}."
        result = {}
        for name in self.files:
            if name.startswith(prefix):
                key = name.removeprefix(prefix)
                if key.startswith("mlp.experts."):
                    if experts is not None and key.endswith("_weight"):
                        result[key] = self.tensor(name, dtype=dtype, experts=experts)
                else:
                    result[key] = self.tensor(name, dtype=dtype)
        return result
