# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reading MXFP8 and NVFP4 checkpoint tensors as bf16.

A quantized safetensors checkpoint stores a linear's weight with its scales under sibling keys. Dequantizing at load
time gives every consumer the plain ``<name>.weight`` keys and bf16 tensors of an unquantized checkpoint:

* MXFP8 linears: ``<name>.weight`` (float8_e4m3fn ``[N, K]``) + ``<name>.weight_scale_inv``
  (uint8 UE8M0 exponents ``[N, K/32]``, one per 32 consecutive K elements):
  ``w = fp8 * 2^(e - 127)``.
* NVFP4 linears (compressed-tensors ``nvfp4-pack-quantized``): ``<name>.weight_packed``
  (uint8 ``[N, K/2]``, two E2M1 codes per byte, element ``2j`` in the low nibble and ``2j+1`` in the
  high nibble) + ``<name>.weight_scale`` (float8_e4m3fn ``[N, K/16]``) + ``<name>.weight_global_scale``
  (fp32 scalar): ``w = e2m1 * scale / global_scale``. ``input_global_scale`` is the activation scale
  of the W4A4 kernels and is not needed for the weights.

``SafetensorsWeights`` reads a sharded safetensors checkpoint through these decoders; it also returns the
checkpoint's unquantized tensors, cast to the same dtype.

Pure torch (no ttnn; safetensors is imported when a reader is created) so host code and tests can import it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable, Iterator

import torch

MXFP8_BLOCK_SIZE = 32
NVFP4_GROUP_SIZE = 16

# E2M1 code -> value; bit 3 is the sign.
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

MXFP8_SCALE_SUFFIX = "weight_scale_inv"
NVFP4_PACKED_SUFFIX = "weight_packed"
NVFP4_SCALE_SUFFIX = "weight_scale"
NVFP4_GLOBAL_SCALE_SUFFIX = "weight_global_scale"
# Scale / auxiliary tensors that are consumed by dequantization (or unused) and never reach the model.
AUX_SUFFIXES = (
    MXFP8_SCALE_SUFFIX,
    NVFP4_SCALE_SUFFIX,
    NVFP4_GLOBAL_SCALE_SUFFIX,
    "input_global_scale",
)


def dequant_mxfp8(weight: torch.Tensor, scale_inv: torch.Tensor, block_size: int = MXFP8_BLOCK_SIZE) -> torch.Tensor:
    """float8_e4m3fn ``[N, K]`` + UE8M0 uint8 ``[N, K/block]`` -> bf16 ``[N, K]``."""
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"MXFP8 weight must be float8_e4m3fn, got {weight.dtype}")
    if scale_inv.dtype != torch.uint8:
        raise ValueError(f"MXFP8 scale must be uint8 (UE8M0), got {scale_inv.dtype}")
    n, k = weight.shape
    if k % block_size or tuple(scale_inv.shape) != (n, k // block_size):
        raise ValueError(f"MXFP8 scale shape {tuple(scale_inv.shape)} does not match weight {(n, k)} / {block_size}")
    scale = torch.exp2(scale_inv.to(torch.float32) - 127.0).unsqueeze(-1)
    out = weight.to(torch.float32).view(n, k // block_size, block_size) * scale
    return out.view(n, k).to(torch.bfloat16)


def unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """uint8 ``[..., K/2]`` -> fp32 ``[..., K]`` (low nibble first)."""
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed E2M1 must be uint8, got {packed.dtype}")
    table = torch.tensor(E2M1_VALUES, dtype=torch.float32)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)
    return table[codes.long()]


def dequant_nvfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    group_size: int = NVFP4_GROUP_SIZE,
) -> torch.Tensor:
    """uint8 ``[N, K/2]`` + float8_e4m3fn ``[N, K/group]`` + fp32 scalar -> bf16 ``[N, K]``."""
    if scale.dtype != torch.float8_e4m3fn:
        raise ValueError(f"NVFP4 block scale must be float8_e4m3fn, got {scale.dtype}")
    if global_scale.numel() != 1:
        raise ValueError(f"NVFP4 global scale must be a scalar, got shape {tuple(global_scale.shape)}")
    n, k = packed.shape[0], packed.shape[1] * 2
    if k % group_size or tuple(scale.shape) != (n, k // group_size):
        raise ValueError(f"NVFP4 scale shape {tuple(scale.shape)} does not match weight {(n, k)} / {group_size}")
    values = unpack_e2m1(packed).view(n, k // group_size, group_size)
    block_scale = scale.to(torch.float32).unsqueeze(-1) / global_scale.to(torch.float32).reshape(())
    return (values * block_scale).view(n, k).to(torch.bfloat16)


def is_aux_key(key: str) -> bool:
    """True for scale / activation-scale tensors that dequantization consumes."""
    return key.rpartition(".")[2] in AUX_SUFFIXES


def plain_key(key: str) -> str:
    """The model-facing name of a checkpoint key (``x.weight_packed`` -> ``x.weight``)."""
    base, _, suffix = key.rpartition(".")
    return f"{base}.weight" if suffix == NVFP4_PACKED_SUFFIX else key


def checkpoint_key_for(name: str, has: Callable[[str], bool]) -> str:
    """The checkpoint key that holds model weight ``name`` (inverse of ``plain_key``)."""
    if not has(name) and name.endswith(".weight"):
        packed = name[: -len("weight")] + NVFP4_PACKED_SUFFIX
        if has(packed):
            return packed
    return name


def load_plain(key: str, get: Callable[[str], torch.Tensor]) -> torch.Tensor:
    """Read checkpoint ``key`` (never an aux key) and return the model-facing tensor, dequantized to
    bf16 when it is quantized. ``get`` reads any checkpoint key (its scales may live in another shard)."""
    base = key.rpartition(".")[0] + "."
    if key.endswith("." + NVFP4_PACKED_SUFFIX):
        return dequant_nvfp4(get(key), get(base + NVFP4_SCALE_SUFFIX), get(base + NVFP4_GLOBAL_SCALE_SUFFIX))
    tensor = get(key)
    if tensor.dtype == torch.float8_e4m3fn:
        return dequant_mxfp8(tensor, get(base + MXFP8_SCALE_SUFFIX))
    return tensor


def iter_dequantized(keys: Iterable[str], get: Callable[[str], torch.Tensor]) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(plain_key, tensor)`` for every non-aux key in ``keys``, one tensor at a time."""
    for key in keys:
        if not is_aux_key(key):
            yield plain_key(key), load_plain(key, get)


class SafetensorsWeights:
    """Lazy, mmap-backed accessor over a sharded safetensors checkpoint whose names carry ``prefix``. Quantized
    (MXFP8 / NVFP4) weights are dequantized on read and answer to their plain ``.weight`` name (``load_plain``)."""

    def __init__(self, model_path, prefix: str = "", dtype: torch.dtype = torch.float32):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.model_path = Path(model_path)
        self.prefix = prefix
        self.dtype = dtype
        index_path = self.model_path / "model.safetensors.index.json"
        self.weight_map = json.loads(index_path.read_text())["weight_map"]
        self._handles: dict = {}

    def _handle(self, shard: str):
        h = self._handles.get(shard)
        if h is None:
            h = self._handles[shard] = self._safe_open(str(self.model_path / shard), framework="pt")
        return h

    def raw(self, key: str) -> torch.Tensor:
        """The tensor stored under checkpoint ``key`` (prefix included), as stored."""
        return self._handle(self.weight_map[key]).get_tensor(key)

    def _key(self, name: str) -> str:
        return checkpoint_key_for(self.prefix + name, self.weight_map.__contains__)

    def has(self, name: str) -> bool:
        return self._key(name) in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        return load_plain(self._key(name), self.raw).to(self.dtype)
