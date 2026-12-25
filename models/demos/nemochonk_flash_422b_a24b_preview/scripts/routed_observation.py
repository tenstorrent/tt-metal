# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Retain the actual MoE picks, BF16 coefficients and output after a timed Galaxy call."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save

from ..tt.stage import CHUNK

_FIELDS = ("logical_topk_sha256", "router_weights_sha256", "output_sha256")


def _name(folder, layer, start):
    return Path(folder) / f"{start}-L{layer}.safetensors"


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


def _decode(ids, bits, actual, record):
    if (
        ids.shape != (CHUNK, 10)
        or ids.shape != bits.shape
        or ids.dtype != torch.long
        or bits.dtype != torch.long
        or actual.shape != (CHUNK, 5632)
        or actual.dtype != torch.float32
        or not torch.isfinite(actual).all()
    ):
        raise ValueError("Expected a full F1 route capture and MoE output")
    if any(_digest(t) != record[k] for t, k in zip((ids, bits, actual), _FIELDS, strict=True)):
        raise ValueError("Captured MoE tensors disagree with the timing record")
    if ids.min() < 0 or ids.max() >= 512 or (ids.sort().values.diff(dim=1) == 0).any():
        raise ValueError("Expected ten distinct checkpoint experts per token")
    weights = bits.to(torch.int16).view(torch.bfloat16).float()
    if bits.min() < 0 or bits.max() > 0xFFFF or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Invalid BF16 combine coefficient")
    return torch.zeros(CHUNK, 512, dtype=torch.float32).scatter_(1, ids, weights)


def capture(folder, record, ids, bits, actual):
    _decode(ids, bits, actual, record)
    output = actual.bfloat16()
    if not torch.equal(output.float(), actual):
        raise ValueError("Expected BF16 MoE output")
    path = _name(folder, record["layer"], record["start"])
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = save(
        dict(ids=ids.contiguous(), bits=bits.contiguous(), output=output.contiguous()),
        metadata={"source": record["source"]},
    )
    with path.open("xb") as f:
        f.write(data)


def load_observation(folder, log, layer, start, source):
    """Bind one optional capture to the independently recorded device row and CPU fixture."""
    matches = []
    with Path(log).open() as f:
        for line in f:
            if line.startswith("Flash block {"):
                r = json.loads(line.removeprefix("Flash block "))
                if r["block"] == "moe" and (r["layer"], r["start"]) == (layer, start):
                    matches.append(r)
    if len(matches) != 1 or matches[0]["source"] != source:
        raise ValueError("Expected one matching measured MoE call on these inputs")
    record = matches[0]
    with safe_open(_name(folder, layer, start), framework="pt") as f:
        if (f.metadata() or {}).get("source") != source or set(f.keys()) != {"bits", "ids", "output"}:
            raise ValueError("Unexpected route capture source or tensors")
        ids, bits, output = (f.get_tensor(k) for k in ("ids", "bits", "output"))
    if output.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 MoE output")
    actual = output.float()
    return _decode(ids, bits, actual, record), actual, record
