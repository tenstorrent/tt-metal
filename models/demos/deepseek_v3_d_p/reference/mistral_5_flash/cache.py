# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Content-addressed CPU controls for repeated device tests."""

import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .golden import cpu_math


def update_tensor(digest, tensor):
    digest.update(f"{tensor.dtype} {tuple(tensor.shape)} ".encode())
    digest.update(tensor.detach().contiguous().view(torch.uint8).numpy())


def cached_reference(folder, base, inputs, names, compute):
    """Cache only CPU outputs. Recompute when inputs, weights, recipe or math settings change."""
    digest = base.copy()
    digest.update(str(cpu_math()).encode())
    for tensor in inputs:
        update_tensor(digest, tensor)
    path = folder / f"{digest.hexdigest()}.safetensors"

    def checksum(values):
        check = digest.copy()
        for value in values:
            update_tensor(check, value)
        return check.hexdigest()

    if path.is_file():
        with safe_open(path, framework="pt") as file:
            if set(file.keys()) != set(names):
                raise ValueError(f"Invalid cached reference keys in {path}")
            values = tuple(file.get_tensor(name) for name in names)
            if (file.metadata() or {}).get("checksum") != checksum(values):
                raise ValueError(f"Invalid cached reference checksum in {path}")
            return values

    values = compute()
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging) / path.name
        save_file(dict(zip(names, values, strict=True)), tmp, metadata={"checksum": checksum(values)})
        tmp.replace(path)
    return values
