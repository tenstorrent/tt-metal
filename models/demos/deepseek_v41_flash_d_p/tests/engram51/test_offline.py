# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Independent cache decoding and traffic counts. Requires the CPU fixtures only."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from .oracle import CASES, N


@pytest.mark.skipif("ENGRAM51_RUN" not in os.environ, reason="Requires locally prepared Flash 1017 fixtures")
@pytest.mark.parametrize("layer,count", [(1, 384006168), (14, 384016682)])
def test_packed(layer: int, count: int) -> None:
    cache = Path(os.environ["C"])
    table = np.memmap(cache / f"1017-L{layer}.bin", dtype=np.uint8, mode="r", shape=(count, 272))
    nc = (count + 31) // 32
    for name, _, valid in CASES:
        fixture = torch.load(cache / f"{name}{layer}.pt", map_location="cpu", weights_only=True)
        indices = fixture["indices"]
        assert indices.shape == (valid, 24)
        raw = torch.from_numpy(table[indices.numpy()])
        exp = raw[:, :, :16].int() - 127 - 6
        data = raw[:, :, 16:].int()
        signed = torch.where(data >= 128, 128 - data, data)
        decoded = torch.ldexp(signed.reshape(valid, 24, 16, 16).float(), exp.unsqueeze(-1)).reshape(valid, -1)
        assert torch.equal(decoded, fixture["rows"][:valid].float())
        assert not fixture["rows"][valid:].any()
        assert fixture["ids"].shape == (N,)
        counts = torch.bincount(indices.flatten() // nc, minlength=32)
        print(layer, name, indices.numel(), "rows exact, min/max per owner", int(counts.min()), int(counts.max()))
