# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

# Peak host memory of the round trip is about 12.4 GiB (input, tilized copy, untilized output); keep some headroom.
_REQUIRED_HOST_MEMORY_BYTES = 16 * 1024**3


def _available_host_memory_bytes():
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def test_from_torch_large():
    # A 4 GiB bfloat16 host tensor through the host TILE tilize and untilize. Nightly only because of its size.
    available = _available_host_memory_bytes()
    if available is not None and available < _REQUIRED_HOST_MEMORY_BYTES:
        pytest.skip(f"needs about 16 GiB of free host memory, {available / 1024**3:.1f} GiB available")
    torch_x = torch.rand((2048, 1024, 32, 32), dtype=torch.bfloat16)
    # No intermediate name, so the host tile buffer can be released as soon as to_torch has untilized it.
    x_round_trip = ttnn.to_torch(ttnn.from_torch(torch_x, layout=ttnn.TILE_LAYOUT))
    assert torch.equal(torch_x, x_round_trip)
