# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Soundness of validate()'s Refinement-1 fast paths.

validate() short-circuits when the input's TensorSpec equals the last spec that
passed the full checks, and keys its per-cell verdict cache on enum identities.
Neither may let an unsupported input through right after a supported one: each
refusal below is preceded by a supported call that primes the fast path.
"""

import torch

import ttnn
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.g6_empty_like import g6_empty_like

SHAPE = (1, 1, 1, 5120)


def _device_tensor(device, shape=SHAPE, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )


def test_fastpath_does_not_pass_unsupported(device, expect_error):
    good = _device_tensor(device)
    bad_dtype = _device_tensor(device, dtype=ttnn.float32)
    bad_rank = _device_tensor(device, shape=SHAPE[1:])
    host = ttnn.from_torch(torch.randn(SHAPE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    for _ in range(2):
        y = g6_empty_like(good)  # primes the last-supported-spec slot
        assert y.spec == good.spec and y.buffer_address() != good.buffer_address()
        ttnn.deallocate(y)
        with expect_error(UnsupportedAxisValue, "not in SUPPORTED"):
            g6_empty_like(bad_dtype)
        g6_empty_like(good)
        with expect_error(ValueError, "rank 4"):
            g6_empty_like(bad_rank)
        g6_empty_like(good)
        with expect_error(ValueError, "device tensor"):
            g6_empty_like(host)

    # A different supported placement after the primed one allocates from its own spec.
    l1 = _device_tensor(device, memory_config=ttnn.L1_MEMORY_CONFIG)
    y = g6_empty_like(l1)
    assert y.memory_config() == l1.memory_config()
    assert y.spec == l1.spec
