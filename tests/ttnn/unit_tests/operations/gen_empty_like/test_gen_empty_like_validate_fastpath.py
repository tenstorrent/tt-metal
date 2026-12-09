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
from ttnn.operations.gen_empty_like import gen_empty_like

SHAPE = (1, 1, 1, 5120)


def _device_tensor(device, shape=SHAPE, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )


def test_fastpath_does_not_leak_a_spec(device, expect_error):
    """The fast path must neither return the previous input's output spec nor skip the
    rank check. Alternate inputs that differ in dtype, rank and placement right after a
    primed call and check each result against its own input."""
    good = _device_tensor(device)
    other_dtype = _device_tensor(device, dtype=ttnn.float32)
    bad_rank = _device_tensor(device, shape=SHAPE[1:])
    host = ttnn.from_torch(torch.randn(SHAPE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    for _ in range(2):
        y = gen_empty_like(good)  # primes the last-input-spec slot
        assert y.spec == good.spec and y.buffer_address() != good.buffer_address()
        ttnn.deallocate(y)
        y = gen_empty_like(other_dtype)
        assert y.spec == other_dtype.spec
        gen_empty_like(good)
        y = gen_empty_like(bad_rank)  # another rank after a primed call: its own spec (Refinement 4)
        assert y.spec == bad_rank.spec
        gen_empty_like(good)
        # A host input (same spec as ``good`` apart from storage) after a primed call:
        # a host result, never the primed device allocation (Refinement 3).
        y = gen_empty_like(host)
        assert y.storage_type() == ttnn.StorageType.HOST and y.spec == host.spec
        # An override on the primed input never takes the fast path.
        y = gen_empty_like(good, dtype=ttnn.float32)
        assert y.dtype == ttnn.float32 and y.shape == good.shape

    # A different placement after the primed one allocates from its own spec.
    l1 = _device_tensor(device, memory_config=ttnn.L1_MEMORY_CONFIG)
    y = gen_empty_like(l1)
    assert y.memory_config() == l1.memory_config()
    assert y.spec == l1.spec
