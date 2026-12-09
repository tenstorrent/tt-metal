# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Refinement 6: a ROW_MAJOR gather is ONE program of the op (no layout conversion around it).

The call forms are the five of ttnn's test_gather_codegen_routing.py. For each one:
- a first gen_gather call on a cleared program cache adds exactly one cache entry, as many as
  ttnn.gather adds for the same call (black-box count through the public API);
- a second call of the same form is a cache hit (adds none) -- this is the routing test's assertion
  in the op's own terms: the warm-up must run the same program as the measured call;
- the output equals ttnn.gather's bit for bit.
"""

import pytest
import torch

import ttnn

from ttnn.operations.gen_gather.gen_gather import gen_gather

_ROUTING = [
    ([1, 1, 32, 64], -1, [1, 1, 32, 32]),
    ([1, 1, 32, 64], -2, [1, 1, 16, 64]),
    ([1, 32, 64], -1, [1, 32, 32]),
    ([32, 64], -1, [32, 32]),
    ([1, 151936], -1, [1, 151936]),
]


def _entries_added(device, fn, *args):
    before = device.num_program_cache_entries()
    out = fn(*args)
    return device.num_program_cache_entries() - before, out


@pytest.mark.parametrize("shape,dim,index_shape", _ROUTING, ids=[f"{s}-dim{d}" for s, d, _ in _ROUTING])
def test_row_major_gather_is_one_program(device, shape, dim, index_shape):
    torch.manual_seed(0)
    axis_len = shape[dim % len(shape)]
    x = torch.rand(shape, dtype=torch.bfloat16)
    idx = torch.randint(0, axis_len, index_shape, dtype=torch.int32)
    idx_dtype = ttnn.uint16 if axis_len <= 65535 else ttnn.uint32
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    it = ttnn.from_torch(idx, dtype=idx_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    stock_added, stock_out = _entries_added(device, ttnn.gather, xt, dim, it)

    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    first_added, out = _entries_added(device, gen_gather, xt, dim, it)
    repeat_added, out2 = _entries_added(device, gen_gather, xt, dim, it)

    assert first_added == 1, f"a ROW_MAJOR gather must be one program of the op, it added {first_added} entries"
    assert first_added <= stock_added, f"the op adds {first_added} cache entries, ttnn.gather {stock_added}"
    assert repeat_added == 0, "a repeat of the same ROW_MAJOR call form missed the program cache"
    expected = torch.gather(x, dim, idx.to(torch.int64))
    stock = ttnn.to_torch(stock_out)
    assert torch.equal(ttnn.to_torch(out), stock)
    assert torch.equal(ttnn.to_torch(out2), stock)
    assert torch.equal(stock, expected)
