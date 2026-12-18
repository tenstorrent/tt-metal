# SPDX-License-Identifier: Apache-2.0
"""Independent remaps must preserve state identity and physical pages."""

import pytest
import torch

from .concurrent import order_for_step, pages


def test_permutation():
    order = torch.arange(16)
    slots = [set() for _ in range(16)]
    for step in range(512):
        old = order
        order, permutation = order_for_step(old, step)
        assert order.tolist() == [old[k].item() for k in permutation]
        for i, k in enumerate(order.tolist()):
            slots[k].add(i)
    assert all(len(slot) == 16 for slot in slots)


@pytest.mark.parametrize("width", [1, 8, 16])
def test_pages(width):
    starts = [i * 33 + 1 for i in range(width)]
    n = sum((start + 512 + 31) // 32 for start in starts)
    g = torch.Generator().manual_seed(537)
    with pytest.raises(ValueError):
        pages(starts, 512, n, g)
    table = pages(starts, 512, n + 1, g)
    assert table.dtype == torch.int32
    assert sorted(table[table != 0].tolist()) == list(range(1, n + 1))
    for i, start in enumerate(starts):
        assert table[i, : (start + 512 + 31) // 32].min() > 0
