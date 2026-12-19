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


def test_request_groups() -> None:
    """Prove all interval endpoints route unambiguously, including the final short shard."""
    from types import SimpleNamespace

    from models.demos.deepseek_v41_flash_d_p.reference.ngram import bucket_primes
    from models.demos.deepseek_v41_flash_d_p.tt.engram_device import DeviceTable, EngramLookup, _direct_routes

    primes = bucket_primes(2, 4, 8, 16_000_000).reshape(2, 24)
    offsets = primes.cumsum(1) - primes
    layers = [1, 14]
    hasher = SimpleNamespace(layer_ids=layers, primes=primes, offsets=offsets)

    class HostTable:
        rows_of = DeviceTable.rows_of

        def __init__(self, n):
            self.num_rows = n
            self.nc = (n + 31) // 32

    tables = {layer: HostTable(int(row.sum())) for layer, row in zip(layers, primes)}
    plan = SimpleNamespace(hasher=hasher, tables=tables, slots=24)

    def owned(q, layer):
        return EngramLookup.owned(plan, q, layer)

    routes, args = _direct_routes(32, layers, tables, owned)
    assert len(args) == 48
    for li, layer in enumerate(layers):
        nc = tables[layer].nc
        for slot in range(24):
            start = int(offsets[li, slot])
            stop = start + int(primes[li, slot])
            owners = range(start // nc, (stop - 1) // nc + 1)
            assert len({q % 3 for q in owners}) == len(owners)
            for q in owners:
                assert routes[q] & 63 == q
                record = routes[q] >> (6 + 12 * li)
                first = (record >> 2) & 31
                which = (slot ^ first) & 1
                assert which < record & 3
                assert (record >> (2 + which * 5)) & 31 == slot
                assert args[layer, slot][4] == start
                assert args[layer, slot][1] == stop - start


def test_link_assignment() -> None:
    """The matched comparisons change only which parallel link carries each worker's traffic."""
    from collections import Counter
    from types import SimpleNamespace

    from ttnn.bringup.combine_rf.sparse_combine_l1 import route

    from models.demos.deepseek_v41_flash_d_p.tt.engram_device import EngramLookup

    from .link_trials import layout

    plan = SimpleNamespace(R=8, C=4, n=32, wraps=(True, True), links=2, split_sender=True, fast=True)
    loads = {name: Counter() for name in ("base", "hot", "stripe", "hot:flip", "stripe:flip")}
    for q in range(plan.n):
        chip = divmod(q, plan.C)
        original = EngramLookup._sender_groups(plan, chip)
        cases = {name: layout(original, chip, name) for name in loads}
        assert cases["base"] == original
        for name, (ports, workers, groups) in cases.items():
            if name != "base":
                assert (workers, groups) == cases["hot"][1:]
            assert sorted(map(len, groups)) == [1, 1, 1, 1, 6, 6, 8, 8]
            for d, k in enumerate(workers):
                assert d in groups[k]
                if d == q:
                    assert ports[k] == "local"
                    continue
                direction, plane = ports[k]
                hops = route(chip, divmod(d, plan.C), plan.R, plan.C, *plan.wraps, plane)
                assert hops[0][1] == direction
                for pos, hop in hops:
                    loads[name][pos, hop, plane] += 1
    for name, counts in loads.items():
        assert sum(counts.values()) == 3072
        assert max(counts.values()) == (28 if name.startswith("hot") else 20)
