# SPDX-License-Identifier: Apache-2.0
"""Compare a packed cold prompt against serial execution on identical physical pages and slots."""

import argparse
import os
import statistics
import time
from pathlib import Path

import torch

import ttnn

from ..serving.accuracy import initialize, load
from .dispatch import ring_option, worker_l1_size


def compare(label, reference, actual):
    bad = int((reference != actual).sum())
    if bad:
        index = tuple((reference != actual).nonzero()[0].tolist())
        print(label, "differences", bad, "first", index, reference[index].item(), actual[index].item(), flush=True)
    return bad


def cache_state(g):
    return {
        f"{layer}.{i}.{rank}": ttnn.to_torch(shard).contiguous().view(torch.uint8).clone()
        for layer, items in g.cache.items()
        for i, item in enumerate(items[:2])
        for rank, shard in enumerate(ttnn.get_device_tensors(item))
    }


def layers(g, chunks, lanes, table, *, packed):
    """Probe the first and final expert sublayers using the same programs as the traces."""
    model = g.model
    pattern = model.pattern
    p = model.prompt
    group = model.packed
    selected = [pattern.index("E"), pattern.rindex("E")]
    # The stream workspaces are shared across layers and all prefill buckets.
    view = {k: p.exchange.scratch("moe/" + k, 512, w) for k, w in [("selected", 64), ("x", 3072), ("update", 3072)]}
    trace = {}

    def observe(i):
        for key, value in {**view, "output": p.residuals[(i + 1) % 3]}.items():
            multiplier = 3 if key == "output" else 1
            host = ttnn.to_torch(ttnn.get_device_tensors(value)[0])
            if key == "selected":
                host = host.view(torch.int32)[:, :10]
            for index in range(len(chunks)):
                n = len(chunks[index])
                start = index * group.segment * multiplier if packed else 0
                trace[i, key, index] = host[start : start + n * multiplier].clone()
                if not packed:
                    break

    if packed:
        group.inputs(chunks, lanes, table)
        cursor = 0
        for i in selected:
            for op in group.ops[cursor : group.boundaries[i]]:
                op()
            cursor = group.boundaries[i]
            observe(i)
    else:
        result = {}
        for j, chunk in enumerate(chunks):
            p.inputs(chunk, 0, lanes[j])
            p.rt.put(p.table, table[j : j + 1])
            cursor = 0
            for i in selected:
                for op in p.bindings[128].programs[cursor : i + 2]:
                    op()
                cursor = i + 2
                observe(i)
                for key in [*view, "output"]:
                    result[i, key, j] = trace[i, key, 0][: len(chunk) * (3 if key == "output" else 1)].clone()
        return result
    return trace


def trial(model, data, trials):
    g = model.generator
    group = g.model.packed
    assert group is not None
    all_tables = (1 + torch.randperm(16, generator=torch.Generator().manual_seed(123), dtype=torch.int32)).reshape(4, 4)
    for lengths in ([128] * 4, [127, 5, 33, 83], [128] * 3, [17, 61, 113]):
        count = len(lengths)
        # Slot 0 and one set of four physical pages stay live but idle at B3.
        lanes = [3, 1, 2, 0][:count]
        table = all_tables[:count]
        full = g._table(table, count, count)
        chunks = [torch.roll(data, i * 47)[:n].clone() for i, n in enumerate(lengths)]
        assert all(len(v) == n for v, n in zip(chunks, lengths))

        def measure(packed):
            g.model.packed = group if packed else None
            times = []
            try:
                for _ in range(trials):
                    g.runtime.sync()
                    begin = time.perf_counter()
                    vals = g.prefill(chunks, [0] * count, table, lanes, g.cache, [True] * count)
                    g.runtime.sync()
                    times.append((time.perf_counter() - begin) * 1000)
                print(
                    "lengths",
                    lengths,
                    "packed",
                    packed,
                    "median_ms",
                    statistics.median(times),
                    "trials",
                    times,
                    flush=True,
                )
                return vals, cache_state(g)
            finally:
                g.model.packed = group

        expected, state = measure(False)
        # Make omission of a lane's writes visible even on a reused arena.
        save = g.model.packed
        g.model.packed = None
        try:
            g.prefill([v.flip(0) for v in chunks], [0] * count, table, lanes, g.cache, [True] * count)
        finally:
            g.model.packed = save
        actual, new_state = measure(True)
        issues = compare("logits", expected, actual)
        for key, value in state.items():
            issues += compare("cache " + key, value, new_state[key])
        print("last tokens", expected.argmax(-1).flatten().tolist(), actual.argmax(-1).flatten().tolist(), flush=True)
        if lengths[1] == 128:
            baseline = layers(g, chunks, lanes, full, packed=False)
            result = layers(g, chunks, lanes, full, packed=True)
            for key, value in baseline.items():
                issues += compare(str(key), value, result[key])
        print("packed group count", g.packed_groups, "differences", issues, flush=True)
        assert not issues
    assert g.packed_groups == 4 * trials and g.packed_rows == 14 * trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--trace-bytes", type=int, default=128000000)
    p.add_argument("--trials", type=int, default=3)
    ring_option(p)
    args = p.parse_args()
    os.environ["NEMO_PACK_PREFILL"] = "4"
    tokens = load(args.folder, "tokens")["input_ids"].flatten()
    assert len(tokens) >= 128 and args.trials >= 1
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=args.trace_bytes,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(args.ring_kib),
    )
    try:
        model = initialize(mesh, 4, 128, args.cache, pool=16)
        try:
            trial(model, tokens, args.trials)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
