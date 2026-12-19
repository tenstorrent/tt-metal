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
from .dispatch import WIDE_TRACE_BYTES, ring_option, worker_l1_size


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
    if group.pack_join:
        selected = sorted(selected + [i for i, kind in enumerate(pattern) if kind == "*"])
    # The stream workspaces are shared across layers and all prefill buckets.
    rows = group.width * group.segment
    view = {k: p.exchange.scratch("moe/" + k, rows, w) for k, w in [("selected", 64), ("x", 3072), ("update", 3072)]}
    trace = {}

    def observe(i, indices):
        tensors = (
            {**view, "output": p.residuals[(i + 1) % 3]} if pattern[i] == "E" else {"output": p.residuals[(i + 1) % 3]}
        )
        for key, value in tensors.items():
            multiplier = 3 if key == "output" else 1
            host = ttnn.to_torch(ttnn.get_device_tensors(value)[0])
            if key == "selected":
                host = host.view(torch.int32)[:, :10]
            for index in indices:
                n = len(chunks[index])
                start = index * group.segment * multiplier if packed else 0
                trace[i, key, index] = host[start : start + n * multiplier].clone()

    if packed:
        group.inputs(chunks, lanes, table)
        cursor = 0
        for i in selected:
            for op in group.ops[cursor : group.boundaries[i]]:
                op()
            cursor = group.boundaries[i]
            observe(i, range(len(chunks)))
    else:
        for j, chunk in enumerate(chunks):
            p.inputs(chunk, 0, lanes[j])
            p.rt.put(p.table, table[j : j + 1])
            cursor = 0
            for i in selected:
                for op in p.bindings[128].programs[cursor : i + 2]:
                    op()
                cursor = i + 2
                # Serial input lives at row zero even when it belongs
                # to a later, longer segment in the packed result.
                observe(i, (j,))
    return trace


def trial(model, data, trials):
    g = model.generator
    group = g.model.packed
    assert group is not None
    width = group.width
    assert width in (4, 8, 16) and group.segment == 128
    assert group.pack_gdp == (group.gdp is not None)
    assert len(group.ops) - group.boundaries[-1] == (1 if group.pack_head else width)
    assert len(group.outputs) == width and len({v.buffer_address() for v in group.outputs}) == width
    if group.pack_gdp:
        assert tuple(group.gdp.shape) == (1, 32) and group.gdp.dtype == ttnn.int32
        # One call per GDP layer spans the complete physical bucket.
        # A cold DSA call owns four users when explicitly grouped.
        prev = 1
        for kind, end in zip(g.model.pattern, group.boundaries, strict=True):
            dsa_calls = width // 4 if group.pack_dsa else width
            assert end - prev == (dsa_calls if kind == "*" else 1)
            prev = end
    random = torch.Generator().manual_seed(123)
    blocks = 8 if group.pack_mixed else 4
    all_tables = (1 + torch.randperm(blocks * width, generator=random, dtype=torch.int32)).reshape(width, blocks)
    slots = [3, 1, 2, 0] if width == 4 else [*torch.randperm(width - 1, generator=random).add(1).tolist(), 0]
    cases = ([128] * 4, [127, 5, 33, 83], [128] * 3, [17, 61, 113])
    if width == 8:
        cases = ([128] * 8, [128] * 7, [128] * 6, [127, 5, 33, 83, 117, 49])
    if width == 16:
        cases = ([128] * 16, [128] * 15, [128] * 14, [127, 5, 33, 83, 117, 49, 23] * 2)
    if group.gdp is not None:
        assert group.fallback is None or group.fallback.gdp is None
        edges = [5, 128, 7, 8, 9, 10, 15, 16, 17, 119, 120, 121, 122, 123, 126, 127]
        cases += tuple(edges[i : i + width] for i in range(0, len(edges), width))
        if width < 16:
            cases += ([5, 128, 6, 127, 7, 126, 8][: width - 1],)
    if group.pack_mixed:
        assert width == 16 and group.gdp is not None
        cases += tuple([128] * n for n in range(9, 14))
        cases += (
            [128] * 7 + [193] + [128] * 8,
            [32, 129, 45, 255, 90, 157, 17, 165, 95, 8, 136, 128, 205, 19, 156, 122],
        )
    expected_groups = expected_rows = 0
    for lengths in cases:
        count = len(lengths)
        # Leave slot zero and the final page group live but idle when padding.
        lanes = slots[:count]
        table = all_tables[:count]
        full = g._table(table, count, count)
        chunks = [torch.roll(data, i * 47)[:n].clone() for i, n in enumerate(lengths)]
        assert all(len(v) == n for v, n in zip(chunks, lengths))

        short = sum(4 < n <= group.segment for n in lengths)

        def measure(trace):
            g.model.packed = trace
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
                    trace is not None,
                    "width",
                    trace.width if trace is not None else 0,
                    "median_ms",
                    statistics.median(times),
                    "trials",
                    times,
                    flush=True,
                )
                return vals, cache_state(g)
            finally:
                g.model.packed = group

        expected, state = measure(None)
        if group.fallback is not None:
            # A same-residency timing control at precisely the same active count.
            previous, old_state = measure(group.fallback)
            assert not compare("width-four logits", expected, previous)
            for key, value in state.items():
                assert not compare("width-four cache " + key, value, old_state[key])
            del old_state
            extra = int(short % 4 >= 3)
            expected_groups += short // 4 + extra
            expected_rows += short // 4 * 4 + extra * (short % 4)
        # Make omission of a lane's writes visible even on a reused arena.
        save = g.model.packed
        g.model.packed = None
        try:
            g.prefill([v.flip(0) for v in chunks], [0] * count, table, lanes, g.cache, [True] * count)
        finally:
            g.model.packed = save
        actual, new_state = measure(group)
        if group.pack_gdp:
            page = torch.zeros(16, 2, dtype=torch.int32)
            requests = [[lane, n] for lane, n in zip(lanes, lengths, strict=True) if 4 < n <= group.segment]
            page[:short] = torch.tensor(requests, dtype=torch.int32)
            for shard in ttnn.get_device_tensors(group.gdp):
                assert torch.equal(ttnn.to_torch(shard).reshape(16, 2), page)
        expected_groups += 1
        expected_rows += short
        issues = compare("logits", expected, actual)
        for key, value in state.items():
            issues += compare("cache " + key, value, new_state[key])
        print("last tokens", expected.argmax(-1).flatten().tolist(), actual.argmax(-1).flatten().tolist(), flush=True)
        # Layer-local checks drive only the 128-row segmented program.
        # Mixed schedules are checked above with full logits and caches.
        if short == count:
            baseline = layers(g, chunks, lanes, full, packed=False)
            result = layers(g, chunks, lanes, full, packed=True)
            for key, value in baseline.items():
                issues += compare(str(key), value, result[key])
        print("packed group count", g.packed_groups, "differences", issues, flush=True)
        assert not issues
    assert g.packed_groups == expected_groups * trials and g.packed_rows == expected_rows * trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--pack-prefill", type=int, choices=(4, 8, 16), default=4)
    p.add_argument("--pack-head", action="store_true", help="Project every final prompt row in one program")
    p.add_argument("--pack-dsa", action="store_true", help="Use groups of four independent cold segments")
    p.add_argument(
        "--pack-join", action="store_true", help="Pair adjacent groups of four and check each attention residual"
    )
    p.add_argument("--pack-gdp", action="store_true", help="Run a segmented GDP program at the selected width")
    p.add_argument("--pack-mixed", action="store_true", help="Test padded groups and mixed long/short requests")
    p.add_argument("--mode", type=int, help="GDP mode for both serial and packed checks")
    p.add_argument("--trace-bytes", type=int)
    p.add_argument("--trials", type=int, default=3)
    ring_option(p)
    args = p.parse_args()
    from .packed import Packed
    from .prefill import Prefill

    width = args.pack_prefill
    if args.pack_mixed and (not args.pack_gdp or width != 16):
        p.error("The mixed direct probe requires --pack-gdp --pack-prefill 16")
    if args.pack_join and not (args.pack_dsa and width >= 8):
        p.error("--pack-join requires --pack-dsa and eight or sixteen slots")
    Packed.pack_join = args.pack_join
    Packed.pack_head = args.pack_head
    Packed.pack_dsa = args.pack_dsa
    Packed.pack_gdp = args.pack_gdp
    Packed.pack_mixed = args.pack_mixed
    if args.mode is not None:
        Prefill.gdp_mode = args.mode
    print("pack GDP", Packed.pack_gdp, "mode", Prefill.gdp_mode, flush=True)
    if args.trace_bytes is None:
        args.trace_bytes = WIDE_TRACE_BYTES if width == 16 else 128000000
    os.environ["NEMO_PACK_PREFILL"] = str(width)
    tokens = load(args.folder, "tokens")["input_ids"].flatten()
    assert len(tokens) >= 128 and args.trials >= 1
    context = 256 if args.pack_mixed else 128
    if len(tokens) < context:
        tokens = tokens.repeat(2)
    torch.set_num_threads(4)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=args.trace_bytes,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(args.ring_kib),
    )
    try:
        model = initialize(mesh, width, context, args.cache, pool=(context // 32) * width)
        try:
            trial(model, tokens, args.trials)
        finally:
            model.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
