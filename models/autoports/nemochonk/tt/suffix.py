# SPDX-License-Identifier: Apache-2.0
"""Time prompt extensions on real warmed KV and recurrent states."""

import json
import statistics
import time
from pathlib import Path

import torch

from ..floors import BANDWIDTH, DSA, decode, expert_tile_size, prefill
from ..reference.value_columns import reduced_columns
from ..serving.routes import selected_ids


def floors(model, start, routes):
    # Only count compulsory DRAM reads. The indexer is sharded by query
    # in these programs. One chip must cover every prefix index row.
    g = model.generator
    m = g.model
    n = len(routes)
    width = model.cache[m.pattern.index("*")][0].shape[-1]
    assert width in (272, 512)
    compressed = width == 272
    p = m.prompt
    from .gdp.mixer import ProjectionPair

    wide = n >= 512 or (n == 128 and ProjectionPair.short_w1_depth)
    columns = 0
    for i, (kind, layer) in enumerate(zip(m.pattern, m.layers, strict=True)):
        if kind != "M" or not layer.bfp8:
            continue
        mode = p.gdp_mode
        if p.later_gdp_mode is not None and i >= p.ordered_layers:
            mode = p.later_gdp_mode
        columns += reduced_columns(
            layer.protect_v, shadow_panel_width=bool(layer.shadow_v and wide and mode & (1 << 21))
        )
    cache_bytes = 17 / 16 if compressed else 2
    parts = decode(
        routes.transpose(0, 1)[None],
        start,
        cache_bytes=cache_bytes,
        expert_bytes=expert_tile_size(m) / 1024,
        bfp8_gdp_columns=columns,
        bfp8_vocab=8 * 32 * sum(s.columns for s in m.head.stripes if s.bfp8),
    )
    parts["GDP state"] /= n
    parts["indexer keys"] = DSA * start * 128 * 2 if start + n > 2048 else 0
    # Between perfect overlap of selected prefix rows and disjoint sets.
    minimum = min(start, 2047)
    maximum = min(start, n * 2048)
    parts["DSA KV"] = DSA * minimum * 512 * cache_bytes
    upper_extra = DSA * (maximum - minimum) * 512 * cache_bytes
    # Queries are partitioned over ranks in the fabric indexer.
    shards = 4 if g.width * 32 >= 32768 else 1
    after = prefill(start + n, index_shards=shards)
    before = prefill(start, index_shards=shards)
    fpu = sum(after.values()) - sum(before.values()) + before["LM head"]
    return dict(
        read_s=sum(parts.values()) / BANDWIDTH,
        disjoint_read_s=(sum(parts.values()) + upper_extra) / BANDWIDTH,
        fpu_s=fpu,
        recurrence_s=after["GDP recurrence"] - before["GDP recurrence"],
        bytes_per_chip=parts,
        expert_tile_bytes=expert_tile_size(m),
        compressed=compressed,
        bfp8_gdp_columns=columns,
    )


def run(model, table, data, start, sizes, repeats):
    """Snapshot lane zero once. All trials overwrite only fresh KV rows."""
    g = model.generator
    rt = g.runtime
    p = g.model.prompt
    assert start >= 2048
    assert max(sizes) <= min(max(p.sizes), len(data) - start, g.max_seq_len - start)
    # Storage and its generic-op cache entry must already exist when
    # the prompt traces are captured. Save the current prefix anew even
    # when a previous length has used the same slot.
    store = p.suffix_store
    store.copy(0, 0, save=True)
    mapped = g._table(table, 1, 1)
    rt.sync()

    def read():
        h, _ = rt.read(p.logits, tokens=False, asynchronous=False)
        return rt.to_host(h, tokens=False, count=1).float().flatten().clone()

    for n in sizes:
        assert n in p.sizes
        tokens = data[start : start + n]
        timing = []
        baseline = None
        for trial in range(repeats):
            store.copy(0, 0, save=False)
            rt.sync()
            begin = time.perf_counter()
            p.run(tokens, start, 0, mapped, True)
            rt.sync()
            timing.append(time.perf_counter() - begin)
            current = read()
            if baseline is None:
                baseline = current
            assert torch.isfinite(current).all()
            assert torch.equal(current, baseline), (start, n, trial, float((current - baseline).abs().max()))
        # Read route unions outside timing and require identical final logits.
        store.copy(0, 0, save=False)
        p.inputs(tokens, start, 0)
        selected = p.exchange.scratch("moe/selected", n, 64)
        ids = []
        for kind, op in zip("I" + g.model.pattern, p.bindings[n].programs, strict=True):
            op()
            if kind == "E":
                rt.sync()
                ids.append(selected_ids(selected, n))
        p.head()
        actual = read()
        assert torch.equal(actual, baseline), (start, n, float((actual - baseline).abs().max()))
        routes = torch.stack(ids, 1)
        estimates = floors(model, start, routes)
        result = dict(prefix=start, rows=n, seconds=statistics.median(timing), prompt_trials_s=timing, **estimates)
        print("suffix", json.dumps(result), flush=True)
        path = f"suffix_{start}_{n}"
        Path(path + ".json").write_text(json.dumps(result, indent=2) + "\n")
        torch.save(routes, path + ".pt")
    store.copy(0, 0, save=False)
    rt.sync()
