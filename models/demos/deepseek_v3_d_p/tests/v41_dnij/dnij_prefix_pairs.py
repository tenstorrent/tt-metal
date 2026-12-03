# SPDX-License-Identifier: Apache-2.0
"""Warm paired runtime-only fixture. Pass the real port (or CPU test double); no hardware import at collection."""

import json
import math
import statistics
import time
from pathlib import Path
from types import SimpleNamespace


def memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, val = line.partition(":")
        if key in ("VmRSS", "VmHWM", "RssAnon"):
            fields[key] = int(val.split()[0]) * 1024
    return fields


def benchmark(rt, kv, ids, words, trials=6):
    import ttnn
    from models.demos.deepseek_v3_d_p.tt.v41.dnij.host_prefix import HostPrefix

    assert trials >= 3
    words = list(words)
    ends = [e for _, _, e in words]
    c = rt.chunk_size
    assert ends == [c, 2 * c, 3 * c, len(ids)] and 3 * c < len(ids) <= 4 * c
    # Two pre-faulted slots; alternating unrelated prompts evicts the target before each miss.
    cache = HostPrefix(rt, 40 << 20)
    reports, acks, rows = [], [], []
    rt.set_reuse_table(SimpleNamespace(set=lambda s, n: reports.append((s, n))))
    rt.set_layer_completion_sink(lambda l, r: acks.append((l, r)))
    other = [v ^ 1 for v in ids]

    def run(tokens, enabled, expected):
        rt.host_prefix = cache if enabled else None
        before = rt.chunks.copy()
        reports.clear()
        times = []
        for rid, (word, start, end) in enumerate(words):
            inp = rt.make_chunk_input(tokens[start:end], start)
            try:
                # Exclude input construction/H2D from all arms; prefill_chunk itself synchronizes
                # device work, publishes reuse and sends all acks before returning.
                ttnn.synchronize_device(rt.mesh_device)
                acks.clear()
                t = time.perf_counter_ns()
                rt.prefill_chunk(inp, kv, slot_id=word, actual_start=start, actual_end=end, request_id=rid)
                times.append((time.perf_counter_ns() - t) / 1e6)
                assert acks == [(l, rid) for l in range(40)]
            finally:
                ttnn.deallocate(inp)
        got = [n for s, n in reports if s == 0]
        if expected is not None:
            assert got == ([c, 2 * c, 2 * c, 2 * c] if expected else [0] * 4)
            assert rt.chunks["restored"] - before["restored"] == (2 if expected else 0)
            assert rt.chunks["computed"] - before["computed"] == (2 if expected else 4)
        return times, got

    arms = ("off", "miss", "hit")
    for trial in range(-1, trials):  # entire first triple is unmeasured
        for j in range(3):
            arm = arms[(trial + j) % 3]
            if arm != "off":
                run(other if arm == "miss" else ids, True, None)
            run(other, False, False)  # all timed arms start with the same unrelated device state
            rss = memory()
            times, got = run(ids, arm != "off", arm == "hit")
            if trial >= 0:
                assert len(cache.store.entries) == cache.store.capacity == 2
                row = dict(
                    trial=trial,
                    arm=arm,
                    ends=ends,
                    ms=times,
                    restored=got,
                    memory_before=rss,
                    memory_after=memory(),
                    resident_arena_bytes=cache.store.resident_bytes,
                    token_bytes=sum(e.tokens.numel() * e.tokens.element_size() for e in cache.store.entries.values()),
                )
                rows.append(row)
                print("PREFIX_PAIR", json.dumps(row), flush=True)
    summary = {}
    for label, n in (("prefix", 2), ("burst", 4)):
        grouped = {arm: [sum(r["ms"][:n]) for r in rows if r["arm"] == arm] for arm in arms}
        off, miss, hit = (grouped[arm] for arm in arms)
        extra = statistics.median(m - o for o, m in zip(off, miss))
        saved = statistics.median(o - h for o, h in zip(off, hit))
        summary[label] = dict(
            median_ms={arm: statistics.median(x) for arm, x in grouped.items()},
            capture_increment_ms=extra,
            saved_per_hit_ms=saved,
            # First integer number of future hits making total cost <= recompute.
            amortizing_hits=0 if extra <= 0 else math.ceil(extra / saved) if saved > 0 else None,
        )
    print("PREFIX_SUMMARY", json.dumps(summary), flush=True)
    return rows, summary
