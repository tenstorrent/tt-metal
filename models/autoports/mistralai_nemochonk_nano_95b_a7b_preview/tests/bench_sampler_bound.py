"""Device bench (device job): the traced NemoChonk sampler step (QB2Sampling: grammar mask, per-shard top-k, gather,
min_p + bound watch, ttnn.sampling) with 32 vs 64 candidates per vocab shard, at max_batch_size 1 and 16, plus the
allocator view (DRAM / L1 / trace region) after each capture.

  python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.bench_sampler_bound
32 runs first: the 64-candidate ttnn.sampling variant is a process-wide opt-in set when a 64-candidate sampler is built.
"""
from __future__ import annotations

import json
import time

import torch

import ttnn

from ..tt.common import close_mesh, open_mesh
from .test_sampler_card import ROWS, V, Harness, pack

N = 300


def mem(mesh):
    out = {}
    for name, bt in (("dram", ttnn.BufferType.DRAM), ("l1", ttnn.BufferType.L1), ("trace", ttnn.BufferType.TRACE)):
        try:
            v = ttnn.get_memory_view(mesh, bt)
            out[name] = {"allocated_per_bank": int(v.total_bytes_allocated_per_bank),
                         "largest_free_per_bank": int(v.largest_contiguous_bytes_free_per_bank)}
        except Exception as e:  # report, do not hide
            out[name] = repr(e)[:120]
    return out


def bench(mesh, base, cand, batch):
    h = Harness(base, cand=cand, batch=batch) if base is not None else Harness(mesh, cand=cand, batch=batch)
    m0 = mem(h.mesh)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(ROWS, V, generator=g) * 2.0
    h.set_logits(x)
    allowed = torch.ones(ROWS, V, dtype=torch.bool)
    allowed[:, ::3] = False
    h.s.update_grammar_bitmask(pack(allowed))
    # card recipe on every row: top_k unset, T=1, min_p 0.005, watched
    h.set_params([V] * ROWS, [1.0] * ROWS, [1.0] * ROWS, [0.005] * ROWS, list(range(ROWS)), watch=[1.0] * ROWS)
    h.sample(grammar=True, traced=True)  # compile + capture + one replay
    ttnn.synchronize_device(h.mesh)
    m1 = mem(h.mesh)
    t = time.perf_counter()
    for _ in range(N):
        ttnn.execute_trace(h.mesh, h.trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(h.mesh)
    traced_us = (time.perf_counter() - t) / N * 1e6
    t = time.perf_counter()
    for _ in range(30):
        h._step(True)
    ttnn.synchronize_device(h.mesh)
    eager_us = (time.perf_counter() - t) / 30 * 1e6
    ttnn.release_trace(h.mesh, h.trace)
    h.trace = None
    rec = {"candidates_per_shard": cand, "max_batch_size": batch, "traced_step_us": round(traced_us, 1),
           "eager_step_us": round(eager_us, 1), "mem_before": m0, "mem_after_capture": m1}
    print("BENCH", json.dumps(rec), flush=True)
    return h, rec


def main():
    mesh = open_mesh()
    recs = []
    try:
        base = None
        for cand in (32, 64):
            for batch in (1, 16):
                h, rec = bench(mesh, base, cand, batch)
                base = base or h
                recs.append(rec)
        for batch in (1, 16):
            a = next(r for r in recs if r["candidates_per_shard"] == 32 and r["max_batch_size"] == batch)
            b = next(r for r in recs if r["candidates_per_shard"] == 64 and r["max_batch_size"] == batch)
            print(f"RESULT B={batch}: traced sampler step {a['traced_step_us']} us (32) -> {b['traced_step_us']} us (64), "
                  f"delta {b['traced_step_us'] - a['traced_step_us']:+.1f} us", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
