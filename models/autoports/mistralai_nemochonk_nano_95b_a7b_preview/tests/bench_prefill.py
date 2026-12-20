"""Prefill timing at run-spec lengths (served chunking: 8192-token chunks), whole model, 1x4 mesh.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.bench_prefill 128,4096,32768
Random token ids (timing only). Each length runs once to compile, then timed; prints seconds, tokens/s, per-chunk
times and the FPU floor from tools/roofline.py.
"""
import os
import subprocess
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.model import NemoChonk

CHUNK = int(os.environ.get("NEMO_CHUNK", "8192"))


def floor(L):
    here = os.path.dirname(__file__)
    out = subprocess.run([sys.executable, os.path.join(here, "..", "tools", "roofline.py"), "prefill", "--len", str(L)],
                         capture_output=True, text=True).stdout.split("\n")[0]
    return out


def mqa_parts(m, mesh):
    """Synchronized seconds per MQA prefill sub-part (NEMO_BREAKDOWN_AT), recorded only inside mqa_prefill: the
    chunk's K / V / indexer-key fill (_st_keys), indexer scores (indexer_score_dsa; with the key-chunked path's
    per-chunk key gather: _st_scores_chunk), selection (topk_large_indices + gather, _topk_vals), K / V gathers
    (stable._gather of K/V), SDPA (with stats on the key-chunked path), and the key-chunked total (_st_attn_kchunk:
    its remainder is the masks + online combine). Nested entries are included in their parents."""
    from ..tt.mqa import prefill as MP
    from ..tt.mqa.sparse_prefill import stable as ST

    acc, st = {}, {"in": 0}

    def timed(label, f):
        def call(*a, **k):
            if not st["in"]:
                return f(*a, **k)
            ttnn.synchronize_device(mesh)
            t = time.time()
            try:
                return f(*a, **k)
            finally:
                ttnn.synchronize_device(mesh)
                key = label(*a, **k) if callable(label) else label
                acc[key] = acc.get(key, 0.0) + time.time() - t
        return call

    def outer(f):
        def call(*a, **k):
            st["in"] += 1
            ttnn.synchronize_device(mesh)
            t = time.time()
            try:
                return f(*a, **k)
            finally:
                ttnn.synchronize_device(mesh)
                st["in"] -= 1
                acc["mqa total"] = acc.get("mqa total", 0.0) + time.time() - t
        return call

    m.mqa.mqa_prefill = outer(m.mqa.mqa_prefill)
    MP._st_keys = timed("keys fill (_st_keys)", MP._st_keys)
    MP._st_attn_kchunk = timed("key-chunked attention total (_st_attn_kchunk)", MP._st_attn_kchunk)
    MP._st_scores_chunk = timed("  indexer scores per key chunk incl. key gather (_st_scores_chunk)",
                                MP._st_scores_chunk)
    MP._topk_vals = timed("  select: running top-2048 (_topk_vals)", MP._topk_vals)
    ST._gather = timed(lambda *a, **k: "  gather " + ("K/V" if (a[5] if len(a) > 5 else k.get("kv")) else "idx keys")
                       + " (stable._gather)", ST._gather)
    ttnn.experimental.indexer_score_dsa = timed("    indexer_score_dsa", ttnn.experimental.indexer_score_dsa)
    ttnn.experimental.topk_large_indices = timed("    topk_large_indices", ttnn.experimental.topk_large_indices)
    ttnn.gather = timed("    ttnn.gather (tau / values)", ttnn.gather)
    ttnn.transformer.scaled_dot_product_attention = timed("  sdpa", ttnn.transformer.scaled_dot_product_attention)
    ttnn.transformer.scaled_dot_product_attention_with_stats = timed(
        "  sdpa with stats", ttnn.transformer.scaled_dot_product_attention_with_stats)
    return acc


def fill_caches(m, mesh, nb):
    """Synthetic prefix for NEMO_BREAKDOWN_AT: every MQA layer's K/V and indexer-key cache random normal (one host
    tensor per kind, copied to every layer on device); GDP state stays zero (a valid state; timing does not depend
    on its values)."""
    g = torch.Generator().manual_seed(1)
    caches = list(m.caches["mqa"].values())
    for name in ("kv", "idx"):
        t0 = getattr(caches[0], name)
        src = (torch.randn(list(t0.shape), generator=g) * 0.5).to(torch.bfloat16)
        d = ttnn.from_torch(src, dtype=t0.dtype, layout=t0.layout, device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        del src
        for c in caches:
            ttnn.copy(d, getattr(c, name))
        ttnn.deallocate(d)
    ttnn.synchronize_device(mesh)


def run(m, mesh, ids, pt):
    T = len(ids)
    times = []
    for s in range(0, T, CHUNK):
        e = min(T, s + CHUNK)
        t = time.time()
        h = m.prefill_row(ids[:e], s, 0, pt, want_hidden=(e == T))
        ttnn.synchronize_device(mesh)
        times.append(time.time() - t)
    return times


def main():
    lens = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "128,4096,32768").split(",")]
    mesh = open_mesh()
    try:
        with heartbeat("weights"):
            m = NemoChonk(mesh, max_slots=1)
        at = [int(x) for x in os.environ.get("NEMO_BREAKDOWN_AT", "").split(",") if x]
        nb = (max(lens + [a + CHUNK for a in at]) + 127) // 128 + 1
        m.allocate_caches(num_kv_blocks=nb, block_size=128)
        if os.environ.get("NEMO_RESERVE", "1") == "1":
            # as served: the decode step's residents occupy the top 320 KB of every core (doc/DESIGN.md L1 contract)
            from ..tt.gdp.chunked import reserve_decode_l1

            _resv = reserve_decode_l1(mesh)  # noqa: F841 (kept alive for the whole bench)
            print("decode L1 reservation: on (NEMO_RESERVE=0 to measure without)", flush=True)
        pt = torch.arange(nb, dtype=torch.int32)
        g = torch.Generator().manual_seed(0)
        for L in lens:
            ids = torch.randint(1000, 200000, (L,), generator=g)
            with heartbeat(f"prefill {L} warm-up"):
                run(m, mesh, ids, pt)
            m.prof.clear()
            with heartbeat(f"prefill {L}"):
                ts = run(m, mesh, ids, pt)
            tot = sum(ts)
            if m.prof:
                print("RES breakdown (synchronized):", {k: round(v, 3) for k, v in sorted(m.prof.items(), key=lambda kv: -kv[1])}, flush=True)
                m.prof.clear()
            print(f"RES prefill L={L}: {tot:.3f} s ({L / tot:.0f} tok/s); chunks {[round(t, 3) for t in ts]} | "
                  f"{floor(L)}", flush=True)
        # NEMO_BREAKDOWN=L: one more L-token prefill with every part synchronized (NEMO_TRACE=2): seconds per part
        bl = int(os.environ.get("NEMO_BREAKDOWN", "0"))
        if bl:
            ids = torch.randint(1000, 200000, (bl,), generator=g)
            run(m, mesh, ids, pt)
            prev = os.environ.get("NEMO_TRACE")
            os.environ["NEMO_TRACE"] = "2"
            m.prof.clear()
            ts = run(m, mesh, ids, pt)
            os.environ.pop("NEMO_TRACE") if prev is None else os.environ.__setitem__("NEMO_TRACE", prev)
            print(f"RES breakdown L={bl} (synchronized per part, total {sum(ts):.3f} s):",
                  {k: round(v, 3) for k, v in sorted(m.prof.items(), key=lambda kv: -kv[1])}, flush=True)
        # NEMO_BREAKDOWN_AT=s1,s2: one CHUNK-token chunk at start s over a synthetic (random) cache, every model part
        # and the MQA sub-parts synchronized (the 1M prefill's growth with position, part by part)
        if at:
            with heartbeat("synthetic cache fill"):
                t = time.time()
                fill_caches(m, mesh, nb)
            print(f"RES synthetic cache fill: {nb} blocks x 8 MQA layers ({time.time() - t:.0f} s)", flush=True)
            acc = mqa_parts(m, mesh)
            for s0 in at:
                ids = torch.randint(1000, 200000, (s0 + CHUNK,), generator=g)
                with heartbeat(f"breakdown at {s0} warm-up"):
                    m.prefill_row(ids, s0, 0, pt, want_hidden=True)
                    ttnn.synchronize_device(mesh)
                os.environ["NEMO_TRACE"] = "2"
                m.prof.clear()
                acc.clear()
                with heartbeat(f"breakdown at {s0}"):
                    t = time.time()
                    m.prefill_row(ids, s0, 0, pt, want_hidden=True)
                    ttnn.synchronize_device(mesh)
                    dt = time.time() - t
                os.environ.pop("NEMO_TRACE", None)
                print(f"RES breakdown chunk [{s0}, {s0 + CHUNK}) (synchronized, total {dt:.3f} s): model parts",
                      {k: round(v, 3) for k, v in sorted(m.prof.items(), key=lambda kv: -kv[1])}, flush=True)
                print(f"RES breakdown chunk [{s0}, {s0 + CHUNK}) MQA sub-parts (8 layers, nested inside parents):",
                      {k: round(v, 3) for k, v in sorted(acc.items(), key=lambda kv: -kv[1])}, flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
