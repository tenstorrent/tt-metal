# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""(다-2) where a prefix-cache hit's two KV copies spend their time, on the real engine: restore_slot (the entry's
KV pieces uploaded from host and page-copied into the slot's blocks) and PPPrefill.load_prefix (the slot's pool rows
into the stage chips' K / V scratch, V transcoded; GDN states; conv carries through the host). A --ctx-token prompt is
prefilled and stored (an entry at ctx), then restored into other slots --reps times with each sub-call wrapped by a
device sync and a timer (the parts are synchronized, so their sum is a little above the plain call's time; the
first rep compiles and is not reported). Env knobs to compare: RESIDENT_SNAP_COPY_CORES, RESIDENT_SNAP_PIECE_MB.
usage: python -m qwen36_resident.tests.restore_parts [--ctx 12288,32768] [--reps 3]
"""

import argparse
import faulthandler
import sys
import time
from collections import defaultdict

import torch

import ttnn
from qwen36_resident import model as MM
from qwen36_resident import weights as Q
from qwen36_resident.generator_vllm import PREFILL_CHUNKS
from qwen36_resident.model import Dims, ResidentModel, State, is_attn
from qwen36_resident.prefill import pp_prefill as PPM
from qwen36_resident.prefill.pp_prefill import PPPrefill
from qwen36_resident.prefix_cache import PrefixCache
from qwen36_resident.tests.e0_bringup import shuffled_tables
from qwen36_resident.tests.long_ctx import close_mesh, open_mesh
from qwen36_resident.vllm_rows import RowsEngine

B = 8


def main():
    faulthandler.enable()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/ttuser/experiments/qwen38/results/native/corpus_ids_40k.pt")
    ap.add_argument("--ctx", default="12288,32768")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--profile", action="store_true", help="also cProfile one more (unwrapped) restore + load_prefix")
    a = ap.parse_args()
    ctxs = [int(x) for x in a.ctx.split(",")]
    ids = torch.load(a.corpus)["ids"]
    ids = ids.repeat(-(-(max(ctxs) + 8) // len(ids)) + 1)
    mesh = open_mesh()
    try:
        ck = Q.Checkpoint(Q.checkpoint_dir())
        cfg = ck.config
        layers, interval, vocab = cfg["num_hidden_layers"], cfg["full_attention_interval"], cfg["vocab_size"]
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=vocab)
        emb = Q.embedding(ck)
        C = max(PREFILL_CHUNKS)
        max_len = -(-(max(ctxs) + 64) // C) * C
        max_pos = max_len + 64
        n_attn = sum(is_attn(l, interval) for l in range(layers))
        pp = PPPrefill(mesh, ck, layers, interval, chunk=list(PREFILL_CHUNKS), max_len=max_len)
        blocks, tables = shuffled_tables(B, max_pos, seed=43)
        m = ResidentModel(
            mesh,
            d,
            Q.load(ck, d, layers, interval),
            [State(d, layers - n_attn, n_attn, 0, max_pos=max_pos, zero=True, kv=False) for _ in range(B)],
            layers,
            interval,
            lm_head=True,
            kv_pool_blocks=blocks,
            block_tables=tables,
            rows=True,
        )
        m.capture_trace()
        pp.capture()
        m.reset()
        eng = RowsEngine(m, pp, emb, vocab, d.vocab_chip, B, 1024, mesh=mesh)
        eng.prefix_cache = PrefixCache(int(60e9))
        print(f"SNAP_COPY_CORES {MM.SNAP_COPY_CORES}, SNAP_PIECE_MB {MM.SNAP_PIECE_MB}", flush=True)

        acc = defaultdict(float)
        depth = [0]
        import gc

        gc_ms, gc_t0 = [0.0], [0.0]

        def on_gc(phase, info):  # (the collector's pauses, to tell them from the copies' time)
            if phase == "start":
                gc_t0[0] = time.perf_counter()
            else:
                gc_ms[0] += (time.perf_counter() - gc_t0[0]) * 1000

        gc.callbacks.append(on_gc)

        def timed(name, f):
            def g(*args, **kwargs):
                if depth[0]:  # (only the outermost wrapped call is timed: no double counting)
                    return f(*args, **kwargs)
                ttnn.synchronize_device(mesh)
                depth[0] += 1
                t0 = time.perf_counter()
                try:
                    out = f(*args, **kwargs)
                    ttnn.synchronize_device(mesh)
                finally:
                    depth[0] -= 1
                acc[name] += time.perf_counter() - t0
                return out

            return g

        # restore_slot's parts (to_device is module-level in ttnn: patched where model.py calls it)
        m._page_copy = timed("restore: page copies", m._page_copy)
        m._hist_row = timed("hist row (restore + load_prefix gather)", m._hist_row)
        real_to_device = ttnn.to_device
        MM.ttnn.to_device = timed("restore: uploads (to_device)", real_to_device)
        # load_prefix's parts
        for name in ("reset", "_ho_setup", "_xc_run", "_ho_upload", "_ho_copy"):
            setattr(pp, name, timed(f"load_prefix: {name}", getattr(pp, name)))
        real_copy = ttnn.copy_host_to_device_tensor
        PPM.ttnn.copy_host_to_device_tensor = timed("load_prefix: conv carries up", real_copy)

        slot = 1
        for ci, h in enumerate(ctxs):
            base = 3000 * ci
            prompt = ids[base : base + h].tolist()
            eng.prefill_whole(prompt, 0, tables[0], eng.pick_chunk(h))
            hh, snap = eng.prefix_cache.lookup(prompt + [0])
            assert hh == h, hh
            pieces = snap.get("kv_host", ())
            print(f"ctx {h}: entry with {len(pieces)} KV pieces of {[p[1] for p in pieces]} tiles", flush=True)
            for rep in range(a.reps):
                slot = slot % (B - 1) + 1
                acc.clear()
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                dev = m.snapshot_from_host(snap)
                ttnn.synchronize_device(mesh)
                acc.clear()  # (its own uploads are snapshot_from_host's)
                t1 = time.perf_counter()
                m.restore_slot(slot, dev, table=tables[slot])
                ttnn.synchronize_device(mesh)
                t2 = time.perf_counter()
                lp_laps = []
                gc_ms[0] = 0.0
                pp.load_prefix(m, h, slot=slot, block_table=tables[slot], timings=lp_laps)
                ttnn.synchronize_device(mesh)
                t3 = time.perf_counter()
                print(
                    f"ctx {h} rep {rep}: load_prefix laps "
                    + ", ".join(f"{k} {1e3 * v:.1f}" for k, v in lp_laps)
                    + f"; GC during it {gc_ms[0]:.0f} ms",
                    flush=True,
                )
                parts = dict(acc)
                r_parts = sum(v for k, v in parts.items() if k.startswith("restore"))
                l_parts = sum(v for k, v in parts.items() if k.startswith("load_prefix"))
                print(
                    f"ctx {h} rep {rep}: snapshot_from_host {1e3 * (t1 - t0):.0f} ms, restore_slot {1e3 * (t2 - t1):.0f} "
                    f"(timed parts {1e3 * r_parts:.0f}), load_prefix {1e3 * (t3 - t2):.0f} (timed parts {1e3 * l_parts:.0f}): "
                    + ", ".join(f"{k} {1e3 * v:.1f}" for k, v in sorted(parts.items())),
                    flush=True,
                )
            if a.profile:  # (host time of the plain calls, without the timers' syncs)
                import cProfile
                import io
                import pstats

                for obj, names in (
                    (m, ("_page_copy", "_hist_row")),
                    (pp, ("reset", "_ho_setup", "_xc_run", "_ho_upload", "_ho_copy")),
                ):
                    for nm in names:
                        obj.__dict__.pop(nm, None)
                MM.ttnn.to_device = real_to_device
                PPM.ttnn.copy_host_to_device_tensor = real_copy
                slot = slot % (B - 1) + 1
                prof = cProfile.Profile()
                t0 = time.perf_counter()
                prof.enable()
                m.restore_slot(slot, m.snapshot_from_host(snap), table=tables[slot])
                pp.load_prefix(m, h, slot=slot, block_table=tables[slot])
                ttnn.synchronize_device(mesh)
                prof.disable()
                print(f"ctx {h} profiled: restore + load_prefix {1e3 * (time.perf_counter() - t0):.0f} ms", flush=True)
                out = io.StringIO()
                pstats.Stats(prof, stream=out).sort_stats("tottime").print_stats(22)
                print(out.getvalue(), flush=True)
                break  # (the profile unwrapped the timers: later contexts would go unmeasured)
        print("restore parts: DONE", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
