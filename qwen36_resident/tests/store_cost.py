# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What storing a prompt in the host prefix cache costs its own prefill, on the real engine (vllm_rows.RowsEngine):
a --lengths-token prompt that misses the cache (prefilled to its last 1,024 boundary, handed off, snapshotted to host,
reloaded, the rest prefilled) vs the same prompt without the cache (one uninterrupted pass and its handoff), each
synchronized, --reps times on fresh slots (the first pass compiles and is not reported). The card's "the first prompt
that stores a prefix pays for it" figure. (M1 / 다-3: the boundary is captured on the way and the entry's host copy
waits for the next engine call: timed apart, after the prefill — "then ... after the first token")
usage: python -m qwen36_resident.tests.store_cost [--lengths 12288,32768] [--reps 3]
"""

import os

os.environ.setdefault(
    "RESIDENT_PREFIX_CAPTURE", "1"
)  # (the PP's capture buffers, as the batch profile has them: the store on the way)

import argparse  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

import ttnn  # noqa: E402
from qwen36_resident import weights as Q  # noqa: E402
from qwen36_resident.generator_vllm import PREFILL_CHUNKS  # noqa: E402
from qwen36_resident.model import Dims, ResidentModel, State, is_attn  # noqa: E402
from qwen36_resident.prefill.pp_prefill import PPPrefill  # noqa: E402
from qwen36_resident.prefix_cache import PrefixCache  # noqa: E402
from qwen36_resident.tests.e0_bringup import shuffled_tables  # noqa: E402
from qwen36_resident.tests.long_ctx import close_mesh, open_mesh  # noqa: E402
from qwen36_resident.vllm_rows import RowsEngine  # noqa: E402

B = 8


def main():
    faulthandler.enable()
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/ttuser/experiments/qwen38/results/native/corpus_ids_40k.pt")
    ap.add_argument("--lengths", default="12288,32768")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    ids = torch.load(a.corpus)["ids"]
    ids = ids.repeat(-(-(max(lengths) + 7000 * a.reps * 2) // len(ids)) + 1)
    mesh = open_mesh()
    try:
        ck = Q.Checkpoint(Q.checkpoint_dir())
        cfg = ck.config
        layers, interval, vocab = cfg["num_hidden_layers"], cfg["full_attention_interval"], cfg["vocab_size"]
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=vocab)
        emb = Q.embedding(ck)
        C = max(PREFILL_CHUNKS)
        max_len = -(-(max(lengths) + 64) // C) * C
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
        slot = 0
        for P in lengths:
            cache = PrefixCache(int(60e9))  # (a fresh cache per length: a shorter run's entries are prefixes of these)
            res, after = {"store": [], "none": []}, []
            for rep in range(a.reps + 1):
                for what in ("store", "none"):
                    base = 7000 * (2 * rep + (what == "none"))  # (a new prompt each time: every stored one misses)
                    toks = ids[base : base + P].tolist()
                    eng.prefix_cache = cache if what == "store" else None
                    assert what == "none" or not cache.peek(toks[:-1] + [0]), "a stored prompt must miss"
                    slot = (slot + 1) % B
                    ttnn.synchronize_device(mesh)
                    t0 = time.perf_counter()
                    eng.prefill_whole(toks[:-1], slot, tables[slot], eng.pick_chunk(P - 1))
                    ttnn.synchronize_device(mesh)
                    t1 = time.perf_counter()
                    eng.flush_stores()  # (the deferred host work, outside the prefill's time)
                    ttnn.synchronize_device(mesh)
                    if rep:
                        res[what].append(1000 * (t1 - t0))
                        if what == "store":
                            after.append(1000 * (time.perf_counter() - t1))
            s, nn = sorted(res["store"])[len(res["store"]) // 2], sorted(res["none"])[len(res["none"]) // 2]
            print(
                f"{P} tokens: with the store {s:.0f} ms, without the cache {nn:.0f} ms: the store costs {s - nn:.0f} ms "
                f"(medians of {a.reps}; {[round(x) for x in res['store']]} / {[round(x) for x in res['none']]}), then "
                f"{sorted(after)[len(after) // 2]:.0f} ms of host work after the first token",
                flush=True,
            )
        print("store cost: DONE", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
