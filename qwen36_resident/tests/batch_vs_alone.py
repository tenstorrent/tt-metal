# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a burst of long unique prompts costs prefilled together (PPPrefill.run_batch, the path RowsEngine.prefill_batch
takes for two or more cache misses: nothing stored) vs one by one through the host prefix cache (_prefill_cached: each
stores its last boundary, so its next turn hits) vs one by one plain (run + handoff). For each --lengths L: --n unique
L-token prompts, each mode on fresh slots; prints each mode's wall time and each prompt's ready time (a batch's prompts
are all ready at its end; one by one, each at its own finish), the median and the last.
usage: python -m qwen36_resident.tests.batch_vs_alone [--lengths 8192,16384,32768] [--n 4]
"""

import argparse
import faulthandler
import statistics
import sys
import time

import torch

import ttnn
from qwen36_resident import weights as Q
from qwen36_resident.generator_vllm import PREFILL_CHUNKS
from qwen36_resident.model import Dims, ResidentModel, State, is_attn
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
    ap.add_argument("--lengths", default="8192,16384,32768")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")]
    assert 2 * a.n <= B
    ids = torch.load(a.corpus)["ids"]
    period = len(ids)
    ids = ids.repeat(-(-(max(lengths) + 3001 * 4 * a.n) // period) + 1)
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
        eng.prefix_cache = PrefixCache(int(60e9))
        k = [0]

        def unique(L):  # (a start no other prompt of this run had, mod the corpus period: never a prefix hit)
            k[0] += 1
            s = (3001 * k[0]) % period
            return ids[s : s + L].tolist()

        def plain(toks, slot, c):
            pp.reset()
            pp.run(torch.as_tensor(toks), chunk=c)
            pp.handoff(m, len(toks), block_table=tables[slot], slot=slot)

        for L in lengths:
            c = eng.pick_chunk(L - 1)
            plain(unique(L)[:-1], 0, c)  # (warm-up: compiles at this chunk)
            ttnn.synchronize_device(mesh)
            res = {}
            for mode in ("plain", "batch", "cached"):
                prompts = [unique(L)[:-1] for _ in range(a.n)]
                slots = [(i + (a.n if mode == "batch" else 0)) % B for i in range(a.n)]
                ready = []
                t0 = time.perf_counter()
                if mode == "batch":
                    pp.run_batch([(torch.as_tensor(p), tables[s], s) for p, s in zip(prompts, slots)], m, chunk=c)
                    ttnn.synchronize_device(mesh)
                    ready = [time.perf_counter() - t0] * a.n
                else:
                    for p, s in zip(prompts, slots):
                        if mode == "plain":
                            plain(p, s, c)
                        else:
                            eng._prefill_cached(p, s, tables[s], c)
                        ttnn.synchronize_device(mesh)
                        ready.append(time.perf_counter() - t0)
                res[mode] = ready
                print(
                    f"L {L} chunk {c} {mode:6s} x{a.n}: wall {ready[-1]:.2f} s, ready median "
                    f"{statistics.median(ready):.2f} last {ready[-1]:.2f} ({', '.join(f'{x:.2f}' for x in ready)}); "
                    f"{a.n * (L - 1) / ready[-1] / 1e3:.1f}K tok/s",
                    flush=True,
                )
            b, cc = res["batch"][-1], res["cached"][-1]
            print(
                f"L {L}: one by one through the cache vs batched: wall {cc / b:.2f}x, median ready "
                f"{statistics.median(res['cached']) / statistics.median(res['batch']):.2f}x; entries "
                f"{len(eng.prefix_cache)}",
                flush=True,
            )
        print("batch vs alone: done", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0)


if __name__ == "__main__":
    main()
