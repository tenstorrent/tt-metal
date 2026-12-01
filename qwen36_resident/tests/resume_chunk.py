# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""(다-1) a cached prefix's resumed prefill at its own PP chunk, on the real engine (vllm_rows.RowsEngine through the
host prefix cache, prefix_laps): for each restored context h (--ctx) a prompt of h tokens is prefilled and stored
(an entry at h), then for each tail T (--tails) the same prompt + T tokens hits it with the resumed run forced to each
chunk size (and once as RESUME_CHUNK picks it: "auto"). Per run: the tail prefill's time (synchronized), the next-token
logits against the 1,024 run's (max |diff|, argmax, the reference top-1 margin) and a --greedy token continuation
against it (the near-tie class: lossless option A). The first pass at each chunk (compiles) is repeated, not reported.
usage: python -m qwen36_resident.tests.resume_chunk [--ctx 6144,12288,32768] [--tails 64,200,500,900] [--greedy 16]
"""

import argparse
import faulthandler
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
    ap.add_argument("--ctx", default="6144,12288,32768")
    ap.add_argument("--tails", default="64,200,500,900")
    ap.add_argument("--greedy", type=int, default=16)
    a = ap.parse_args()
    ctxs = [int(x) for x in a.ctx.split(",")]
    tails = [int(x) for x in a.tails.split(",")]
    ids = torch.load(a.corpus)["ids"]
    need = max(ctxs) + max(tails) + 8
    ids = ids.repeat(-(-need // len(ids)) + 1)
    mesh = open_mesh()
    ok = True
    try:
        ck = Q.Checkpoint(Q.checkpoint_dir())
        cfg = ck.config
        layers, interval, vocab = cfg["num_hidden_layers"], cfg["full_attention_interval"], cfg["vocab_size"]
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=vocab)
        emb = Q.embedding(ck)
        C = max(PREFILL_CHUNKS)
        max_len = -(-(max(ctxs) + max(tails) + 64) // C) * C
        max_pos = max_len + a.greedy + 64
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
        print(f"chunks {PREFILL_CHUNKS}", flush=True)

        def step(slot, tok, pos):
            x0 = torch.zeros(B, 5120)
            x0[slot] = emb[int(tok)].float()
            p = [0] * B
            p[slot] = pos
            m.step(m.token_state(x0, p, active=[s == slot for s in range(B)], preserve=True))
            ttnn.synchronize_device(mesh)
            return m.logits()[slot, :, : d.vocab_chip].reshape(-1)[:vocab].float().clone()

        def hit(prompt, slot, chunk):
            """the prompt (all but its last token) through the cache with the resumed run at `chunk` (None: auto),
            then its next-token logits and a greedy continuation; (tail ms, chunk run, logits, tokens)"""
            used = []
            eng.resume_chunk = lambda T, h, c: used.append(chunk or pp.pick_resume_chunk(T, h)) or used[-1]
            eng.prefix_laps = []
            eng.prefill_whole(prompt[:-1], slot, tables[slot], eng.pick_chunk(len(prompt) - 1))
            laps = dict(eng.prefix_laps)
            eng.prefix_laps = None
            assert "load_prefix" in laps and "restore: into the slot" in laps, f"not a hit: {list(laps)}"
            lg = step(slot, prompt[-1], len(prompt) - 1)
            toks, x, pos = [], lg, len(prompt) - 1
            for _ in range(a.greedy):
                t = int(x.argmax())
                toks.append(t)
                pos += 1
                x = step(slot, t, pos)
            return laps["prefill of the rest"] * 1000, used[-1], lg, toks

        slot = 1
        for ci, h in enumerate(ctxs):
            base = 3000 * ci
            prompt = ids[base : base + h + 1].tolist()  # (h prefilled + stored at h; its last token not)
            eng.prefill_whole(prompt[:-1], 0, tables[0], eng.pick_chunk(h))
            assert eng.prefix_cache.peek(prompt[:-1] + [0]) == h, "the entry at h"
            for T in tails:
                p2 = ids[base : base + h + T + 1].tolist()
                runs = {}
                for chunk in sorted(PREFILL_CHUNKS, reverse=True) + [None]:
                    if chunk is not None and h % chunk:
                        continue
                    for rep in range(2 if ci == 0 and T == tails[0] else 1):  # (the first use of each chunk compiles)
                        slot = slot % (B - 1) + 1
                        runs[chunk or "auto"] = hit(p2, slot, chunk)
                ref_ms, _, ref_lg, ref_toks = runs[max(PREFILL_CHUNKS)]
                top2 = ref_lg.topk(2).values
                margin = float(top2[0] - top2[1])
                for k, (ms, used, lg, toks) in runs.items():
                    same = sum(x == y for x, y in zip(toks, ref_toks))
                    first = next((i for i, (x, y) in enumerate(zip(toks, ref_toks)) if x != y), None)
                    diff = float((lg - ref_lg).abs().max())
                    print(
                        f"ctx {h} tail {T} chunk {k} (runs at {used}): tail prefill {ms:.0f} ms (vs {ref_ms:.0f} at "
                        f"{max(PREFILL_CHUNKS)}), logits max|diff| {diff:.3f} (ref top-1 margin {margin:.3f}), argmax "
                        f"{'=' if int(lg.argmax()) == int(ref_lg.argmax()) else '!='}, greedy {same}/{len(toks)} equal"
                        f"{'' if first is None else f' (first difference at {first})'}",
                        flush=True,
                    )
                    if k == "auto" and int(lg.argmax()) != int(ref_lg.argmax()) and margin > 0.5:
                        ok = False  # (a flip at a clear margin is not a near tie)
        print(f"resume chunk: {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
