# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Where a long prompt's prefill time goes on the real engine (vllm_rows.RowsEngine through the host prefix cache, its
prefix_laps diagnostics, each part synchronized): slot 0 prefills a --prompt-token prompt (a miss: the PP prefill to
the last 1,024 boundary, the handoff there, the snapshot to host, load_prefix, the rest, the final handoff), slot 1
the same prompt + --extra tokens (a hit: the restore, load_prefix, the rest, the handoff). --reps repeats both on
fresh slots (the first pass compiles). Run with and without the KV format flags (RESIDENT_KV_V_BFP2 ...) to see what a
format's handoff transcoding costs. --save p / --check p: each prefill's next-token logits (one decode step of the
prompt's last token) saved / compared bit for bit against a save (a kernel change that must not change numerics).
usage: python -m qwen36_resident.tests.prefill_laps [--prompt 16384] [--extra 300] [--reps 2] [--save p | --check p]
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
    ap.add_argument("--prompt", type=int, default=16384)
    ap.add_argument("--extra", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--save", default="")
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    ids = torch.load(a.corpus)["ids"]
    need = (a.prompt + a.extra) * (2 * a.reps)
    ids = ids.repeat(-(-need // len(ids)) + 1)
    mesh = open_mesh()
    ok = False
    try:
        ck = Q.Checkpoint(Q.checkpoint_dir())
        cfg = ck.config
        layers, interval, vocab = cfg["num_hidden_layers"], cfg["full_attention_interval"], cfg["vocab_size"]
        d = Dims(mesh.get_num_devices(), mesh.dram_grid_size().x, vocab=vocab)
        emb = Q.embedding(ck)
        C = max(PREFILL_CHUNKS)
        max_len = -(-(a.prompt + a.extra + 64) // C) * C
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

        def step(slot, tok, pos):
            x0 = torch.zeros(B, 5120)
            x0[slot] = emb[int(tok)].float()
            p = [0] * B
            p[slot] = pos
            m.step(m.token_state(x0, p, active=[s == slot for s in range(B)], preserve=True))
            ttnn.synchronize_device(mesh)
            return m.logits()[slot, :, : d.vocab_chip].reshape(-1)[:vocab].float().clone()

        lgs = []
        for rep in range(a.reps):
            base = 7000 * rep
            prompt = ids[base : base + a.prompt].tolist()
            turn2 = prompt + ids[base + a.prompt : base + a.prompt + a.extra].tolist()
            for slot, toks, what in ((2 * rep % B, prompt, "miss"), ((2 * rep + 1) % B, turn2, "hit")):
                eng.prefix_laps = []
                t0 = time.perf_counter()
                eng.prefill_whole(toks[:-1], slot, tables[slot], eng.pick_chunk(len(toks) - 1))
                ttnn.synchronize_device(mesh)
                tot = time.perf_counter() - t0
                laps = ", ".join(f"{k} {1e3 * v:.0f}" for k, v in eng.prefix_laps)
                print(f"rep {rep} {what} ({len(toks)} tokens): {1e3 * tot:.0f} ms = {laps}", flush=True)
                lgs.append(step(slot, toks[-1], len(toks) - 1))
        ok = True
        if a.save:
            torch.save(lgs, a.save)
        if a.check:
            ref = torch.load(a.check)
            same = [torch.equal(x, y) for x, y in zip(lgs, ref)]
            diff = max(float((x - y).abs().max()) for x, y in zip(lgs, ref))
            ok = all(same) and len(ref) == len(lgs)
            print(f"logits vs {a.check}: bit-identical {same} (max |diff| {diff})", flush=True)
        print(f"prefill laps: {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        close_mesh(mesh)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
