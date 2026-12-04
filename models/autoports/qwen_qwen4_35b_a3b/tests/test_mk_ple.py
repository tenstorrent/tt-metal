# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PLE stage (layer 1), device part built so far (tt/mk/ple_stage.py): decode state -> n-gram rows (on device) ->
table lookup in the head-sharded DRAM table -> all-gather of the embedding over the fabric -> key | value
projection (bf8), vs the fp32 goldens (decode_P200_T8 layer_01.pt; user u <- decode step u % 8):
  rows == golden ple.ngram_rows (exact), emb == golden ple.emb (exact, bf16 table), identical on all chips;
  value vs golden ple.value (pcc), key vs emb @ key_proj.T in fp32 (pcc); stage end times.
  tools/devjob.sh ple 1800 python models/autoports/qwen_qwen4_35b_a3b/tests/test_mk_ple.py --B 1 8
"""

import argparse
import sys
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_gr import worker_cores
from models.autoports.qwen_qwen4_35b_a3b.tests.test_mk_head import pcc, stage_times
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

GOLD = "/home/ubuntu/bringup/ref/goldens/decode_P200_T8"
PRODUCER = (4, 4)


def host_rows(tok, c0, c1):
    """the device's rule in python (int64, no wrap: products < 2^63) -> 16 global rows"""
    sh2 = PS.EOS if c1 == PS.EOS else c0
    m2 = (tok * PS.MULS[0]) ^ (c1 * PS.MULS[1])
    m3 = m2 ^ (sh2 * PS.MULS[2])
    return m2, m3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, nargs="+", default=[1, 8])
    p.add_argument("--wdtype", default="bf8")
    p.add_argument("--ncores", type=int, default=4)
    args = p.parse_args()
    ck = Checkpoint()
    gold = torch.load(f"{GOLD}/layer_01.pt")
    ids = torch.load(f"{GOLD}/final.pt")["token_ids"]
    wk, wv = ck.text("layers.1.ple.key_proj.weight"), ck.text("layers.1.ple.value_proj.weight")
    sizes = ck.text("layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", None).tolist()
    offs = ck.text("layers.1.ple.ple_embedding.ngram_heads_offsets", None).tolist()
    # host check of the simplified rule vs the golden rows
    ok = True
    for t in range(8):
        tok, c0, c1 = int(ids[200 + t]), int(ids[198 + t]), int(ids[199 + t])
        m2, m3 = host_rows(tok, c0, c1)
        rows = [(m2 if h < 8 else m3) % sizes[h] + offs[h] for h in range(16)]
        if rows != gold["ple.ngram_rows"][t].tolist():
            print(f"host rule FAIL at step {t}")
            ok = False
    print("host n-gram rule vs golden:", "PASS" if ok else "FAIL", flush=True)
    mesh = open_mesh()
    try:
        t0 = time.time()
        table = PS.PleTable(mesh)
        print(f"table upload: {[round(s, 1) for s in table.upload_s]} s per slot, total {time.time() - t0:.0f} s",
              flush=True)  # fmt: skip
        for B in args.B:
            b = MkBuilder(mesh, batch=B, probe=True)
            lanes = [tuple(l) for l in DEFAULT_LANES]
            workers = worker_cores(b, [PRODUCER] + lanes)
            state = HS.DecodeState(mesh)
            pl = PS.add_ple(b, table, state, PRODUCER, workers[: args.ncores], wk, wv, wdtype=args.wdtype)
            prog = b.build()
            steps = [u % 8 for u in range(B)]
            rows = HS.DecodeState.rows([ids[200 + t] for t in steps], [200 + t for t in steps],
                                       [(ids[198 + t], ids[199 + t]) for t in steps], [0] * B, [0.0] * B, [32] * B,
                                       [1.0] * B)  # fmt: skip
            state.set(rows)
            prog.run()
            ttnn.synchronize_device(mesh)
            g_rows = gold["ple.ngram_rows"][steps]
            for c in range(4):
                r = PS.read_rows(pl, B, c)
                if not torch.equal(r, g_rows[:, 4 * c : 4 * c + 4]):
                    print(f"  FAIL chip {c} rows {r[:2].tolist()} vs {g_rows[:2, 4 * c : 4 * c + 4].tolist()}")
                    ok = False
            g_emb = gold["ple.emb"][steps]
            e0 = PS.read_emb(pl, B, 0)
            for c in range(4):
                e = PS.read_emb(pl, B, c)
                if not torch.equal(e, g_emb):
                    print(f"  FAIL chip {c} emb: max|err| {float((e - g_emb).abs().max())}")
                    ok = False
            kv = [pl.kv.result(c, B) for c in range(4)]
            same = all(torch.equal(kv[0], k) for k in kv[1:])
            key_ref = e0 @ wk.T
            val = kv[0][:, 8192:]
            key = kv[0][:, :8192]
            pv = min(pcc(val[u], gold["ple.value"][steps[u]]) for u in range(B))
            pk = min(pcc(key[u], key_ref[u]) for u in range(B))
            print(f"B={B}: rows/emb {'ok' if ok else 'FAIL'}; kv identical on chips {same}; value pcc (min over users) "
                  f"{pv:.6f}; key pcc {pk:.6f}", flush=True)  # fmt: skip
            ok &= same and pv > 0.999 and pk > 0.999
            for _ in range(5):
                prog.run()
            ttnn.synchronize_device(mesh)
            print(f"B={B} stage ends (µs):", " ".join(f"{n} {t:.1f}" for n, t in stage_times(prog)), flush=True)
            del prog, pl
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
