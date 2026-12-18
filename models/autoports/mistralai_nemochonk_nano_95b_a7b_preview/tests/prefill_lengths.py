"""Served-order prefill timing by prompt length: why a 2048-token served prompt took ~10 s TTFT after a same-shape
warm-up while 8192 took 0.84 s (served_fused3). Generator as served (caches, decode traces captured), then
prefill + 2 decode steps per case, timing TTFT and the program-cache entries each case adds (a compile shows as
new entries). Cases "a+b" are a prefill of a tokens then a continuation of b tokens (the prefix-cache split).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_lengths [cases...]"""
import os
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def entries(mesh):
    f = getattr(mesh, "num_program_cache_entries", None)
    return f() if f else -1


def main():
    cases = sys.argv[1:] or ["2048", "2047", "2049", "1500", "3000", "100", "8192", "1024+128", "2048+128",
                             "3072+300", "5120+640", "6144+2000"]
    mesh = open_mesh()
    try:
        with heartbeat("prefill_lengths"):
            g = NemoGenerator(mesh, max_batch=1, max_seq_len=65536)
            g.allocate_caches(320)
            # the server's order (vLLM: warmup_model_prefill, then warmup_model_decode -> prepare_traces): a prefill
            # warm-up that leaves a live L1 buffer in the decode reservation fails the decode build here, as it did
            # in the served job compile_all2 (static CB clash in the fused MQA decode at the first decode warm-up)
            if os.environ.get("NEMOCHONK_WARM_PREFILL", "1") != "0":
                t = time.perf_counter()
                done = g.warm_prefill(8192, 320)
                print(f"RES warm_prefill {time.perf_counter() - t:.1f} s {done}", flush=True)
            g.prepare_traces()
            print("RES decode traces built after the prefill warm-up: PASS", flush=True)
            if os.environ.get("NEMOCHONK_PL_WARM_ONLY", "0") != "0":
                return
        pt = torch.arange(0, 320, dtype=torch.int32).reshape(1, -1)
        gen = torch.Generator().manual_seed(0)
        g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
        # padded == unpadded: the same prompt (and a continuation) with buckets on and off; last-position logits and
        # 8 greedy decode tokens must agree (bucket padding is masked out, so only reduction-order noise may differ)
        if os.environ.get("NEMOCHONK_PREFILL_BUCKETS", "0") != "0":
            for c in ("1100", "300+1500"):
                parts = [int(x) for x in c.split("+")]
                ids = torch.randint(1000, 100000, (1, sum(parts)), generator=gen)
                res = {}
                for mode in ("0", "1"):
                    os.environ["NEMOCHONK_PREFILL_BUCKETS"] = mode
                    s = 0
                    for j, p in enumerate(parts):
                        g.prefill(ids, [s], [s + p], [0], pt, [j == len(parts) - 1])
                        s += p
                    lg = g.read_logits_rows([0])[0].float()
                    first = int(lg.argmax())
                    g.refresh_inputs(torch.tensor([first], dtype=torch.int32), torch.tensor([s], dtype=torch.int32),
                                     pt[:, : g.W])
                    toks = [first]
                    for _ in range(7):
                        g.decode(sample=True)
                        toks.append(int(g._read0(g.tokens).flatten()[0]))
                    res[mode] = (lg, toks)
                os.environ["NEMOCHONK_PREFILL_BUCKETS"] = "1"
                (l0, t0), (l1, t1) = res["0"], res["1"]
                p0, p1 = torch.log_softmax(l0, -1), torch.log_softmax(l1, -1)
                kl = float((p0.exp() * (p0 - p1)).sum())
                ok = kl < 1e-3 and t0 == t1
                print(f"RES padded==unpadded case {c}: KL {kl:.2e} top1 {int(l0.argmax())}/{int(l1.argmax())} "
                      f"greedy {t0} vs {t1} {'PASS' if ok else 'FAIL'}", flush=True)
        for c in cases:
            parts = [int(x) for x in c.split("+")]
            n = sum(parts)
            ids = torch.randint(1000, 100000, (1, n), generator=gen)
            e0 = entries(mesh)
            t0 = time.perf_counter()
            s = 0
            for j, p in enumerate(parts):
                last = j == len(parts) - 1
                g.prefill(ids, [s], [s + p], [0], pt, [last])
                s += p
            first = int(g.sample_prefill([0])[0])
            ttft = time.perf_counter() - t0
            e1 = entries(mesh)
            ids1 = torch.tensor([first], dtype=torch.int32)
            g.refresh_inputs(ids1, torch.tensor([n], dtype=torch.int32), pt[:, : g.W])
            t1 = time.perf_counter()
            for _ in range(2):
                g.decode(sample=True)
            ttnn.synchronize_device(mesh)
            print(f"RES case {c:>10} ttft {ttft:7.3f}s new_cache_entries {e1 - e0:5d} "
                  f"decode2 {(time.perf_counter() - t1) * 1e3:7.1f} ms entries_after_decode {entries(mesh) - e1}",
                  flush=True)
        print("RES stats", {k: v for k, v in g.stats.items() if "trace" in k}, flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
