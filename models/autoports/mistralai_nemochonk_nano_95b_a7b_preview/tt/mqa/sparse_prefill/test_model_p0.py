"""Whole model (generator as served): prefix-hit continuations with the shape-stable MQA prefill
(NEMOCHONK_PREFILL_P0_BUCKETS=1, with NEMOCHONK_PREFILL_BUCKETS=1 chunk rows).

Per case "p0+n": the prefix [0, p0) is prefilled (stable path, 8192-token chunks), then the continuation:
  warm-up: prefix to q + continuation (q, n) at another start q with the same buckets (flag on);
  measured: prefix to p0 + continuation (p0, n), flag on: new program-cache entries of the continuation must be 0;
  reference: prefix to p0 + continuation, flag off, twice (first call compiles, second is the warm same-shape time);
  padded == unpadded: last-position logits flag on vs flag off (KL < 1e-3, same top-1).
TIME lines: continuation TTFT (prefill + device sample) flag on vs flag off warm, and the flag-off first call.
Run: python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_model_p0 [cases]
     (LANE=all snapjob)
"""
import os
import sys
import time

import torch

import ttnn

from ...common import close_mesh, heartbeat, open_mesh
from ...generator import NemoGenerator
from .test_p0_buckets import warm_start

FLAG = "NEMOCHONK_PREFILL_P0_BUCKETS"


def entries(mesh):
    f = getattr(mesh, "num_program_cache_entries", None)
    return f() if f else -1


def main():
    cases = sys.argv[1:] or ["1024+128", "2048+128", "3072+300", "5120+640", "6144+2000", "9000+700", "3037+263",
                             "32768+1000", "49152+2000"]
    cases = [tuple(int(x) for x in c.split("+")) for c in cases]
    os.environ["NEMOCHONK_PREFILL_BUCKETS"] = "1"
    os.environ[FLAG] = "1"
    mesh = open_mesh()
    nd = int(mesh.shape[1])
    fails = []
    try:
        total = max(p + n for p, n in cases)
        with heartbeat("test_model_p0"):
            g = NemoGenerator(mesh, max_batch=1, max_seq_len=65536)
            nblk = (total + g.block_size - 1) // g.block_size + 8
            g.allocate_caches(nblk)
            g.prepare_traces()
        pt = torch.arange(0, nblk, dtype=torch.int32).reshape(1, -1)
        ids = torch.randint(1000, 100000, (1, total), generator=torch.Generator().manual_seed(0))
        g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)

        def prefix(p0):
            os.environ[FLAG] = "1"
            s = 0
            while s < p0:
                e = min(p0, s + 8192)
                g.prefill(ids, [s], [e], [0], pt, [False])
                s = e
            ttnn.synchronize_device(mesh)

        def cont(p0, n, flag):
            prefix(p0)
            os.environ[FLAG] = flag
            e0 = entries(mesh)
            t = time.perf_counter()
            g.prefill(ids, [p0], [p0 + n], [0], pt, [True])
            first = int(g.sample_prefill([0])[0])
            dt = time.perf_counter() - t
            e1 = entries(mesh)
            lg = g.read_logits_rows([0])[0].float()
            os.environ[FLAG] = "1"
            return lg, first, dt, e1 - e0

        for p0, n in cases:
            tag = f"{p0}+{n}"
            q = warm_start(p0, n, nd)
            cont(q, n, "1")
            l1, f1, t1, new1 = cont(p0, n, "1")
            _, _, t0c, _ = cont(p0, n, "0")
            l0, f0, t0, _ = cont(p0, n, "0")
            a, b = torch.log_softmax(l0, -1), torch.log_softmax(l1, -1)
            kl = float((a.exp() * (a - b)).sum())
            ok = new1 == 0 and kl < 1e-3 and f0 == f1
            print(f"RES {tag} (warm-up at {q}): new programs {new1}; KL(off||on) {kl:.2e} top1 {f0}/{f1} "
                  f"{'PASS' if ok else 'FAIL'}", flush=True)
            print(f"TIME {tag}: continuation TTFT stable {t1:.3f} s | default warm {t0:.3f} s, first call {t0c:.3f} s",
                  flush=True)
            if not ok:
                fails.append(tag)
    finally:
        os.environ[FLAG] = "0"
        close_mesh(mesh)
    print("FAILS", fails, flush=True)


if __name__ == "__main__":
    main()
