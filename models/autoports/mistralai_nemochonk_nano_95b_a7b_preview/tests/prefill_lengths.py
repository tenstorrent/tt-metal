"""Served-order prefill timing by prompt length: why a 2048-token served prompt took ~10 s TTFT after a same-shape
warm-up while 8192 took 0.84 s (served_fused3). Generator as served (caches, decode traces captured), then
prefill + 2 decode steps per case, timing TTFT and the program-cache entries each case adds (a compile shows as
new entries). Cases "a+b" are a prefill of a tokens then a continuation of b tokens (the prefix-cache split).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_lengths [cases...]
NEMOCHONK_PL_CACHE_DIFF=1: per case, the ttnn ops that added program-cache entries (op, count, model call site, and the
kernel sources of a generic_op), printed as CACHENEW lines.
The padded == unpadded check also runs 300+1500 with the MQA SDPA chunks forced equal in both modes
(NEMOCHONK_MQA_SDPA_CHUNKS=32,32): the decisive case for whether the KL of 300+1500 is k_chunk order alone."""
import os
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


def _site():
    """The innermost two model frames (file:line) of the current call stack, skipping the fused-program helper."""
    out, f = [], sys._getframe(2)
    while f is not None and len(out) < 2:
        fn = f.f_code.co_filename
        if "mistralai_nemochonk" in fn and not fn.endswith(("fused/program.py", "prefill_lengths.py")):
            out.append(f"{fn.split('mistralai_nemochonk_nano_95b_a7b_preview/')[-1]}:{f.f_lineno}")
        f = f.f_back
    return " < ".join(out) or "?"


def cache_tracer(mesh):
    """Wrap every ttnn op call: an op whose call (minus its nested ttnn op calls) adds program-cache entries is
    logged as (name, added, call site, generic_op kernel sources). Returns the log list (caller clears it)."""
    from ttnn.decorators import FastOperation

    log, stack = [], []
    orig = FastOperation.__call__

    def call(self, *a, **k):
        e0 = mesh.num_program_cache_entries()
        stack.append(0)
        try:
            return orig(self, *a, **k)
        finally:
            nested = stack.pop()
            d = mesh.num_program_cache_entries() - e0
            if stack:
                stack[-1] += d
            if d - nested > 0:
                extra = ""
                if self.python_fully_qualified_name.endswith("generic_op") and len(a) > 1:
                    try:
                        extra = " kernels " + ",".join(sorted({str(kd.kernel_source).rsplit("/", 1)[-1][:60]
                                                               for kd in a[1].kernels}))
                    except Exception:  # noqa: BLE001
                        extra = " kernels ?"
                log.append(f"{self.python_fully_qualified_name} +{d - nested} @ {_site()}{extra}")

    FastOperation.__call__ = call
    return log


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
            ids_of = {}
            for c, chunks in (("1100", None), ("300+1500", None), ("300+1500", "32,32")):
                parts = [int(x) for x in c.split("+")]
                if c not in ids_of:
                    ids_of[c] = torch.randint(1000, 100000, (1, sum(parts)), generator=gen)
                ids = ids_of[c]  # the matched rerun uses the same prompt
                if chunks:
                    os.environ["NEMOCHONK_MQA_SDPA_CHUNKS"] = chunks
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
                os.environ.pop("NEMOCHONK_MQA_SDPA_CHUNKS", None)
                (l0, t0), (l1, t1) = res["0"], res["1"]
                p0, p1 = torch.log_softmax(l0, -1), torch.log_softmax(l1, -1)
                kl = float((p0.exp() * (p0 - p1)).sum())
                ok = kl < 1e-3 and t0 == t1
                print(f"RES padded==unpadded case {c}{' mqa sdpa chunks ' + chunks if chunks else ''}: KL {kl:.2e} top1 {int(l0.argmax())}/{int(l1.argmax())} "
                      f"greedy {t0} vs {t1} {'PASS' if ok else 'FAIL'}", flush=True)
        clog = cache_tracer(mesh) if os.environ.get("NEMOCHONK_PL_CACHE_DIFF", "0") != "0" else None
        for c in cases:
            parts = [int(x) for x in c.split("+")]
            n = sum(parts)
            if clog is not None:
                clog.clear()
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
            for line in clog or ():
                print(f"CACHENEW case {c}: {line}", flush=True)
        print("RES stats", {k: v for k, v in g.stats.items() if "trace" in k}, flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
