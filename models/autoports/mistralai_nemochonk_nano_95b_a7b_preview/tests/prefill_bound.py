"""Bound for the steady-state TTFT (host-dispatch bound: ttft_buckets at 4e502db, 128 tokens 0.09 s, 2767 ttnn op
calls, 0.062 s inside the op dispatch): per prompt length, after a warm call,
- host: the prefill + first-token sample enqueue time and its device sync (steady state, no recapture);
- ops: ttnn op calls per call, and per model call site (cProfile callers of the op dispatch);
- device: the same prefill + sample captured in a trace and replayed (host writes inside the call replay the warm
  call's tensors: timing only, values not checked), i.e. the TTFT a traced prefill would give (bound).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.prefill_bound [lengths...]"""
import cProfile
import pstats
import sys
import time

import torch

import ttnn

from ..tt.common import close_mesh, heartbeat, open_mesh
from ..tt.generator import NemoGenerator


class Replay:
    """Record the device tensors host writes create in one call (kept alive), hand them back in order in the next."""

    def __init__(self):
        self.mode, self.rec, self.i, self.keep = None, [], 0, set()
        self.orig = {n: getattr(ttnn, n) for n in ("from_torch", "to_device", "deallocate")}

    def _mk(self, name):
        f = self.orig[name]

        def w(*a, **k):
            dev = name == "to_device" or k.get("device") is not None
            if self.mode == "rec" and dev:
                t = f(*a, **k)
                self.rec.append(t)
                self.keep.add(id(t))
                return t
            if self.mode == "play" and dev:
                t = self.rec[self.i]
                self.i += 1
                return t
            return f(*a, **k)
        return w

    def __enter__(self):
        for n in ("from_torch", "to_device"):
            setattr(ttnn, n, self._mk(n))
        dealloc = self.orig["deallocate"]
        ttnn.deallocate = lambda t, *a, **k: None if id(t) in self.keep else dealloc(t, *a, **k)
        return self

    def __exit__(self, *exc):
        for n, f in self.orig.items():
            setattr(ttnn, n, f)


def main():
    lens = [int(v) for v in sys.argv[1:]] or [128, 512, 2048, 8192]
    mesh = open_mesh()
    try:
        with heartbeat("prefill_bound"):
            g = NemoGenerator(mesh, max_batch=16, max_seq_len=65536)
            g.allocate_caches(256)
            g.prepare_traces()
        g.set_sampling(top_k=1, top_p=0.0, temperature=0.0, seed=0)
        pt = torch.arange(0, 128, dtype=torch.int32).reshape(1, -1)
        gen = torch.Generator().manual_seed(0)
        for n in lens:
            ids = torch.randint(1000, 100000, (1, n), generator=gen)

            def call():
                g.prefill(ids, [0], [n], [0], pt, [True])
                g.sampler(g.logits, tt_out_tok=g.prefill_tokens)

            for _ in range(2):  # compile, then steady state
                call()
                ttnn.synchronize_device(mesh)
            hs = []
            for _ in range(3):
                t0 = time.perf_counter()
                call()
                t1 = time.perf_counter()
                ttnn.synchronize_device(mesh)
                hs.append((t1 - t0, time.perf_counter() - t1))
            enq = min(h[0] for h in hs)
            sync = min(h[1] for h in hs)
            pr = cProfile.Profile()
            pr.enable()
            call()
            pr.disable()
            ttnn.synchronize_device(mesh)
            ps = pstats.Stats(pr)
            nops = sum(v[0] for k, v in ps.stats.items() if k[2] == "_tracked_fast_operation_call")
            op_t = sum(v[3] for k, v in ps.stats.items() if k[2] == "_tracked_fast_operation_call")
            print(f"RES len {n:5d} host: enqueue {enq * 1e3:7.1f} ms + sync {sync * 1e3:6.1f} ms; ttnn op calls {nops} "
                  f"({op_t * 1e3:.1f} ms in the op dispatch, {op_t / max(nops, 1) * 1e6:.1f} us/op)", flush=True)
            sites = {}
            for k, v in ps.stats.items():
                if k[2] == "_tracked_fast_operation_call":
                    for ck, cv in v[4].items():
                        site = f"{ck[0].split('preview/')[-1]}:{ck[1]}({ck[2]})"
                        n0, t0_ = sites.get(site, (0, 0.0))
                        sites[site] = (n0 + cv[1], t0_ + cv[3])
            print("RES   op call sites (calls, ms in the op dispatch):", flush=True)
            for site, (c, t) in sorted(sites.items(), key=lambda kv: -kv[1][1])[:25]:
                print(f"RES   {c:5d} {t * 1e3:6.1f}  {site}", flush=True)
            # device bound: the call captured in a trace and replayed
            try:
                with Replay() as rp:
                    rp.mode = "rec"
                    call()
                    ttnn.synchronize_device(mesh)
                    rp.mode = "play"
                    g._eager_since_capture = True
                    with g._no_cache_misses():
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        try:
                            call()
                        finally:
                            ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    assert rp.i == len(rp.rec), (rp.i, len(rp.rec))
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    ts.append(time.perf_counter() - t0)
                ttnn.release_trace(mesh, tid)
                for t in rp.rec:
                    ttnn.deallocate(t)
                print(f"RES len {n:5d} device (traced prefill + sample, {len(rp.rec)} host writes replayed): "
                      f"min {min(ts) * 1e3:.1f} ms median {sorted(ts)[2] * 1e3:.1f} ms", flush=True)
            except Exception as e:  # report what blocks a traced prefill
                print(f"RES len {n:5d} device trace: FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)
                ttnn.synchronize_device(mesh)
        print("RES stats", {k: v for k, v in g.stats.items() if "trace" in k}, flush=True)
        print("RES prefill_bound done", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
