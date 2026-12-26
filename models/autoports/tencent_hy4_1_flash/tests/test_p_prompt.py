"""A prompt read by prefill and continued by decode, against the same tokens forced through decode one by one, and against the goldens.

  python tests/test_p_prompt.py text prompt more [sizes]   (tools/djob.sh)   prompt: its length, more: forced tokens behind it; sizes: chunk sizes, 128,512

Prefill comes first, when the state holds what the captures left (pad tokens), so a part of the state that it does not write shows
as a difference; then the forced run, which overwrites it; then prefill again: the logits must be the first ones bit for bit."""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE = 0x15A400  # what the 2048-token chain needs


def main(text, n, more, sizes):
    ck, tab, g, bad = Checkpoint(), E.Tables(), Golden(text), []
    ids = np.r_[[120002, 120002], np.asarray(g.tokens[: n + more])].astype(np.int32)  # ids[i + 2]: position i
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        t0 = time.time()
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=256, arena=arena)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        p = Prefill(m, ck, W, tab, u.d, arena, sizes)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        used = lambda: ttnn.get_memory_view(m, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank * 8
        u.capture()
        t0, was = time.time(), used()
        p.capture()
        print(f"RES prefill captured in {time.time() - t0:.1f} s, traces {used() - was} bytes per chip", flush=True)

        def prefilled():
            """-> logits of positions n - 1 .. n + more - 1, ms to the state, ms to the first token"""
            ttnn.synchronize_device(m)
            t0, at = time.perf_counter(), 0
            while at < n - 1:
                k = min(sizes[-1], n - 1 - at)
                p.chunk(0, ids[at : at + k + 2], at, k)
                at += k
            ttnn.synchronize_device(m)
            t1 = time.perf_counter()
            return tail(), (t1 - t0) * 1e3

        def tail():
            out = []
            for i in range(n - 1, n + more):
                u.force(ids[i : i + 3], i)
                u.step()
                out.append(u.d.read_logits())
            return np.stack(out)

        def show(name, ref, got):
            kl, top1 = metrics.compare(ref, got)
            print(f"RES {name}: KL mean {kl.mean():.4f}, first {kl[0]:.4f}, max {kl.max():.4f}, same top token {np.mean(top1):.3f}, n {len(kl)}", flush=True)
            return kl.mean()

        a, ms = prefilled()
        if u.d.stuck_report():
            sys.exit("RES FAIL stuck")
        for i in range(n - 1):
            u.force(ids[i : i + 3], i)
            u.step()
        b = tail()
        times = [ms]
        for _ in range(3):
            c, ms = prefilled()
            times.append(ms)
            if not np.array_equal(a, c):
                bad.append("repeat")
        kl = show("prefilled against forced", b, a)
        at = np.asarray(g.logit_positions())
        rows = np.flatnonzero((at >= n - 1) & (at < n + more))
        if len(rows):
            ref = np.asarray(g.logits()[rows])
            show("prefilled against the golden", ref, a[at[rows] - n + 1])
            show("forced against the golden", ref, b[at[rows] - n + 1])
        t0 = time.perf_counter()
        ttnn.synchronize_device(m)
        p.chunk(0, ids[: min(n - 1, sizes[-1]) + 2], 0, min(n - 1, sizes[-1])) if n - 1 <= sizes[-1] else None
        u.force(ids[n - 1 : n + 2], n - 1)
        f = u.step()
        tok = u.token(f - 0)
        first = (time.perf_counter() - t0) * 1e3
        print(f"RES SUMMARY {text} prompt {n}: prefill {min(times):.1f} ms (all {[round(t, 1) for t in times]}), with the first token {first:.1f} ms (token {tok}, by the logits {int(a[0].argmax())}); repeats {'differ' if bad else 'equal'}", flush=True)
        if not np.isfinite(a).all() or kl > 0.05:
            bad.append("logits")
        u.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]), tuple(int(x) for x in a[3].split(",")) if len(a) > 3 else (128, 512))
