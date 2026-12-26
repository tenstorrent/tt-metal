"""The whole one-user decode step against the fp32 goldens: the text's tokens are forced one after the other (this also fills
all state), logits compared at the scored positions, then a free run for the time per step.

  python tests/test_model.py reason,code [first tokens]   KL, top-1 on the model-written tokens; ms per step
  python tests/test_model.py reason 8 layers 0-3 disk  only these layers between embedding and LM head: does a step end, no comparison; careful: one step at a time"""
import sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights


def score(g, n, got):
    keep = metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[:n]
    kl, top1 = metrics.compare(g.logits()[:n][keep], got)
    for name, s in metrics.buckets(kl, top1, np.flatnonzero(keep), [0, 512, 1024, 2048, 4096]):
        print("RES", name, s, flush=True)


def main(texts, limit):
    ck, bad = Checkpoint(), False
    t0 = time.time()
    tab = E.Tables() if "disk" not in sys.argv else E.Tables(ram=False, populate=False, keep_warm=0)  # as served: tables in RAM
    print(f"RES lookup tables after {time.time() - t0:.1f} s", flush=True)
    with mesh("FABRIC_1D_RING", trace=100_000_000) as m:
        t0 = time.time()
        part = sys.argv[sys.argv.index("layers") + 1].split("-") if "layers" in sys.argv else (0, 41)
        u = OneUser(m, Weights(m, ck), tab, range(int(part[0]), int(part[1]) + 1), bail=300_000_000)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        for text in texts:
            g = Golden(text)
            n = min(limit, len(g.tokens))
            keep = metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[:n]
            print(f"RES {text}: {n} positions, {keep.sum()} scored", flush=True)
            hist, first = [120002, 120002] + g.tokens[:n].tolist(), 0
            if u.trace is None:  # untraced, each looked at before the next; careful: also the first two traced ones
                for first in range(4 if "careful" in sys.argv else 1):
                    if first == 2:
                        u.capture()
                    u.force(hist[first : first + 3], first)
                    u.step()
                    if u.d.stuck_report():
                        sys.exit(f"step {first} got stuck")
                    print(f"RES step {first} ended", flush=True)
                    if keep[first]:
                        sys.exit("the first positions are not to be scored")
                first += 1
                if u.trace is None:
                    u.capture()
            t0, got, k = time.time(), np.zeros((int(keep.sum()), 120832), np.float32), 0
            for i in range(first, n):
                u.force(hist[i : i + 3], i)
                u.step()
                if keep[i]:
                    got[k] = u.d.read_logits()
                    k += 1
                if i % 512 == 511:
                    print(f"RES position {i + 1}, {time.time() - t0:.1f} s", flush=True)
            ttnn.synchronize_device(m)
            print(f"RES forced {n} positions in {time.time() - t0:.1f} s", flush=True)
            steps = 200
            t0 = time.perf_counter()
            for _ in range(steps):
                f = u.step()
            ttnn.synchronize_device(m)
            print(f"RES free run from position {n}: {(time.perf_counter() - t0) / steps * 1e3:.3f} ms per step")
            print("RES its last tokens", [u.token(f - i) for i in range(12)][::-1])
            stuck = u.d.stuck_report()
            bad |= stuck
            if k and part == (0, 41):
                score(g, n, got)
            if stuck:
                break
        u.close()
    print("RES", "FAIL" if bad else "done")


if __name__ == "__main__":
    main(sys.argv[1].split(","), next((int(a) for a in sys.argv[2:] if a.isdigit()), 1 << 20))
