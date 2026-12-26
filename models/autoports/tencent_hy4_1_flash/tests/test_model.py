"""The whole one-user decode step against the fp32 goldens: the text's tokens are forced one after the other (this also fills
all state), logits compared at the scored positions, then a free run for the time per step.

  python tests/test_model.py reason [first tokens]     KL, top-1 on the model-written tokens; ms per step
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


def main(text, n):
    g, ck = Golden(text), Checkpoint()
    n = min(n, len(g.tokens))
    keep = metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[:n]
    print(f"RES {text}: {n} positions, {keep.sum()} scored")
    t0 = time.time()
    tab = E.Tables() if "disk" not in sys.argv else E.Tables(ram=False, populate=False, keep_warm=0)  # as served: tables in RAM
    print(f"RES lookup tables after {time.time() - t0:.1f} s", flush=True)
    with mesh("FABRIC_1D_RING", trace=100_000_000) as m:
        t0 = time.time()
        part = sys.argv[sys.argv.index("layers") + 1].split("-") if "layers" in sys.argv else (0, 41)
        u = OneUser(m, Weights(m, ck), tab, range(int(part[0]), int(part[1]) + 1), bail=300_000_000)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        hist = [120002, 120002] + g.tokens[:n].tolist()
        u.force(hist[:3], 0)
        u.step()
        bad = u.d.stuck_report()
        print(f"RES first step after {time.time() - t0:.1f} s", flush=True)
        if bad:
            sys.exit("the first step got stuck")
        first = 1
        if "careful" in sys.argv:  # two untraced and two traced steps, each looked at before the next
            for first in range(1, 5):
                if first == 3:
                    u.capture()
                    print("RES captured", flush=True)
                u.force(hist[first : first + 3], first)
                u.step()
                print(f"RES step {first} submitted", flush=True)
                if u.d.stuck_report():
                    sys.exit("stuck")
                print(f"RES step {first} ended", flush=True)
            first += 1
        else:
            u.capture()
        t0, got = time.time(), np.zeros((int(keep.sum()), 120832), np.float32)
        k = int(keep[0])
        if k:
            got[0] = u.d.read_logits()
        for i in range(first, n):
            u.force(hist[i : i + 3], i)
            u.step()
            if keep[i]:
                got[k] = u.d.read_logits()
                k += 1
            if i % 256 == 0:
                print(f"RES position {i}, {time.time() - t0:.1f} s", flush=True)
        ttnn.synchronize_device(m)
        print(f"RES forced {n} positions in {time.time() - t0:.1f} s", flush=True)
        bad |= u.d.stuck_report()
        steps = 200
        t0 = time.perf_counter()
        for _ in range(steps):
            f = u.step()
        ttnn.synchronize_device(m)
        dt = (time.perf_counter() - t0) / steps
        print(f"RES free run: {dt * 1e3:.3f} ms per step")
        out = [u.token(f - i) for i in range(12)][::-1]
        bad |= u.d.stuck_report()
        u.close()
    kl, top1 = metrics.compare(g.logits()[:n][keep], got)
    pos = np.flatnonzero(keep)
    for name, s in metrics.buckets(kl, top1, pos, [0, 512, 1024, 2048]):
        print("RES", name, s)
    print("RES last tokens", out)
    print("RES", "FAIL" if bad else "done")


if __name__ == "__main__":
    main(sys.argv[1], next((int(a) for a in sys.argv[2:] if a.isdigit()), 1 << 20))
