"""The four programs that share L1 (one user, 16 users, prefill, the verify pass) loaded in one process as served, and every switch between them.

  python tests/test_spec_switch.py [rounds] [drafter]   (tools/djob.sh)   layers 0 (dense, sparse attention), 1 (engram, sparse), 2 (sliding window)
  drafter: all 42 layers, and the pass with the drafter behind it as a fifth program (it needs the 12 sparse layers' lists)

In every second round nothing is read or waited for between a and b: the host may still owe a the engram rows of its last feed when b's image is to be
loaded, and Arena.load has to wait for them (OneUser.settle).
Prefill writes positions 0-511 of slot 0; every other program then takes the text's own tokens from 512 on, so what a program gives does not
depend on which one ran before. Passes if every pair a -> b gives the logits of b that b gave at first, bit for bit; prefill as b is judged by the
one-user program behind it. That they load at all is part of the test: the arena leaves 320 B to the 16-user program's circular buffers."""
import os, sys, time

os.environ.setdefault("TT_METAL_OPERATION_TIMEOUT_SECONDS", "20")
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.spec.program import Verify
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

T, NAMES = 512, ("one", "sixteen", "verify", "prefill")


def main(rounds, drafter=False):
    names = NAMES + (("drafter",) if drafter else ())
    ck, tab, bad = Checkpoint(), E.Tables(ram=False, populate=False, keep_warm=0), 0
    text = np.r_[[PAD_ID] * 2, np.asarray(Golden("mixed4k").tokens)].astype(np.int32)  # text[p + 2]: the token of position p
    with mesh("FABRIC_1D_RING", trace=150_000_000) as m:
        W, layers, t0 = Weights(m, ck), range(42 if drafter else 3), time.time()
        one = OneUser(m, W, tab, layers, slots=2, bail=300_000_000, pool_blocks=64, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        for s in range(2):
            one.d.write_table(s, 0, 1 + 16 * s + np.arange(16))
        p = {"one": one, "sixteen": SixteenUsers(one, bail=300_000_000), "verify": Verify(one, bail=300_000_000, drafter=drafter), "prefill": Prefill(m, ck, W, tab, one.d, one.d.arena, [T], layers)}

        p["drafter"] = p["verify"]

        def go(name, wait=True):
            """a few steps of a program from position T, or the prompt -> its last logits"""
            if name == "prefill":
                p[name].chunk(0, text[: T + 2], 0, T)
                return None
            if name == "drafter":  # a pass of given tokens, its drafts, the pass of these, and drafts again
                p[name].block(text[T : T + 6], T, 0, drafts=4)
                for _ in range(2):
                    p[name].step()
                    p[name].draft()
            for i in range(0 if name == "drafter" else 3):  # one row more each time, given tokens
                if name == "one":
                    one.force(text[T + i : T + i + 3], T + i, 0)
                elif name == "sixteen":
                    p[name].force([text[T + i : T + i + 3]] + [[PAD_ID] * 3] * 15, [T + i] + [-1] * 15, [0] + [1] * 15, [GREEDY] * 16)
                else:
                    p[name].block(text[T + 8 * i : T + 8 * i + 10], T + 8 * i, 0)
                p[name].step()
            if not wait:
                return None
            ttnn.synchronize_device(m)
            x = np.asarray(p[name].d.read_logits())
            return (x if name == "verify" else x[:4] if name == "drafter" else x.reshape(-1, x.shape[-1])[:1]).copy()

        for n in names:  # in the order of tt/backend.py warmup: the prefill runs only as a trace, and its capture runs it
            if n != "prefill":
                go(n)
            if n != "drafter":  # captured by its second call
                p[n].capture()
        print(f"RES {len(names)} programs loaded and captured, {time.time() - t0:.0f} s", flush=True)
        go("prefill")
        ref = {n: go(n) for n in names if n != "prefill"}
        for r in range(rounds):
            for a in names:
                for b in names:
                    if a == b:
                        continue
                    go(a, wait=r % 2 == 0)
                    x, w = go(b), b
                    if b == "prefill":
                        x, w = go("one"), "one"
                    d = int((x != ref[w]).sum())
                    bad += d > 0 or not np.isfinite(x).all()
                    print(f"RES {'ok   ' if d == 0 else 'WRONG'} round {r}: {a} -> {b}: {d} of {x.size} logits of {w} differ", flush=True)
        for n in ("verify", "sixteen"):
            p[n].close()
        one.close()
    print("RES", "PASS" if not bad else f"FAIL: {bad}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(next((int(x) for x in a if x.isdigit()), 2), "drafter" in a)
