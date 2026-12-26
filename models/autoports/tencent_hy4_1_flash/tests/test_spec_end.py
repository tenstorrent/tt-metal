# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Drafts at the very end of a full context: a reply whose last token is number 1,048,576, and another slot that must not notice.

  HY41_SPEC=3 HY41_BAIL=300000000 tools/djob.sh -n spec_end -- python -u tests/test_spec_end.py

The full slot's page table repeats the blocks of an 8192-token prompt (as tests/test_model.py contexts) but for its last two columns: what the text says does not
matter here, the positions do. From 1,048,064 on it writes 511 tokens in rounds; they must be those of single rows of the pass. The witness, 100 tokens in rounds
behind 3072 tokens in another slot, runs before and after without the program's image being loaded again, and the 64 B behind the page table in every K core's L1
are compared. Last, the same with loop.END out of reach: the drafter's rows then look past the table, and the test has to see it."""
import os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID, DecodeStep, Reload, Sampling
from models.autoports.tencent_hy4_1_flash.tt.decode.program import S

FULL, BASE, START, WIT = 1 << 20, 8192, (1 << 20) - 512, 3072


def main():
    os.environ.setdefault("HY41_SPEC", "3")
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_POOL_TOKENS"] = str(1 << 20)
    ids = np.r_[[PAD_ID, PAD_ID], np.asarray(Golden("own_swe32k").tokens[: BASE + 8])].astype(np.int32)
    hot, bad = Sampling(0.9, 77), []
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, FULL, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        t0, v = time.time(), b.verify
        base = np.arange(1, 1 + BASE // 256)
        own, wit = np.arange(100, 102), np.arange(110, 110 + (WIT + 512) // 256)
        b.write_pages(0, 0, np.r_[base, 0]), b.write_pages(1, 0, np.r_[np.resize(base, 4094), own]), b.write_pages(2, 0, np.r_[wit, 0])
        for slot, n, snap in ((0, BASE, 0), (2, WIT, 1)):
            for at in range(0, n, 2048):
                e = min(n, at + 2048)
                b.prefill(slot, ids[at : e + 2], at, e, "none", None)
            b.snapshot_save(slot, n, snap)

        def rounds(slot, snap, pos, last3, n):
            b.snapshot_load(snap, slot, pos)
            step, out, open_ = Reload(np.array([slot], np.int32), np.array([pos], np.int32), np.array([last3], np.int32), [hot]), [], []
            for _ in range(n):  # one step submitted ahead, as the plugin does
                open_.append(b.read_begin(b.decode(DecodeStep(1, "token", step)))[0])
                step = None
                if len(open_) > 1:
                    out.append(int(b.read_end(open_.pop(0))[0]))
            out += [int(b.read_end(h)[0]) for h in open_]
            b.spec.stop()
            ttnn.synchronize_device(m)
            return np.array(out)

        def behind():  # the words behind the page table: weights
            a = v.d.read()[:, [v.d.ix[c] for c in v.d.r.d]]
            return a[..., (S.DBLK + S.PT + S.PTPAGE) // 4 :][..., :16].copy()

        w3 = [int(x) for x in ids[WIT : WIT + 3]]
        f3 = [int(x) for x in ids[BASE : BASE + 3]]
        witness, full = lambda: rounds(2, 1, WIT, w3, 100), lambda: rounds(1, 0, START, f3, FULL - 1 - START)

        def check(what, good, more=""):
            bad.extend([] if good else [what])
            print(f"RES {'ok   ' if good else 'WRONG'} {what} {more} [{time.time() - t0:.0f} s]", flush=True)

        w, l1 = witness(), behind()
        check("the witness repeats", np.array_equal(w, witness()) and np.array_equal(l1, behind()))
        b.snapshot_load(0, 1, START)
        single, last3 = [], list(f3)
        for q in range(START, FULL - 1):
            single.append(v.single(last3, q, 1, hot))
            last3 = last3[1:] + single[-1:]
            if v.trace is None:
                v.capture()
        before = b.stats()
        v.trace, kept = None, v.trace  # the last single rows as in the server, which has no trace of the pass alone
        got = full()
        v.trace = kept
        after = b.stats()
        diff = np.flatnonzero(got != np.array(single))
        check(f"{len(got)} tokens to number {START + 1 + len(got)} by rounds are those of single rows", not len(diff), f"first differences {[START + 1 + int(i) for i in diff[:5]]}; rounds read {after['spec_rounds_read'] - before['spec_rounds_read']}, last tokens {got[-5:].tolist()}")
        check("the words behind the page table are as before", np.array_equal(l1, behind()))
        check("the witness's tokens are as before", np.array_equal(w, witness()))
        b.spec.end = 1 << 40  # the rule away
        try:
            full()
            changed = int((behind() != l1).any(-1).sum())
            x = witness()
            check("without the rule the test sees it", changed > 0, f"{changed} of {4 * S.K} cores' words changed; {int((x != w).sum())} of 100 of the witness's tokens differ")
        except RuntimeError as e:
            print("RES without the rule: ended with", str(e)[:200], "; words changed on", int((behind() != l1).any(-1).sum()), "cores", flush=True)
        print("RES waits that gave up:", v.d.stuck(v.d.read())[:4], flush=True)
        b.close()
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
