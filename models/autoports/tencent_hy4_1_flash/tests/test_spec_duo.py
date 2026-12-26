# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Two running users by rounds in turns (tt/spec/turns.py) on the boards, through the backend as the plugin calls it.

  HY41_SPEC=3 HY41_SPEC_USERS=2 tools/djob.sh -n spec_duo -- python -u tests/test_spec_duo.py [tokens] [repeats of part 2]

1. Bits: every token of every slot must be that of single rows of the pass run alone. Prompts of 4097 to 4100 tokens of real text (the raw keys of an open group), greedy
   and at 0.9, blocks given to a slot only when it needs them, other rows' order in every run, a run cut short and taken up again in another order.
2. Speed, tokens/s for each user, one step submitted ahead, no server: 1 and 2 users at 0.9 by rounds and by the ordinary programs, on the same prompts.

It ends at once, with the reason, when steps that should go by rounds do not: nothing would have been tested then."""
import os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, DecodeStep, Reload, Sampling

AT = [0, 9000, 17000, 25000]  # where the prompts start in own_swe32k
LEN = [4100, 4097, 4098, 4099]  # past 4096: each prompt ends with a call that gives a token, as in the server; until then its slot keeps all others out of turns


def main(n, repeats):
    os.environ.setdefault("HY41_SPEC", "3")
    os.environ.setdefault("HY41_SPEC_USERS", "2")
    os.environ.setdefault("HY41_POOL_TOKENS", str(1 << 18))
    text = np.asarray(Golden("own_swe32k").tokens).astype(np.int32)
    bad = []
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 17, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        t0, v, most = time.time(), b.verify, b.spec.users
        ids = [np.r_[[PAD_ID, PAD_ID], text[a : a + k + 1]] for a, k in zip(AT, LEN)]
        blocks = [1 + 32 * s + np.arange(32) for s in range(4)]
        have = [0] * 4

        def pages(s, upto):
            k = upto // 256 + 1
            b.write_pages(s, 0, np.r_[blocks[s][:k], 0])
            have[s] = k

        def fresh(s):
            """the slot as behind its prompt"""
            pages(s, LEN[s])
            b.snapshot_load(s, s, 4096)
            b.prefill(s, ids[s][4096 : LEN[s] + 2], 4096, LEN[s], "token", GREEDY)

        for s in range(4):
            pages(s, LEN[s])
            for at in range(0, 4096, 2048):
                b.prefill(s, ids[s][at : at + 2050], at, at + 2048, "none", None)
            b.snapshot_save(s, 4096, s)

        def single(s, how):
            fresh(s)
            b.spec.stop()
            pages(s, LEN[s] + n)
            last3, out = [int(x) for x in ids[s][LEN[s] : LEN[s] + 3]], []
            v.block(last3, LEN[s], s, how)
            for _ in range(n):
                out.append(int(v.tokens(v.step())[0]))
                if v.trace is None:
                    v.capture()
            return out

        def together(slots, how, cuts):
            """steps of these slots as the plugin gives them, starting again from the host's rows at every cut -> tokens by slot, seconds from the first token on"""
            for s in slots:
                fresh(s)
            out, first = {s: [] for s in slots}, None
            for part, (a, e) in enumerate(zip([0] + cuts, cuts + [n])):
                rows, B = slots if part % 2 == 0 else slots[::-1], 1 if len(slots) == 1 else 16
                r = Reload(np.full(B, -1, np.int32), np.full(B, -1, np.int32), np.full((B, 3), PAD_ID, np.int32), [GREEDY] * B)
                for i, s in enumerate(rows):
                    r.slot_index[i], r.position[i], r.sampling[i] = s, LEN[s] + a, how[s]
                    r.last3[i] = ([int(x) for x in ids[s][LEN[s] : LEN[s] + 3]] + out[s])[a : a + 3]
                open_ = []

                def read():
                    nonlocal first
                    x = b.read_end(b.read_begin(open_.pop(0))[0])
                    first = first or time.perf_counter()
                    for i, s in enumerate(rows):
                        out[s].append(int(x[i]))

                for k in range(a, e):
                    for s in rows:
                        if (LEN[s] + k) // 256 >= have[s]:
                            pages(s, LEN[s] + k)
                    open_.append(b.decode(DecodeStep(B, "token", None if k > a else r)))
                    if len(open_) > 1:
                        read()
                while open_:
                    read()
            return out, time.perf_counter() - first

        def check(what, good, more=""):
            bad.extend([] if good else [what])
            print(f"RES {'ok   ' if good else 'WRONG'} {what} {more} [{time.time() - t0:.0f} s]", flush=True)

        hot = [Sampling(0.9, 500 + s) for s in range(4)]
        mixed = [GREEDY if s % 2 else hot[s] for s in range(4)]
        ref = {(s, how is hot): single(s, how[s]) for how in (hot, mixed) for s in range(4) if how is hot or s % 2}
        want = lambda s, how: ref[s, how is hot or s % 2 == 0]
        sets = [[0, 1], [3, 2], [1, 3], [2, 0]] + ([[0, 1, 2], [3, 1, 0]] if most > 2 else [])
        for how, name in ((hot, "all at 0.9"), (mixed, "greedy beside 0.9")):
            for slots in sets:
                for cuts in ([], [7, 8, n // 2]):
                    c0 = b.spec.counts()
                    got, _ = together(slots, how, cuts)
                    c = b.spec.counts()
                    diff = {s: next((i for i, (x, y) in enumerate(zip(got[s], want(s, how))) if x != y), None) for s in slots}
                    given = c["spec_tokens_given"] - c0["spec_tokens_given"]
                    if not given:
                        sys.exit(f"RES FAIL nothing tested: no step of slots {slots} went by rounds; most rows {b.spec.users}, slots whose prompt counts as not read to its end {b.spec.reading}")
                    check(f"slots {slots}, {name}, cuts {cuts}: {n} tokens each are those of single rows", all(d is None for d in diff.values()) and given == n * len(slots), f"first differences {diff}, {given} by rounds" * (given != n * len(slots) or any(d is not None for d in diff.values())))

        def speed(slots, users):
            b.spec.stop()
            keep, b.spec.users = b.spec.users, users
            b.spec.stop()
            spec = b.spec
            if not users:
                b.spec = None
            c0 = spec.counts()
            _, t = together(slots, hot, [])
            spec.stop()
            c = spec.counts()
            b.spec, spec.users = spec, keep
            if users and len(slots) > 1 and c["spec_starts_turns"] == c0["spec_starts_turns"]:
                sys.exit(f"RES FAIL no speed measured: slots {slots} did not go by rounds; not read to the end {b.spec.reading if b.spec else spec.reading}")
            r, g = c["spec_rounds_read"] - c0["spec_rounds_read"], c["spec_tokens_read"] - c0["spec_tokens_read"]
            return (n - 1) / t, g / max(r, 1), 1e3 * t / max(r, 1)

        table = {}
        for rep in range(repeats):
            for k in range(1, most + 1):
                for at in range(4):
                    slots = [(at + i) % 4 for i in range(k)]
                    for users in ([1, most] if k == 1 else [k]) + [0]:
                        table.setdefault((k, users), []).append(speed(slots, users))
        for (k, users), x in table.items():
            x = np.array(x)
            ordinary = f"{'one-user' if k == 1 else '16-user'} program"
            print(f"RES {k} user{'s' * (k > 1)}, {ordinary if not users else f'rounds, HY41_SPEC_USERS={users}'}: {x[:, 0].mean():.1f} tokens/s each (runs {x[:, 0].min():.1f} to {x[:, 0].max():.1f})" + (f", {x[:, 1].mean():.2f} tokens a round, {x[:, 2].mean():.2f} ms a round" if users else ""), flush=True)
        print("RES waits that gave up:", v.d.stuck(v.d.read())[:4], flush=True)
        b.close()
    print("RES", f"FAIL {bad}" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 400, int(sys.argv[2]) if len(sys.argv) > 2 else 1)
