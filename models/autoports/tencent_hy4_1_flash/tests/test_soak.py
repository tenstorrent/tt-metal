# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The served device model (tt/backend.py) without a server, for as long as asked: all programs in one process as under vLLM. 16 slots hold
prompts of 130 to 38,000 tokens. Stretches of 2 to 400 steps, sampled at T = 1 with a seed per slot (with drafts: greedy, or as below), with changing sets of 1 to 16 of them, one step always submitted ahead;
between them a slot is put back to its snapshot and the end of its prompt is read again, and the next stretch starts from the host's rows.
Everything is repeated from the same state, so a slot's tokens must be the same every time it runs in the same program, beside whatever others.
A slot whose prompt ends inside a group of 4 tokens reads that end again before every stretch: the keys of its unfinished group have one place,
which later groups use too.

With HY41_SPEC=3 (drafts per round) the stretches of one user are half of all, and go through the rounds of tt/spec. Every other slot then runs at
temperature 0.9 with a seed of its own there. Their tokens are compared with a plain run, single rows of the verify pass; the first difference to the
one-user program is only counted (near ties may fall the other way, SPECULATIVE.md). After half of these stretches the last token is read only when the
next stretch has been submitted, as when a request ends under vLLM.

With HY41_SPEC_USERS=2 (or 3) so many users at once go through rounds in turns as well (tt/spec/turns.py), a third of all stretches: each one's tokens must be those of
the same single rows.

Now and then the whole of a long prompt is read again in calls of 2048 tokens, as the server's: a call returns while its chunk still runs, and one or
two steps of 16 users go between two calls, read when the next call has been submitted. The logits behind the prompt must be, bit for bit, those of
the same calls with a wait after each and nothing between them, and the steps' tokens those of the other stretches.

Batches of rows that run in parts (more groups than there is room for) must have been among them: counted on the device in some of the stretches, 0 is a failure.
HY41_SPEC_UNITS=40 makes nearly all of them run in parts. So must have been stretches by rounds that go over position 2048, where rows that attend to all groups and
rows that choose share a batch: two prompts end just before it, 0 is a failure.

A stop is reported by name with HY41_BAIL (waits give up after so many cycles), else by the backend with HY41_TRIAGE.

What everything is compared with has to be worth it: before the first stretch every slot gives its first 32 tokens behind freshly read prompts, by either program, and every later stretch has to begin with them. At the end the tokens that each slot is held against (its longest run in either program) are counted, and fewer than FEW different ones in the first 256, or fewer than 256
tokens in every slot of a program, is a failure, as are logits behind a whole prompt that are not finite. A broken state gives one token for ever and is equal to itself (1227_134238).

  HY41_BAIL=300000000 tools/djob.sh -n soak -t 2400 -- python -u tests/test_soak.py MINUTES [seed] [most rows of a stretch]"""
import json, os, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, DecodeStep, Reload, Sampling

IDS = "/home/ttuser/bringup-hy41-opus56/work/own/own_131k_prompt.json"
LENGTHS = [38076, 27058, 300, 1940, 2049, 5000, 9100, 17000, 33000, 12000, 1988, 130, 2460, 24000, 3500, 641]
EDGE = 2048  # from this position on a row chooses 511 groups; rows before it attend to all
CALL = 2048  # tokens of one prefill call of the server
FEW = 20  # different tokens in 256 that a slot's own reference has to hold
FRESH = 32  # tokens behind freshly read prompts, before the first stretch: every reference has to begin with them
MOST = 400  # steps of a stretch; with the window's 511 positions inside the ring of 1024


def prompt_ids():
    d = json.load(open(IDS))
    d = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list) and len(v) > 100000)
    return [int(v) for v in d]


def single_rows(b, last3, pos, slot, sampling, n):
    """n tokens by passes of one row, without a drafter"""
    b.spec.stop()
    v = b.verify
    v.block([int(t) for t in last3], pos, slot, sampling)
    out = []
    for _ in range(n):
        out.append(int(v.tokens(v.step())[0]))
        if v.trace is None:
            v.capture()
    return np.array(out, np.int32)


def one_user(b, last3, pos, slot, sampling, n):
    """n tokens by the one-user program, as without HY41_SPEC"""
    b.spec.stop()
    spec, b.spec, out, step = b.spec, None, [], Reload(np.array([slot], np.int32), np.array([pos], np.int32), np.array([last3], np.int32), [sampling])
    try:
        for _ in range(n):
            out.append(int(b.read_end(b.read_begin(b.decode(DecodeStep(1, "token", step)))[0])[0]))
            step = None
    finally:
        b.spec = spec
    return np.array(out, np.int32)


def main(minutes, seed, most):
    rng, ids, bail = np.random.default_rng(seed), prompt_ids(), int(os.environ.get("HY41_BAIL", 0))
    os.environ.setdefault("HY41_PREFILL", "128,512,2048")
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        spec = getattr(b, "spec", None) is not None
        turns = b.spec.users if spec else 1
        # of a slot in the stretches of one user; how16: of a slot everywhere else. Without drafts every slot samples at T = 1 with a seed of its own (the noise goes by the position, so a repeated stretch gives the same
        # tokens): decoded greedily, slot 2's text repeats itself, 14 different tokens in 256 (1227_145733, DESIGN.md)
        how = [Sampling(0.9, 1000 + s) if spec and s % 2 else GREEDY if spec else Sampling(1.0, 1000 + s) for s in range(16)]
        how16 = [GREEDY] * 16 if spec else how
        parted, late = {}, None  # parted: slot -> first token that the one-user program chooses otherwise

        def look(what):
            n, bad = 0, [(name, d) for name, d in (("one", b.u.d), ("sixteen", b.sixteen.d), *([("verify", b.verify.d)] if spec else [])) if b.arena.now == name]
            for name, d in bad:
                seen = {}
                for *_, who, wait, want, had in (k[:1] + k[2:] if name == "one" else k for k in d.stuck(d.read())):
                    seen.setdefault((_[1].rstrip("0123456789"), who, wait, want, had), []).append(f"{_[0]}:{_[1]}")
                n += len(seen)
                print(f"RES {what}: {len(seen)} kinds of waits gave up in the program '{name}'", flush=True)
                for k, cs in sorted(seen.items(), key=str)[:80]:
                    print(f"RES   {k}: {len(cs)} cores {cs[:6]}")
            print("RES last operations:", *list(b.last_ops)[-12:], sep="\nRES   ", flush=True)
            return n

        # pages from all over the server's pool, as its allocator hands them out: a page from 4,096 on has group numbers of more than 16 bits
        blocks = plan.pool_tokens // plan.kv_block
        pages, page, high = np.random.default_rng(7).permutation(np.arange(1, blocks)), 0, 0
        edge, first, hist = {}, {}, {}

        def read_whole(s):
            """prompt s from its first token, with a wait behind every call; -> its first new token"""
            for at in range(0, edge[s], CALL):
                to = min(at + CALL, edge[s])
                b.prefill(s, np.asarray(hist[s][at : to + 2]), at, to, "none", None)
            b.snapshot_save(s, edge[s], s)
            return b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], LENGTHS[s], "token", how16[s])

        def fresh(B):
            """the first FRESH tokens of every slot by the program of B users, right behind the prompts"""
            out = []
            for rows in ([[s] for s in range(16)] if B == 1 else [list(range(16))]):
                step, got = Reload(np.array(rows, np.int32), np.array([LENGTHS[s] for s in rows], np.int32), np.array([hist[s][-2:] + [first[s]] for s in rows], np.int32), [how16[s] for s in rows]), []
                for i in range(FRESH):
                    got.append(b.read_end(b.read_begin(b.decode(DecodeStep(B, "token", None if i else step)))[0]).copy())
                out += list(np.stack(got, 1).astype(np.int32))
            return {(B, s): x for s, x in enumerate(out)}
        t0 = time.time()
        for s, n in enumerate(LENGTHS):
            k = -(-(n + MOST + 2) // 256)
            b.write_pages(s, 0, pages[page : page + k].astype(np.int64)), b.write_pages(s, k, np.zeros(1, np.int64))
            high += int((pages[page : page + k] > 4095).sum())
            page += k
            at = 2500 * s
            hist[s] = [PAD_ID, PAD_ID] + ids[at : at + n]
            edge[s] = max(0, (n - 1) // 256 * 256 - 256 * int(rng.integers(0, 9)))
            first[s] = read_whole(s)
        print(f"RES {sum(LENGTHS)} prompt tokens read in {time.time() - t0:.1f} s, {page} pages of {blocks}, {high} of them above 4,095", flush=True)
        assert high or blocks <= 4096, "no page above 4,095"
        # What everything is compared with begins with tokens behind freshly read prompts, no stretch in front: a state that a stretch leaves wrong is seen from the first one on, not taken for the reference (1227_145733)
        ref, wrong = {}, 0
        for B in (16,) if spec else (1, 16):
            ref |= fresh(B)
            for s in range(16):
                got = read_whole(s)
                if got != first[s]:
                    wrong += 1
                    print(f"RES WRONG first token of slot {s}: {got}, was {first[s]}, read from the start behind {FRESH} steps of the program of {B}", flush=True)
        print(f"RES {len(ref)} references of {FRESH} tokens behind freshly read prompts, {time.time() - t0:.1f} s", flush=True)
        moved = set()  # slots that ran since they were last read again
        steps, stretches, prompts, slow, say, end = {1: 0, 16: 0}, 0, 0, 0.0, time.time() + 60, time.time() + 60 * minutes

        def again(s):
            nonlocal prompts, wrong
            b.snapshot_load(s, s, edge[s])
            got = b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], LENGTHS[s], "token", how16[s])
            prompts += 1
            moved.discard(s)
            if got != first[s]:
                wrong += 1
                print(f"RES WRONG first token of slot {s}: {got}, was {first[s]}, after {steps} steps", flush=True)

        def whole(s, among):
            """prompt s from its start; among: steps of other users between the calls"""
            nonlocal wrong, between
            read_late()
            calls = range(0, edge[s], CALL)
            pick = [o for o in range(16) if o != s and LENGTHS[o] % 4 == 0 and len(ref.get((16, o), ())) >= 2 * len(calls)] if among else []
            rows = [int(o) for o in rng.permutation(pick)[: int(rng.integers(1, 16))]]
            i, open_ = 0, []

            def read(some):
                nonlocal wrong
                for h, i in some:
                    x = b.read_end(b.read_begin(h)[0])
                    for j, o in enumerate(rows):
                        if x[j] != ref[16, o][i]:
                            wrong += 1
                            print(f"RES WRONG slot {o} (position {LENGTHS[o]}): token {i}, between the calls of prompt {s}, after {steps} steps", flush=True)

            for at in calls:
                to = min(at + CALL, edge[s])
                b.prefill(s, np.asarray(hist[s][at : to + 2]), at, to, "none", None)
                if not among:
                    ttnn.synchronize_device(m)
                read(open_)
                open_ = []
                if rows:
                    pos, last3, slot = np.full(16, -1, np.int32), np.full((16, 3), PAD_ID, np.int32), np.full(16, -1, np.int32)
                    for j, o in enumerate(rows):  # their tokens are known: the step can be submitted before the one before it is read
                        slot[j], pos[j], last3[j] = o, LENGTHS[o] + i, (hist[o][-2:] + [first[o]] + [int(v) for v in ref[16, o][: i + 1]])[i : i + 3]
                    for k in range(int(rng.integers(1, 3))):
                        open_.append((b.decode(DecodeStep(16, "token", None if k else Reload(slot, pos, last3, [how16[o] for o in rows] + [GREEDY] * (16 - len(rows))))), i))
                        i += 1
            read(open_)
            between += i
            b.snapshot_save(s, edge[s], s)
            moved.discard(s)
            return b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], LENGTHS[s], "logits", None).copy()

        def read_late():
            """the token that the last stretch of one user left unread"""
            nonlocal late, wrong
            if late:
                (h, ss, i), late = late, None
                x = b.read_end(b.read_begin(h)[0])
                for j, s in enumerate(ss):
                    if int(x[j]) != ref[1, s][i]:
                        wrong += 1
                        print(f"RES WRONG slot {s} (position {LENGTHS[s]}): token {i}, read late, after {steps} steps", flush=True)

        every = float(os.environ.get("HY41_SOAK_LOOK", 30))  # s between two looks at the devices' memory
        count, seen = time.time() + min(20, every), []  # batches in parts (s_d_map.h NU), read after a stretch now and then
        cuts = np.zeros(2, np.int64)  # in the same stretches: choices whose cut lay outside the first window of scores, all choices
        crossed = [0, 0]  # stretches by rounds that went over EDGE: of one user, of several in turns
        duo = 0  # steps of several users by rounds, also counted among those of 16
        far, wholes, between = {}, 0, 0  # slot -> logits behind its whole prompt; prompts read whole; steps between their calls
        while time.time() < end:
            if rng.random() < 0.12:
                s = int(rng.choice([s for s in range(16) if edge[s] > CALL]))
                if s not in far:
                    far[s] = whole(s, False)
                x, wholes = whole(s, True), wholes + 1
                if (x.view(np.uint32) != far[s].view(np.uint32)).any():
                    wrong += 1
                    print(f"RES WRONG logits behind the whole prompt {s} ({LENGTHS[s]} tokens): {int((x != far[s]).sum())} differ, top {x.argmax()} was {far[s].argmax()}", flush=True)
                again(s)
            k = 1 if spec and rng.random() < 0.5 else min(most, int(rng.choice([1, 2, 2, 2, 3, 3, 4, 5, 8, 12, 16])))
            if turns > 1 and k > 1 and rng.random() < 0.6:
                k = int(rng.integers(2, turns + 1))
            rows = [int(v) for v in rng.permutation(16)[:k]]
            by_rounds = spec and k <= turns
            for s in rows:
                if LENGTHS[s] % 4 and s in moved:
                    again(s)
            moved |= set(rows)
            n = int(rng.choice([2, 5, 20, 60, 150, MOST]))
            B = 1 if k == 1 else 16
            pos, last3, slot = np.full(B, -1, np.int32), np.full((B, 3), PAD_ID, np.int32), np.full(B, -1, np.int32)
            for i, s in enumerate(rows):  # the first new token, already known, is consumed first
                slot[i], pos[i], last3[i] = s, LENGTHS[s], hist[s][-2:] + [first[s]]
            samp = [(how if by_rounds or B == 1 else how16)[s] for s in rows] + [GREEDY] * (B - k)
            for j, s in enumerate(rows if by_rounds else ()):  # both plain runs once, from the same state
                if (1, s) in ref:
                    continue
                read_late()  # the host's loop keeps the lines of its last rounds only
                x = one_user(b, last3[j], int(pos[j]), s, samp[j], MOST)
                if LENGTHS[s] % 4:
                    again(s)
                ref[1, s] = single_rows(b, last3[j], int(pos[j]), s, samp[j], MOST)
                if LENGTHS[s] % 4:
                    again(s)
                    moved.add(s)
                if (x != ref[1, s]).any():
                    parted[s] = int((x != ref[1, s]).argmax())
            out, ahead = [], [b.decode(DecodeStep(B, "token", Reload(slot, pos, last3, samp)))]
            read_late()
            keep = by_rounds and n > 2 and rng.random() < 0.5
            for i in range(n):
                if i + 1 < n:
                    ahead.append(b.decode(DecodeStep(B, "token", None)))
                if keep and i == n - 1:
                    late = ahead.pop(0), rows, i
                    break
                t = time.time()
                out.append(b.read_end(b.read_begin(ahead.pop(0))[0]).copy())
                t = time.time() - t
                slow = max(slow, t)
                if bail and t > 0.15:
                    print(f"RES a step took {1000 * t:.0f} ms: step {i} of {n}, rows {rows}, after {steps} steps, {prompts} prompts", flush=True)
                    ttnn.synchronize_device(m)
                    if look("slow step"):
                        sys.exit("RES FAIL stopped")
            steps[B] += n
            duo += n * (by_rounds and k > 1)
            crossed[k > 1] += by_rounds and any(LENGTHS[s] < EDGE - 3 and LENGTHS[s] + n > EDGE + 4 for s in rows)
            if by_rounds and n >= 20 and time.time() > count and b.arena.now == "verify":
                ttnn.synchronize_device(m)
                t = time.time()
                mem = b.verify.d.read()
                b.last_ops.append(("the test read the devices' memory", round(1000 * (time.time() - t)), "ms"))
                seen.append(int(b.verify.d.parts(mem).sum()))
                cuts += b.verify.d.cuts(mem)
                count = time.time() + every
            R = 1 if by_rounds else B  # whose tokens they must be
            stretches += 1
            for i, s in enumerate(rows):
                x, r = np.array([o[i] for o in out]), ref.get((R, s), np.zeros(0, np.int32))
                c = min(len(x), len(r))
                if (x[:c] != r[:c]).any():
                    wrong += 1
                    print(f"RES WRONG slot {s} (position {LENGTHS[s]}) in the {B}-user program{' (rounds in turns)' if by_rounds and k > 1 else ''}: token {int((x[:c] != r[:c]).argmax())} of the stretch differs, rows {rows}, after {steps} steps", flush=True)
                elif len(x) > len(r):
                    ref[R, s] = x
            if rng.random() < 0.6 and not late:
                for s in rng.permutation(16)[: int(rng.integers(1, 3))]:
                    again(int(s))
            if time.time() > say:
                say += 60
                print(f"RES {steps[16]} steps of 16 users, {steps[1]} of one, {stretches} stretches, {prompts} prompts, {wholes} whole ones with {between} steps between their calls, {wrong} wrong, longest wait {1000 * slow:.0f} ms", flush=True)
        read_late()
        for B in (1, 16):
            n = {s: len(set(r[:256].tolist())) for (p, s), r in sorted(ref.items()) if p == B and len(r) >= 256}
            low = {s: ref[B, s][:12].tolist() for s, k in n.items() if k < FEW}
            wrong += len(low) + (not n)
            print(f"RES {'WRONG' if low or not n else 'ok   '} program of {B}: different tokens in the first 256 that a slot is compared with, by slot: {n}; below {FEW}: {low}", flush=True)
        bad = [s for s, x in far.items() if not np.isfinite(x).all()]
        wrong += len(bad)
        print(f"RES {'WRONG' if bad else 'ok   '} logits behind {len(far)} whole prompts finite, not in slots {bad}", flush=True)
        look("at the end")
        if spec:
            c = b.stats()
            print("RES rounds:", {k: v for k, v in c.items() if k.startswith("spec_") and k != "spec_slow"}, f"; {c['spec_tokens_read'] / max(1, c['spec_rounds_read']):.2f} tokens a round; {duo} steps of 2 to {turns} users in turns", flush=True)
            for x in c.get("spec_slow", ()):  # tt/spec/loop.py Clock
                print("RES   slow round:", x, flush=True)
            print(f"RES batches in parts: {sum(seen)} further parts in {len(seen)} stretches looked at, {sum(v > 0 for v in seen)} of them with some{'' if sum(seen) else ': WRONG, not tested'}", flush=True)
            wrong += not sum(seen)
            print(f"RES cuts outside the first window of scores: {cuts[0]} of {cuts[1]} in the same stretches{'' if cuts[1] else ': WRONG, none looked at'}", flush=True)
            wrong += not cuts[1]
            print(f"RES stretches by rounds over position {EDGE}: {crossed[0]} of one user, {crossed[1]} in turns{'' if crossed[0] and (crossed[1] or turns == 1) else ': WRONG, not tested'}", flush=True)
            wrong += not crossed[0] or (turns > 1 and not crossed[1])
            print(f"RES the one-user program chooses another token within {MOST} in {len(parted)} of {sum(k[0] == 1 for k in ref)} slots, first at (slot: token) {parted}", flush=True)
        print(f"RES {'PASS' if not wrong else 'FAIL'} {steps[16]} steps of 16 users, {steps[1]} of one, {stretches} stretches, {prompts} prompts, {wholes} whole ones with {between} steps between their calls, {wrong} wrong, longest wait {1000 * slow:.0f} ms", flush=True)
        b.close()
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 16)
