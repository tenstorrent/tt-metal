"""Mixed load with long contexts: 15 users with contexts of 100 to 32,001 tokens generate greedily, while chunks of all sizes are read into
the 16th slot between their steps. No chunk may touch another user, and no step the prompt.

  python -m ...tests.test_p_long minutes [sizes]      (tools/djob.sh, about 10 minutes longer than `minutes`)

First pass: the contexts are read by prefill, then groups of 1 to 4 steps run without any chunk: tokens of every step, a checksum of the
16 x 120,832 logits behind some groups. Second pass: contexts again, the same groups, now behind 0 to 3 chunks each, submitted without
waiting: tokens and checksums have to be the same. Every 40 groups a fixed prompt of 2,689 tokens (a chunk of every size, then a one-user
step) is read directly behind a 16-user step: its logits have to be those from before.
P_POOL: blocks of the sparse layers' pool, 6,144 as in the server."""
import os, sys, time, zlib
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests import p_dump
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE, PAD = 0x15A400, 120002
LENGTHS = [32001, 31000, 28123, 20002, 16383, 12345, 8192, 6001, 4113, 3000, 2049, 1025, 1000, 513, 100]
SLOT, EVERY = 15, 40


def plan(rng, sizes, groups, n):
    """per group: chunks (size, start, tokens) before it, its steps, whether its logits are looked at, whether a chunk may follow at once"""
    out = []
    for _ in range(groups):
        c = []
        for _ in range(int(rng.integers(0, 4))):
            i = int(rng.integers(len(sizes)))
            T = sizes[i]
            k = T if rng.random() < 0.5 else int(rng.integers(sizes[i - 1] + 1 if i else 1, T + 1))
            c.append((T, int(rng.integers((n - T) // 256 + 1)) * 256, k))
        out.append((c, int(rng.integers(1, 5)), rng.random() < 0.3))
    return out


def main(minutes, sizes):
    ck, tab, wrong = Checkpoint(), E.Tables(), []
    beat = os.environ.get("P_BEAT") or f"/tmp/p_beat_{os.getpid()}"
    say = lambda line: open(beat, "w").write(line)
    text = np.asarray(Golden("long32k").tokens).astype(np.int32)
    ctx = [text[(37 * i * i) % (len(text) - n) :][:n] for i, n in enumerate(LENGTHS)]
    long = np.r_[[PAD, PAD], text[:32768 + 1]].astype(np.int32)
    rng = np.random.default_rng(1)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        view = lambda t: ttnn.get_memory_view(m, t)
        free = lambda: view(ttnn.BufferType.DRAM).total_bytes_free_per_bank * 8 / 1e6
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=int(os.environ.get("P_POOL", 6144)), arena=arena, slots=16)
        six = SixteenUsers(u, bail=300_000_000)
        was = free()
        p = Prefill(m, ck, W, tab, u.d, arena, sizes)
        print(f"RES loaded; prefill for {sizes} takes {was - free():.0f} MB of DRAM per chip, {free():.0f} MB are free", flush=True)
        blocks = rng.permutation(np.arange(1, u.d.pool_blocks))  # every user's blocks are scattered over the pool
        for s, n in [*enumerate(LENGTHS), (SLOT, 32768)]:
            k = (n + 12288) // 256 + 1
            u.d.write_table(s, 0, blocks[:k])
            blocks = blocks[k:]
        u.force([PAD] * 3, 0)
        u.step()
        six.force([[PAD] * 3] * 16, [-1] * 16, [0] * 16, [GREEDY] * 16)
        six.step()
        ttnn.synchronize_device(m)
        u.capture()
        six.capture()
        t = view(ttnn.BufferType.TRACE).total_bytes_allocated_per_bank
        p.capture(lambda line: print("capture:", line, flush=True))
        print(f"RES captured, prefill's traces {(view(ttnn.BufferType.TRACE).total_bytes_allocated_per_bank - t) * 8 / 1e6:.1f} MB per chip; {free():.0f} MB of DRAM are free", flush=True)

        def read(slot, ids, n):
            """ids[i + 2]: position i"""
            for at in range(0, n, sizes[-1]):
                k = min(sizes[-1], n - at)
                p.chunk(slot, ids[at : at + k + 2], at, k)
                ttnn.synchronize_device(m)
                say(f"slot {slot}, {at} to {at + k}")

        def fixed():
            at = 0
            for k in sorted(sizes, reverse=True):
                p.chunk(SLOT, long[at : at + k + 2], at, k)
                at += k
            u.force(long[at : at + 3], at, SLOT)
            u.step()
            return u.d.read_logits()

        def contexts():
            t0 = time.time()
            for s, c in enumerate(ctx):
                read(s, np.r_[[PAD, PAD], c].astype(np.int32), len(c) - 1)  # the last token goes through decode
            print(f"RES {sum(LENGTHS)} tokens of 15 users read in {time.time() - t0:.1f} s", flush=True)
            return [c[-3:].tolist() for c in ctx], [len(c) - 1 for c in ctx]

        def group(tail, pos, steps, look):
            """-> feeds; the users go on from the tokens in tail. Their tokens are taken by take()"""
            six.force(tail + [[PAD] * 3], pos + [-1], list(range(16)), [GREEDY] * 16)
            feeds = [six.step() for _ in range(steps)]
            return feeds, zlib.crc32(np.ascontiguousarray(six.read_logits()[:15]).tobytes()) if look else None

        def take(tail, pos, feeds):
            got = []
            for f in feeds:
                t = np.asarray(six.tokens(f, 60.0))[:15].tolist()
                tail = [[*a[1:], b] for a, b in zip(tail, t)]
                got.append(t)
            return tail, [q + len(feeds) for q in pos], got

        read(SLOT, long, 32768)  # what lies in front of a chunk is text
        a = fixed()
        groups = plan(rng, sizes, 3000, 32768)
        # how many groups fill the time: 2048 tokens take about 0.3 s, 512 0.14, 128 0.09
        cost = np.cumsum([sum({2048: 0.3, 512: 0.14, 128: 0.09}[T] for T, _, _ in c) for c, _, _ in groups])
        groups = groups[: int(np.searchsorted(cost, minutes * 60)) + 1]
        assert sum(s for _, s, _ in groups) < 12000

        tail, pos = contexts()
        ref, t0 = [], time.time()
        for i, (_, steps, look) in enumerate(groups):
            feeds, crc = group(tail, pos, steps, look)
            tail, pos, got = take(tail, pos, feeds)
            ref.append((got, crc))
            if i % 200 == 199:
                print(f"without chunks: {i + 1} of {len(groups)} groups, {time.time() - t0:.0f} s", flush=True)
        n = sum(s for _, s, _ in groups)
        print(f"RES without chunks: {len(groups)} groups, {n} steps in {time.time() - t0:.0f} s; different tokens per user {[len(set(g[r] for q, _ in ref for g in q)) for r in range(15)]}", flush=True)

        tail, pos = contexts()
        say("start")
        dump = p_dump.start(p.chains[sizes[-1]], arena.l1, beat)
        t0, last, count, prompts, looked = time.time(), time.time(), dict.fromkeys(sizes, 0), 0, 0
        for i, (chunks, steps, look) in enumerate(groups):
            if i % EVERY == 0 and i:  # directly behind the group before
                same = np.array_equal(a, fixed())
                prompts += 1
                if not same:
                    wrong.append(("prompt", i))
            for T, at, k in chunks:
                p.chunk(SLOT, long[at : at + k + 2], at, k)
                count[T] += 1
            feeds, crc = group(tail, pos, steps, look)
            tail, pos, got = take(tail, pos, feeds)  # the last token is out; the next chunk is submitted while the host writes its rows
            for r in range(15):
                if [g[r] for g in got] != [g[r] for g in ref[i][0]]:
                    wrong.append(("tokens", i, r))
            if look:
                looked += 1
                if crc != ref[i][1]:
                    wrong.append(("logits", i))
            say(f"group {i}: chunks {chunks}, {steps} steps")
            if time.time() - last > 15:
                last = time.time()
                print(f"soak: {i + 1} of {len(groups)} groups, {count}, {last - t0:.0f} s; wrong so far: {len(wrong)}", flush=True)
            if len(wrong) > 200:
                break
        ttnn.synchronize_device(m)
        dump.kill()
        print(f"RES soak: {count} chunks of so many tokens and {n} steps of 15 users in {time.time() - t0:.0f} s; compared: all tokens, logits behind {looked} groups, the fixed prompt {prompts} times; wrong: {wrong[:20] or 'nothing'}", flush=True)
        six.close()
        u.close()
    print("RES", "FAIL" if wrong else "PASS", len(wrong))
    sys.exit(bool(wrong))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]), tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else (128, 512, 2048))
