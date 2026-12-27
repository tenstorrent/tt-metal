"""The whole 16-user decode step beside the one-user step whose state it shares. Rows read golden texts token by token from position 0
(forced), in slots of their own; copies of a text start some steps later in other rows, one row is never in use, and rows end at
different times.

  python tests/test_step16.py 1-3 40           these layers between embedding and LM head: does a step end; copies agree bit for bit
  python tests/test_step16.py 0-5 12           from layer 0: also both programs' logits against the reference's residual behind the last layer
  python tests/test_step16.py 0-41 speed ram   16 different texts of 3840 tokens, then the time per step at contexts of 4K to 1M tokens per user
      T16_TURNS="none; HY41_GUESS=8; HY41_GUESS=8 HY41_STEP16=late; none": these builds one after the other, on the same state,
                      each at 4 places of a window page; "@32768" in a name: this context only. Their checksums are compared,
                      and the first build has to be worth it: at least 20 different tokens per user in 256 free steps at temperature 1 at every context, logits that are numbers
  python tests/test_step16.py 0-41 texts ram   16 different texts to 4237 tokens; KL and top-1 on five of them, four the served model's own replies (judged together)
                                               HY41_BITS_OUT / HY41_BITS_REF: a checksum of every row after every step, kept / compared with another setting's
  python tests/test_step16.py 0-41 texts long ram   then long32k in row 0, filled by the one-user step, scored at 32768-33151; the others go on there
  python tests/test_step16.py 0-41 swe ram     own_swe32k, 36864 tokens of an agent's run, in two rows from different steps on, beside 14 rows of other texts: KL and top-1 from 8K to 36K
  python tests/test_step16.py 0-41 few ram     two long rows alone on the chips (more than three K cores each): long32k behind 32768 against the reference, twice
  python tests/test_step16.py 0-41 ties ram    rows whose context repeats 15 blocks up to 273 times (more equal scores at the cut than candidates are kept) beside
                                               ordinary rows: groups of every list of every sparse layer, and the ordinary rows' logits bit for bit as without them
  python tests/test_step16.py 0-41 repeat 24 ram   16 different texts: the same steps again and again, every logit of every row compared between rounds
  python tests/test_step16.py 0-41 600 [ram]   all layers: also KL and top-1 on the assistant's tokens (written by hand, ref/texts.py), then a free run for the time per
                                               step, and a change to one user and back. ram: the lookup tables in RAM, as served"""
import json, os, sys, time, zlib
from pathlib import Path
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import ROOT, Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint, HyRef, Seq, rms
from models.autoports.tencent_hy4_1_flash.tests.test_model import scored
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, Sampling
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode.snapshots import Snapshots
from models.autoports.tencent_hy4_1_flash.tt.decode16.program import MOE, M as D16, V as V16
from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

TEXTS = ("reason", "code", "agentic", "mixed4k")
UNUSED = 5
ok, EMPTY = True, []


def check(name, good, note="", of=None, asked=False):
    """of: how many things were compared. With 0 it says so and is never ok; it fails, unless the caller asked for none (repeat 0)"""
    global ok
    if of is not None and not of:
        EMPTY.append(name)
        ok &= asked
        return print(f"RES {name}: nothing compared{'' if asked else ', WRONG'} {note}", flush=True)
    ok &= bool(good)
    print(f"RES {name}: {'ok' if good else 'WRONG'} {note}", flush=True)


class Bits:
    """HY41_BITS_OUT=FILE.npy keeps a checksum of every row's logits after every step, HY41_BITS_REF=FILE.npy compares with those of another build
    or setting that must agree bit for bit. Also counts the experts read and, with HY41_GUESS, the guesses that were needed (every 128th step)"""

    def __init__(self, six, steps):
        self.out, self.ref, self.six = os.environ.get("HY41_BITS_OUT"), os.environ.get("HY41_BITS_REF"), six
        self.on, self.sums, self.seen = bool(self.out or self.ref), np.zeros((steps, 16), np.uint32), []
        self.old = np.load(self.ref) if self.ref else None  # a missing file shows before the run

    def step(self, k, x):
        self.sums[k] = [zlib.crc32(np.ascontiguousarray(v)) for v in x]
        if k % 128 == 127:
            d = self.six.d
            mem = d.read()[0, d.ix[d.r.hub]]
            i = [j for j, (kind, _) in enumerate(d.items) if kind == MOE]
            self.seen.append(([int(mem[D16.ULOG // 4 + j]) for j in i], [int(mem[D16.GHITS // 4 + j]) for j in i]))

    def report(self, used):
        """used [steps, 16]: rows in use"""
        if not self.on:
            return
        if self.seen:
            n, g = (np.array(v, float) for v in zip(*self.seen))
            print(f"RES experts read per layer, {len(n)} steps with different texts: mean {n.mean():.1f}; guesses that were needed: mean {g.mean():.2f}, per layer {np.round(g.mean(0), 1).tolist()}", flush=True)
        if self.out:
            np.save(self.out, self.sums)
        if self.ref:
            alike = self.old.shape == self.sums.shape
            differ = (self.old != self.sums) & used if alike else used
            check("every logit of every row in use after every step as in the other run, bit for bit", alike and not differ.any(),
                  f"{int(used.sum() - differ.sum())} of {int(used.sum())} rows; first differences [step, row]: {np.argwhere(differ)[:5].tolist()}", of=int(used.sum()))


def stuck(d, what):
    """prints the waits of the 16-user program that gave up"""
    seen = {}
    for ch, role, who, name, want, had in d.stuck(d.read()):
        seen.setdefault((role.rstrip("0123456789"), who, name, want, had), []).append(f"{ch}:{role}")
    for k, cs in sorted(seen.items(), key=str)[:40]:
        print(f"RES   {k}: {len(cs)} cores {cs[:5]}")
    check(f"{what}: no wait gave up", not seen)
    return bool(seen)


def rel(a, b):
    same = (a.view(np.uint32) == b.view(np.uint32)).all()
    return 0.0 if same else max(float(np.abs(a - b).max() / np.abs(b).max()), 1e-45)  # 0: bit for bit, the sign of a zero too


def tables(ram):
    """The lookup tables. A feed read from a cold disk takes longer (0.24 s for 16 users) than the tests' waits last (0.22 s): then the hub gives up
    on the host, and the program stops for no fault of its own (log 1226_112107_g8)"""
    t = E.Tables() if ram else E.Tables(ram=False)
    ms = float(t.bench(16, E.TILE, 200).max()) / 1e3
    check(f"the host's rows for 16 users in time: {ms:.2f} ms at most, of 200 feeds", ms < 20)
    return t


def speed(layers, ram):
    """rows read different parts of long32k; longer contexts repeat a row's own blocks in its page table, so all keys are read and scored"""
    ck, tok = Checkpoint(), Golden("long32k").tokens
    tab = tables(ram)
    N, blocks = 3840, 17
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=16 * blocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        own = [1 + u * blocks + np.arange(blocks) for u in range(16)]
        for u in range(16):
            one.d.write_table(u, 0, own[u])
        hist = [np.r_[120002, 120002, tok[1800 * u : 1800 * u + N + 121]] for u in range(16)]
        slot, greedy, t0 = list(range(16)), [GREEDY] * 16, time.time()
        passes = int(os.environ.get("T16_PASSES", 1))  # more: the same positions again and again, to look for a rare stop
        for p in range(N * passes):
            i, p = p, p % N
            six.force([h[p : p + 3] for h in hist], [p] * 16, slot, greedy)
            six.step()
            if i < 2 and stuck(six.d, f"step {p}"):
                return
            if i == 1:
                six.capture()
                print(f"RES L1 base {six.d.l1.buffer_address()}", flush=True)
            if i % 256 == 0:
                print(f"RES step {i} handed over", flush=True)  # a run that stops shows it by silence
        ttnn.synchronize_device(m)
        print(f"RES read 16 x {N} tokens, {passes} times, in {time.time() - t0:.1f} s", flush=True)
        turns = [t.strip() for t in os.environ.get("T16_TURNS", "").split(";") if t.strip()]  # "none; HY41_GUESS=8; ...; none": builds with these variables, one after the other in the same state
        sums, table, poor = {}, {}, []  # per context and place: every build's checksums and ms; where the first build's tokens or logits are no base for a comparison
        for turn, name in enumerate(turns or [""]):
            if turns:
                for k in {v.split("=")[0] for t in turns for v in t.split() if "=" in v}:
                    os.environ.pop(k, None)
                os.environ.update(v.split("=") for v in name.split() if "=" in v)
                six.close()
                six = None  # its buffers go before the next program's come
                six = SixteenUsers(one, bail=300_000_000)
                six.force([[120002] * 3] * 16, [-1] * 16, [0] * 16, greedy)
                six.step()
                if stuck(six.d, f"turn {turn}, {name}: a step without users"):
                    return
                six.capture()
                for u in range(16):
                    one.d.table[u] = 0
                    one.d.write_table(u, 0, own[u])
                print(f"RES == turn {turn}: {name}", flush=True)
            only = [int(v[1:]) for v in name.split() if v.startswith("@")]
            for ctx in only or ((32768, N + 256, 131072, 1048576) if turns else (N + 256, 32768, 131072, 1048576)):
                if ctx == N + 256:
                    for u in range(16):
                        one.d.write_table(u, 0, own[u])
                else:
                    for u in range(16):
                        one.d.table[u, : ctx // 256] = np.resize(own[u][: N // 256], ctx // 256)
                        one.d.table[u, ctx // 256 - 1] = own[u][-1]  # the block the steps write stands there once: else a step reads groups it writes, and timing decides the bits
                    one.d._to_all(one.d.table, one.d.pool[3])
                if turn == 0:  # drawn, not greedy: on this hand-made state greedy text loops at 32K, with one user as with 16 (mode `state`, 1227_162224). Before the greedy steps, which write
                    # over the rows that the steps below look at, so that their checksums stay
                    six.force([h[N : N + 3] for h in hist], [ctx - 256] * 16, slot, [Sampling(1.0, 1000 + u) for u in range(16)])
                    drawn = np.stack([six.tokens(six.step()) for _ in range(256)])
                    kinds = [len(set(x)) for x in drawn.T.tolist()]
                    poor += [f"tokens at {ctx}"] * (min(kinds) < 20)
                    print(f"RES context {ctx}: different tokens per user in {len(drawn)} free steps at temperature 1: {kinds}: {'ok' if min(kinds) >= 20 else 'FEWER THAN 20'}", flush=True)
                six.force([h[N : N + 3] for h in hist], [ctx - 256] * 16, slot, greedy)
                for _ in range(20):
                    f = six.step()
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                for _ in range(100):
                    f = six.step()
                ttnn.synchronize_device(m)
                ms = (time.perf_counter() - t0) * 10
                mem = six.d.read()[0, six.d.ix[six.d.r.hub]]
                run = np.stack([six.tokens(f - i) for i in range(20)])
                print(f"RES context {ctx}: {ms:.3f} ms per step; distinct experts in the last layer's last step {int(mem[D16.UNI // 4 + 32])}, different tokens per step {np.mean([len(set(x)) for x in run]):.1f}", flush=True)
                if stuck(six.d, f"context {ctx}"):
                    return
                # one step again and again: same tokens, positions, routes. For comparing builds: the text cannot move this figure
                # further: a K core first reads the rows of its window's current page (position % 32) by small reads, none at the first place. Behind it, so that the checksums stay.
                # spread: every user at another place of a page and in one of four pages, as users who came at different times. The free steps above have written all these rows
                for off in (0, 8, 24, "spread") if turns else (0,):
                    at = [(7 * u + 3 if off == "spread" else off) for u in range(16)]
                    for rep in (24, 96):
                        ttnn.synchronize_device(m)
                        t0 = time.perf_counter()
                        for _ in range(rep):
                            six.force([h[N + o : N + o + 3] for h, o in zip(hist, at)], [ctx - 256 + o for o in at], slot, greedy)
                            six.step()
                        ttnn.synchronize_device(m)
                        ms = (time.perf_counter() - t0) / rep * 1e3
                    mem = six.d.read()[0, six.d.ix[six.d.r.hub]]
                    n = [int(mem[D16.ULOG // 4 + i]) for i, (k, _) in enumerate(six.d.items) if k == MOE]
                    t = [mem[(D16.ULOG + 512) // 4 + i] for i in range(len(six.d.items))]
                    d = [(int(b) - int(a)) % 2**32 / 1350 for a, b in zip(t, t[1:])]  # item i + 1, from its input to the next one's
                    by = {}
                    for (k, l), v in zip(six.d.items[1:-1], d):  # the head sends no input on
                        by.setdefault(("window", "sparse", "experts", "dense", "start", "engram", "head")[k], []).append((l, round(v, 1)))
                    for k, v in by.items():
                        print(f"RES   us per item, {k}: mean {np.mean([x for _, x in v]):.1f} x {len(v)} = {sum(x for _, x in v) / 1e3:.2f} ms: {v}")
                    i = [j for j, (k, _) in enumerate(six.d.items) if k == MOE]
                    a, b = np.polyfit([n[i.index(j)] for j in i], [d[j - 1] for j in i], 1)
                    print(f"RES   experts' items: {a:.3f} us per distinct expert + {b:.1f} us")
                    if g := [int(mem[D16.GHITS // 4 + i]) for i, (k, _) in enumerate(six.d.items) if k == MOE]:
                        print(f"RES   guessed experts that were needed, per layer: mean {np.mean(g):.2f}: {g}")
                    print(f"RES   distinct experts of this step, {len(n)} layers: mean {np.mean(n):.1f}, {min(n)} to {max(n)}: {n}")
                    x = six.read_logits()
                    if turn == 0 and not (np.isfinite(x).all() and (x.std(1) > 0.1).all()):
                        poor.append(f"logits at {ctx}, {off} further")
                    crc = zlib.crc32(run.astype(np.int64).tobytes()), zlib.crc32(np.ascontiguousarray(x).tobytes())
                    sums.setdefault((ctx, off), []).append(crc), table.setdefault((ctx, off), {}).update({f"{turn} {name}": ms})
                    print(f"RES context {ctx}{f', further: {off}' if off else ''}, the same step {rep} times: {ms:.3f} ms per step, forced; checksums, equal for builds that must agree bit for bit: free tokens {zlib.crc32(run.astype(np.int64).tobytes()):08x}, this step's logits {zlib.crc32(np.ascontiguousarray(x).tobytes()):08x}", flush=True)
                    if stuck(six.d, f"context {ctx}, same step, {off} further"):
                        return
        for (ctx, off), t in table.items() if turns else ():
            print(f"RES context {ctx}, {off} further, ms per step: " + "; ".join(f"{k}: {v:.3f}" for k, v in t.items()))
        if turns:
            verdict(sums, poor, len(turns))
        one.close()


def verdict(sums, poor, builds):
    """through check(), so that a difference or a poor base also ends the run with rc 1. Until 2026-12-27 16:30Z it was only printed"""
    n, bad = sum(map(len, sums.values())), [k for k, v in sums.items() if len(set(v)) > 1]
    check(f"checksums of {builds} builds at {len(sums)} places, {n} in all: equal", not bad, f"DIFFER at {bad}" if bad else "", of=n)
    check("the first build is a base for comparing: at least 20 different tokens per user at temperature 1, logits that are numbers", not poor, f"NOT at {poor}" if poor else "")


def state(layers, ram):
    """Is the state that `speed` makes for 32K sound? Its greedy text falls into loops there. The one-user program goes on from the same state for three users, greedy; then all
    16 with the sampler at temperature 1. Rules: DECODE16.md, "The synthetic state of the speed runs" """
    from tokenizers import Tokenizer

    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP

    ck, tok, tab, tk = Checkpoint(), Golden("long32k").tokens, tables(ram), Tokenizer.from_file(f"{SNAP}/tokenizer.json")
    N, blocks, ctx, steps, few = 3840, 17, 32768, 256, (6, 9, 15)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:  # as in speed, up to the free steps
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=16 * blocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        own = [1 + u * blocks + np.arange(blocks) for u in range(16)]
        for u in range(16):
            one.d.write_table(u, 0, own[u])
        hist = [np.r_[120002, 120002, tok[1800 * u : 1800 * u + N + 121]] for u in range(16)]
        slot, greedy = list(range(16)), [GREEDY] * 16
        for p in range(N):
            six.force([h[p : p + 3] for h in hist], [p] * 16, slot, greedy)
            six.step()
            if p < 2 and stuck(six.d, f"step {p}"):
                return
            if p == 1:
                six.capture()
        for u in range(16):
            one.d.table[u, : ctx // 256] = np.resize(own[u][: N // 256], ctx // 256)
            one.d.table[u, ctx // 256 - 1] = own[u][-1]
        one.d._to_all(one.d.table, one.d.pool[3])
        ttnn.synchronize_device(m)

        def sixteen(sampling, look):
            said, x = np.zeros((steps, 16), np.int64), np.zeros((steps, len(few), 120832), np.float32) if look else None
            six.force([h[N : N + 3] for h in hist], [ctx - 256] * 16, slot, sampling)
            for k in range(steps):
                f = six.step()
                if look:
                    x[k] = six.read_logits()[list(few)]
                said[k] = six.tokens(f)
            return said, x

        a, xa = sixteen(greedy, True)
        crc = zlib.crc32(np.ascontiguousarray(a[100:120][::-1]).tobytes())  # as speed counts them: the last 20 of 120 steps, the newest first
        check("the state is that of the speed runs: the free tokens' checksum is 8bf2da8a", crc == 0x8BF2DA8A, f"{crc:08x}")
        if stuck(six.d, "16 users, greedy"):
            return
        print(f"RES different greedy tokens per user in {steps} steps: {[len(set(v)) for v in a.T.tolist()]}", flush=True)
        for i, u in enumerate(few):
            b, y = np.zeros(steps, np.int64), None
            one.force(hist[u][N : N + 3], ctx - 256, u, GREEDY)
            gap = np.zeros(steps)
            for k in range(steps):
                b[k] = one.token(one.step())
                y = one.d.read_logits().reshape(-1)
                t = np.sort(np.partition(y, -2)[-2:])
                gap[k] = t[1] - t[0]
            if one.d.stuck_report():
                return check(f"one user, user {u}: no wait gave up", False)
            d = np.flatnonzero(b != a[:, u])
            t = np.sort(np.partition(xa[:, i], -2, axis=1)[:, -2:], axis=1)
            gap16 = t[:, 1] - t[:, 0]
            if len(d):
                k = int(d[0])
                note = f"first difference at step {k}: {a[k, u]} with 16 users, first two logits {gap16[k]:.4f} apart; {b[k]} with one, {gap[k]:.4f} apart"
            else:
                note = f"{steps} of {steps} tokens the same; smallest distance of the first two logits {gap16.min():.4f}, one user {gap.min():.4f}"
            check(f"(a) user {u}: one user says the same, or the first difference is a near tie (below 0.1)", not len(d) or min(gap16[d[0]], gap[d[0]]) < 0.1, note)
            print(f"RES (c) user {u} has read last: {tk.decode(hist[u][N + 2 - 39 : N + 3].tolist(), skip_special_tokens=False)!r}", flush=True)
            print(f"RES (c) user {u} says, 16 users:  {tk.decode(a[:40, u].tolist(), skip_special_tokens=False)!r}", flush=True)
            print(f"RES (c) user {u} says, one user:  {tk.decode(b[:40].tolist(), skip_special_tokens=False)!r}; different tokens {len(set(b.tolist()))}", flush=True)
        again, _ = sixteen(greedy, False)
        check("16 users again, after the one-user steps: the same tokens, so all began from one state", (again == a).all(), f"{int((again == a).sum())} of {a.size}")
        c, _ = sixteen([Sampling(1.0, 1000 + u) for u in range(16)], False)
        kinds = [len(set(v)) for v in c.T.tolist()]
        check(f"(b) sampler at temperature 1: at least 20 different tokens per user in {steps} steps", min(kinds) >= 20, str(kinds))
        for u in few:
            print(f"RES (b) user {u} says at temperature 1: {tk.decode(c[:40, u].tolist(), skip_special_tokens=False)!r}", flush=True)
        stuck(six.d, "16 users at the end")
        one.close()


def values(x):
    """[steps, vocabulary]: what the logits are, for the reader"""
    f = np.isfinite(x)
    y = np.where(f, x, 0)
    return f"numbers {f.sum(1).tolist()} of {x.shape[1]}, min {y.min(1).round(2).tolist()}, max {y.max(1).round(2).tolist()}, argmax {x.argmax(1).tolist()}, different values {[len(np.unique(v)) for v in x]}"


def few(layers, ram):
    """two long rows alone on the chips, so each lies on more than three K cores. Row 3 goes on with long32k at 32768 behind its real context and
    is scored against the reference; row 10 is the same text at 24000, with the one-user step's scores at the same positions beside it. Twice over the same positions, the image loaded before step 0 and
    then before step 40 as well: so the sparse layers' numbers differ, and the logits must not"""
    ck, tab, g = Checkpoint(), tables(ram), Golden("long32k")
    pos, rrows = scored(g, 1 << 20)
    n0, n1, fork, blocks, greedy = 32768, 24000, 93, 130, [GREEDY] * 16
    n = min(480, len(g.tokens) - n0)  # with the window's 511 positions inside the ring of 1024
    h = np.r_[120002, 120002, g.tokens]
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=blocks + 8, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        own, t0, snaps, alone = 1 + np.arange(blocks), time.time(), Snapshots(one.d, 1), {}
        one.d.write_table(7, 0, own)
        other = own.copy()  # row 10 shares the blocks before `fork` and goes on from a copy of the rings there: the same context as row 3 had
        other[fork : fork + 3] = 1 + blocks + np.arange(3)
        one.d.write_table(12, 0, other)
        want = set(pos[(pos >= n1) & (pos < n1 + n)].tolist())
        for s, r in ((7, range(n0)), (12, range(fork * 256, n1))):
            for i in r:
                if s == 7 and i == fork * 256:
                    ttnn.synchronize_device(m)
                    snaps.save(7, 0)
                if s == 12 and i == r[0]:
                    ttnn.synchronize_device(m)
                    snaps.load(0, 12)
                one.force(h[i : i + 3], i, s)
                one.step()
                if s == 7 and i in want:
                    alone[i] = one.d.read_logits().reshape(-1).copy()
                if i == r[0] and one.d.stuck_report():
                    return check("one user's first step", False)
                if i == 0:
                    one.capture()
                if i % 4096 == 4095:
                    print(f"RES position {i + 1} of the long text, {time.time() - t0:.1f} s", flush=True)
        ttnn.synchronize_device(m)
        if one.d.stuck_report():
            return check("one user's steps", False)
        p, slot, got = np.full(16, -1), [0] * 16, []
        slot[3], slot[10] = 7, 12
        for turn in range(2):
            six.d.arena.now, x = None, []
            for k in range(n):
                if turn and k == 40:
                    six.d.arena.now = None
                p[3], p[10] = n0 + k, n1 + k
                six.force([h[v : v + 3] if v >= 0 else [PAD_ID] * 3 for v in p], p.tolist(), slot, greedy)
                six.step()
                x.append(six.read_logits()[[3, 10]].copy())
                if k == 0 and stuck(six.d, f"turn {turn}, step 0"):
                    return
                if k == turn == 0:
                    six.capture()
            got.append(np.stack(x))
            if stuck(six.d, f"turn {turn}"):
                return
        for r, a in ((0, n0), (1, n1)):
            for k in (0, 84, 85, 86, 170, n - 1):
                print(f"RES row {(3, 10)[r]} position {a + k}: {values(got[0][k : k + 1, r])}; the text goes on with {int(g.tokens[a + k + 1]) if a + k + 1 < len(g.tokens) else None}", flush=True)
            good = np.isfinite(got[0][:, r]).all() and (np.abs(got[0][:, r]).max(1) > 0).all()
            check(f"row {(3, 10)[r]}: {n} steps from {a}: logits are numbers and not all zero", good, of=n)
            d = (got[0][:, r] != got[1][:, r]).any(1)
            check(f"row {(3, 10)[r]}: the same logits with the image loaded at other steps", not d.any(), f"{n - d.sum()} of {n} steps equal; not: {np.flatnonzero(d)[:20].tolist()}", of=n)
            w = (pos >= a) & (pos < a + n)
            if w.any():
                kl, top1 = metrics.compare(np.asarray(g.logits()[rrows[w]]), got[0][pos[w] - a, r])
                print(f"RES row {(3, 10)[r]} against the reference: {metrics.summary(kl, top1)}", flush=True)
                if r == 1:
                    kl1, top11 = metrics.compare(np.asarray(g.logits()[rrows[w]]), np.stack([alone[int(v)] for v in pos[w]]))
                    print(f"RES the one-user step at the same positions: {metrics.summary(kl1, top11)}", flush=True)
                    for v, a1, b1, c1, d1 in sorted(zip(pos[w].tolist(), kl.tolist(), kl1.tolist(), top1.tolist(), top11.tolist()), key=lambda t: -t[1])[:12]:
                        print(f"RES   position {v}: KL {a1:.4f} in row 10, {b1:.4f} for one user; first token right: {bool(c1)}, {bool(d1)}", flush=True)
                if r == 0:
                    check("row 3, long32k behind 32768 with one companion: KL mean at most 0.030, top-1 at least 93 (beside 15 others it was 0.0183, 95.56)", kl.mean() <= 0.030 and top1.mean() >= 0.93)
        one.close()


def repeat(layers, ram, rounds):
    """tests/test_repeat.py for 16 users: does the same step always give the same bits? A message that comes before its data shows between rounds, not
    between rows of one step. A round rewrites the state it reads later with the same values. Ranges: nothing to select (control), then two
    behind position 2048; each shorter than the 512 positions that a window layer's ring holds besides its window"""
    ck, tab = Checkpoint(), tables(ram)
    ids = np.array(json.load(open(Path(ROOT).parent / "own/own_131k_prompt.json"))["ids"])
    ranges, blocks, greedy, slot = [(1000, 1200, max(2, rounds // 4)), (2060, 2260, rounds), (3700, 3900, rounds)], 17, [GREEDY] * 16, np.random.default_rng(5).permutation(16).tolist()
    hist = [np.r_[120002, 120002, ids[8000 * u : 8000 * u + blocks * 256 + 1]] for u in range(16)]
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=16 * blocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        for u in range(16):
            one.d.write_table(slot[u], 0, 1 + u * blocks + np.arange(blocks))

        def step(k):
            six.force([h[k : k + 3] for h in hist], [k] * 16, slot, greedy)
            six.step()

        step(0)
        if stuck(six.d, "step 0"):
            return
        six.capture()
        at = 1
        for a, b, n in ranges:
            for k in range(at, a):
                step(k)
            first, bad, t0 = np.zeros((b - a, 16, 120832), np.float32), 0, time.time()
            for q in range(n + 1):
                diff = np.zeros((b - a, 16), bool)
                for k in range(a, b):
                    step(k)
                    x = six.read_logits()
                    if q == 0:
                        first[k - a] = x
                    else:
                        diff[k - a] = (x != first[k - a]).any(1)
                if diff.any():
                    k, u = np.argwhere(diff)[0]
                    print(f"RES   round {q}: {diff.sum()} of {diff.size} rows differ, {diff.any(1).sum()} steps, the first at position {a + k} row {u}; rows {np.flatnonzero(diff.any(0)).tolist()}", flush=True)
                bad += int(diff.sum())
                print(f"RES step: positions {a}-{b - 1}, round {q} of {n}, {time.time() - t0:.0f} s", flush=True)
            check(f"positions {a}-{b - 1}: logits are numbers and not all zero", np.isfinite(first).all() and (np.abs(first).max(2) > 0).all())
            total = n * (b - a) * 16
            check(f"positions {a}-{b - 1}, {n} rounds against the first: every logit of 16 different texts bit for bit", bad == 0, f"{total - bad} of {total} rows", of=total, asked=rounds == 0)
            at = b
            if stuck(six.d, f"positions {a}-{b - 1}"):
                return
        # Two long rows alone on the chips, so each lies on more than three K cores, each pair on a fresh image: the numbers of the sparse layers
        # start again there, and the 1024th and the 2048th (steps 86 and 171) look like counts of a histogram. Ten steps, 18 times. The context
        # is the row's own blocks over and over, but the block it writes, its last one, stands there once. Round 0 only settles what the steps
        # read of each other. Every block is written first: a row that reads one nobody wrote gives infinities, and they stay in its window ring
        # and in what it writes from then on (1226_115157, 1226_120923)
        rng, bad, seen, odd = np.random.default_rng(11), 0, 0, []
        for k in range(at, blocks * 256):
            step(k)
        for pair in range(12):
            rows, where = rng.permutation(16)[:2], [4 * int(rng.integers(6000, 7500)), 4 * int(rng.integers(8800, 10300))]
            where = [w - max(0, w % 256 - 244) for w in where]
            pos = np.full(16, -1)
            for u, w in zip(rows, where):
                pos[u] = w
                t = np.resize(1 + u * blocks + np.arange(15), w // 256 + 1)
                t[w // 256] = 1 + u * blocks + 16
                one.d.table[slot[u], : len(t)] = t
            one.d._to_all(one.d.table, one.d.pool[3])
            six.d.arena.now = None
            first = None
            for q in range(18):
                x = []
                for j in range(10):
                    six.force([h[2000 + j : 2003 + j] if p >= 0 else [PAD_ID] * 3 for h, p in zip(hist, pos)], [int(p) + j if p >= 0 else -1 for p in pos], slot, greedy)
                    six.step()
                    x.append(six.read_logits()[rows].copy())
                x = np.stack(x)
                if q > 1:
                    d = (x != first).any(2)
                    bad, seen = bad + int(d.sum()), seen + d.size
                    if d.any():
                        print(f"RES   rows {rows.tolist()} at {where}, steps {10 * q + 1}-{10 * q + 10} after a load: differ in (step, row) {[(10 * q + 1 + int(i), int(rows[k])) for i, k in np.argwhere(d)]}", flush=True)
                elif q == 1:
                    first = x
                    odd += [(pair, int(rows[k])) for k in range(2) if not (np.isfinite(x[:, k]).all() and (np.abs(x[:, k]).max(1) > 0).all())]
                    for k in range(2):
                        print(f"RES   pair {pair} row {rows[k]} at {where[k]}, first step: {values(x[:1, k])}", flush=True)
            print(f"RES step: pair {pair} of 12, rows {rows.tolist()} at {where}", flush=True)
            if stuck(six.d, f"rows at {where}"):
                return check("two long rows after a load of the image: no wait gave up", False)
        check("the long rows' logits are numbers and not all zero", not odd, f"not so (pair, row): {odd}", of=seen)
        check("12 pairs of long rows, each through sparse layers 1024 and 2048 after a load of the image: every logit bit for bit", bad == 0, f"{seen - bad} of {seen} rows equal", of=seen)
        one.close()


def texts(layers, ram, long):
    """no two rows alike. Rows 0-4 are scored, 5-15 read windows of a 130K-token prompt made of code"""
    names = ("own_chem", "own_quantum", "own_phys", "own_bio", "mixed4k")
    ck, g = Checkpoint(), [Golden(t) for t in names]
    tab = tables(ram)
    ids = np.array(json.load(open(Path(ROOT).parent / "own/own_131k_prompt.json"))["ids"])
    toks = [x.tokens for x in g] + [ids[8000 * u : 8000 * u + 4237] for u in range(16 - len(names))]
    hist = [np.r_[120002, 120002, t] for t in toks]
    size, blocks, greedy, slot = np.array([len(t) for t in toks]), 18, [GREEDY] * 16, np.random.default_rng(3).permutation(16).tolist()
    at = [scored(x, 1 << 20) for x in g]
    keep = [set(a[0].tolist()) for a in at]
    lg, lblocks = Golden("long32k"), 130
    lpos, lrows = scored(lg, 1 << 20)
    lh = np.r_[120002, 120002, lg.tokens]
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=16 * blocks + lblocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        own = [1 + u * blocks + np.arange(blocks) for u in range(16)]
        for u in range(16):
            one.d.write_table(slot[u], 0, own[u])
        one.force(hist[0][:3], 0, slot[0])
        one.step()
        if one.d.stuck_report():
            return check("one user's first step", False)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        got, t0, bits = [{} for _ in names], time.time(), Bits(six, int(size.max()))
        for k in range(int(size.max())):
            p = np.where(k < size, k, -1)
            six.force([hist[u][k : k + 3] if p[u] >= 0 else [PAD_ID] * 3 for u in range(16)], p.tolist(), slot, greedy)
            six.step()
            if k == 0:
                if stuck(six.d, "step 0"):
                    return
                one.capture()
                six.capture()
            if bits.on or any(k in x for x in keep):
                x = six.read_logits()
                if bits.on:
                    bits.step(k, x)
                for u in range(len(names)):
                    if k in keep[u]:
                        got[u][k] = x[u].copy()  # a view would keep all 16 rows of the step alive: 33 GB in place of 6
            if k % 1024 == 1023:
                print(f"RES step {k + 1}, {time.time() - t0:.1f} s", flush=True)
        ttnn.synchronize_device(m)
        print(f"RES forced {k + 1} steps in {time.time() - t0:.1f} s", flush=True)
        if stuck(six.d, "forced steps"):
            return
        bits.report(np.arange(len(bits.sums))[:, None] < size)

        def score(name, ref, pos, rows, have):
            check(f"{name}: logits finite", all(np.isfinite(v).all() and np.abs(v).max() > 0 for v in have.values()), of=len(have))
            # in metrics.compare's own blocks, each given back after it: the tables in RAM leave little room for logits
            out = [metrics.compare(np.asarray(ref.logits()[rows[i : i + 256]]), np.stack([have.pop(int(v)) for v in pos[i : i + 256]])) for i in range(0, len(pos), 256)]
            kl, top1 = (np.concatenate(v) for v in zip(*out))
            for b, s in metrics.buckets(kl, top1, pos, [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]):
                if s.get("n", 1):
                    print("RES", name, b, s, flush=True)
            return kl, top1, pos

        res = {names[u]: score(names[u], g[u], *at[u], got[u]) for u in range(len(names))}
        if os.environ.get("HY41_SAVE"):  # per position, to compare two builds in pairs (tools/paired_kl.py)
            np.savez(os.environ["HY41_SAVE"], **{f"{n}_{k}": v for n, r in res.items() for k, v in zip(("kl", "top1", "pos"), r)})
        # the bounds hold for the served model's own replies together; the other texts are reported beside them
        kl, top1, pos = (np.concatenate(x) for x in zip(*[v for n, v in res.items() if n.startswith("own_")]))
        check("own_* together: KL mean at most 0.020, top-1 at least 95.0", kl.mean() <= 0.020 and top1.mean() >= 0.95, str(metrics.summary(kl, top1)))
        a, b = top1[pos < 2048].astype(float), top1[pos >= 2048].astype(float)
        d, e = 100 * (b.mean() - a.mean()), 196 * np.sqrt(a.var() / len(a) + b.var() / len(b))
        print(f"RES own_* together, top-1: below 2048 {int(a.sum())} of {len(a)} = {100 * a.mean():.2f}, from 2048 on {int(b.sum())} of {len(b)} = {100 * b.mean():.2f}; difference {d:+.2f} points, 95% interval {d - e:+.2f} to {d + e:+.2f}", flush=True)
        if long:
            n0, t0 = 32768, time.time()
            one.d.write_table(slot[0], 0, 1 + 16 * blocks + np.arange(lblocks))
            for i in range(n0):
                one.force(lh[i : i + 3], i, slot[0])
                one.step()
                if i % 4096 == 4095:
                    print(f"RES position {i + 1} of the long text, {time.time() - t0:.1f} s", flush=True)
            ttnn.synchronize_device(m)
            if one.d.stuck_report():
                return check("one user's steps", False)
            for u in range(1, 16):  # the others' own blocks again and again: all keys are read and scored
                one.d.write_table(slot[u], 0, np.resize(own[u][:8], lblocks))
            lp = lpos[lpos >= n0]
            keepl, gotl = set(lp.tolist()), {}
            for k in range(len(lg.tokens) - n0):
                six.force([lh[n0 + k : n0 + k + 3]] + [ids[90000 + 2500 * u + k :][:3] for u in range(1, 16)], [n0 + k] * 16, slot, greedy)
                six.step()
                if n0 + k in keepl:
                    gotl[n0 + k] = six.read_logits()[0].copy()
            ttnn.synchronize_device(m)
            if stuck(six.d, "steps at 32K"):
                return
            score("long32k", lg, lp, lrows[lpos >= n0], gotl)
        one.close()


def ties(layers, ram):
    """16 different texts of 4352 tokens (17 blocks). Then 64 steps from 3840 again and again, forced: all rows there (twice), then with four rows at contexts of
    640K and 1M (twice; more batches than one pass holds), then with one row at 1M (more K cores than places for lists), then without them again.
    A long row's context is its own first 15 blocks over and over, its last block stands there once: a score comes 170 or 273 times, so a cut
    inside equal scores has more of them than CAP. 3840 and the long rows' positions are equal modulo 1024, so the window rings fit. HY41_COUNT:
    the user cores note the length of every list, and whether the cut was among equal scores"""
    from ttnn._experimental.reload import read_core_l1
    os.environ["HY41_COUNT"] = "1"
    ck, tab = Checkpoint(), tables(ram)
    ids = np.array(json.load(open(Path(ROOT).parent / "own/own_131k_prompt.json"))["ids"])
    N, S, blocks, greedy, slot = 3840, 64, 17, [GREEDY] * 16, np.random.default_rng(5).permutation(16).tolist()
    hist = [np.r_[120002, 120002, ids[8000 * u : 8000 * u + blocks * 256 + 1]] for u in range(16)]
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=16 * blocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        nd, noted = len(six.d.dsa), six.d.l1.buffer_address() + D16.VUK + V16.UNOTE
        own = [1 + u * blocks + np.arange(blocks) for u in range(16)]
        for u in range(16):
            one.d.write_table(slot[u], 0, own[u])

        def step(k, pos):
            six.force([h[k : k + 3] for h in hist], pos, slot, greedy)
            six.step()

        def notes():
            """[chip, row, sparse layer]: groups in the list, cut among equal scores, number of the item"""
            x = np.array([[read_core_l1(m, ttnn.CoreCoord(*c), noted, nd * 4, ttnn.MeshCoordinate(0, i)) for c in six.d.r.user] for i in range(4)], np.uint32)
            return x & 1023, x >> 10 & 1, x >> 11

        for k in range(blocks * 256):
            step(k, [k] * 16)
            if k == 0:
                if stuck(six.d, "step 0"):
                    return
                six.capture()
            if k % 256 == 0:
                print(f"RES step {k} handed over", flush=True)
        ttnn.synchronize_device(m)

        def run(name, long):
            """long: {row: context}. (checksums [step, row], notes)"""
            pos = [long.get(u, N + 256) - 256 for u in range(16)]
            for u in range(16):
                n = (pos[u] >> 8) + 1
                t = np.resize(own[u][:15], n)
                t[-1] = own[u][-1 if u in long else 15]
                one.d.table[slot[u]] = 0
                one.d.table[slot[u], :n] = t
            one.d._to_all(one.d.table, one.d.pool[3])
            sums, seen, last = np.zeros((S, 16), np.uint32), np.zeros((S, 4, 16, nd), int), -1
            tied, good, fresh = np.zeros((16,), int), True, True
            for j in range(S):
                step(N + j, [p + j for p in pos])
                x = six.read_logits()
                ttnn.synchronize_device(m)
                n, t, q = notes()
                seen[j] = n
                tied += (t.max(0) > 0).sum(1)
                good &= bool(np.isfinite(x).all() and (np.abs(x).max(1) > 0).all())
                fresh &= bool((q == q[:1, :1]).all() and (np.diff(q[0, 0].astype(int)) == 1).all() and int(q[0, 0, 0]) > last)  # each note from this very step
                last = int(q[0, 0, -1])
                sums[j] = [zlib.crc32(np.ascontiguousarray(v)) for v in x]
            total = seen.sum(1)
            print(f"RES {name}: groups per chip {seen.min()} to {seen.max()}; lists cut among equal scores, by row: {tied.tolist()} of {S * nd}", flush=True)
            check(f"{name}: logits are numbers and not all zero", good)
            check(f"{name}: the notes are those of the step", fresh)
            check(f"{name}: 511 groups and the own one in every list", (total == 512).all(), f"{int((total == 512).sum())} of {total.size}; others: {sorted(set(total[total != 512].tolist()))[:8]}", of=total.size)
            if long:
                rows = sorted(long)
                check(f"{name}: long rows' cuts among more equal scores than are kept", (tied[rows] > 0).all(), f"{int(tied[rows].sum())} of {len(rows) * S * nd}", of=len(rows))
            stuck(six.d, name)
            return sums

        def same(name, a, b, rows):
            d = a[:, rows] != b[:, rows]
            check(name, not d.any(), f"{d.size - int(d.sum())} of {d.size} rows of logits; first differences [step, row]: {[(int(j), rows[int(i)]) for j, i in np.argwhere(d)[:4]]}", of=d.size)

        four, single, rest = {1: 655360, 6: 1048576, 9: 655360, 14: 1048576}, {6: 1048576}, list(range(16))
        a = run("all rows at 3840", {})
        same("all rows at 3840, again: bit for bit", a, run("all rows at 3840, again", {}), rest)
        b = run("four long rows", four)
        same("ordinary rows beside four long ones: bit for bit as without", a, b, [u for u in rest if u not in four])
        same("four long rows, again: every row bit for bit", b, run("four long rows, again", four), rest)
        c = run("one long row", single)
        same("ordinary rows beside one long one: bit for bit as without", a, c, [u for u in rest if u not in single])
        same("the long row alone and with three others: bit for bit", b, c, [6])
        same("all rows at 3840, after the long ones: bit for bit", a, run("all rows at 3840, after the long ones", {}), rest)
        one.close()


def swe(layers, ram):
    """own_swe32k token by token in rows 2 and 11, the second 37 steps behind the first, in slots of their own. The other rows read one text after the other, each from position 0.
    Row 2 is scored; row 11 must have the same logits bit for bit, whatever stands beside it. HY41_SAVE: both rows' KL and top-1 per position"""
    from concurrent.futures import ThreadPoolExecutor
    A, B, LATE, blocks = 2, 11, 37, 24
    ck, tab, g = Checkpoint(), tables(ram), Golden("own_swe32k")
    N, lblocks, (pos, rrows) = len(g.tokens), -(-len(g.tokens) // 256), scored(g, 1 << 20)
    row, ref, ids = dict(zip(pos.tolist(), rrows.tolist())), g.logits(), np.array(json.load(open(Path(ROOT).parent / "own/own_131k_prompt.json"))["ids"])
    short = [Golden(t).tokens for t in ("own_chem", "own_quantum", "own_phys", "own_bio", "mixed4k", "reason", "code", "agentic")]
    short = [np.asarray(t)[: blocks * 256] for t in short] + [ids[6000 * i : 6000 * i + 4300 + 97 * i] for i in range(20)]
    long, slot = np.r_[120002, 120002, g.tokens], np.random.default_rng(7).permutation(16).tolist()
    texts, others = [np.r_[120002, 120002, t] for t in short], [u for u in range(16) if u not in (A, B)]
    at = {u: [61 * i, i] for i, u in enumerate(others)}  # the step a row's present text begins at, and which it is
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m, ThreadPoolExecutor(1) as pool:
        t0 = time.time()
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=2 * lblocks + 14 * blocks + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        for i, u in enumerate((A, B)):
            one.d.write_table(slot[u], 0, 1 + i * lblocks + np.arange(lblocks))
        for i, u in enumerate(others):
            one.d.write_table(slot[u], 0, 1 + 2 * lblocks + i * blocks + np.arange(blocks))
        one.force(long[:3], 0, slot[A])
        one.step()
        if one.d.stuck_report():
            return check("one user's first step", False)
        print(f"RES loaded in {time.time() - t0:.1f} s; {N} tokens, {len(pos)} scored, rows {A} and {B} in slots {slot[A]} and {slot[B]}", flush=True)
        t0, held, batch, jobs, differ, compared, bad = time.time(), {}, [], [], [], 0, 0

        def flush():
            for j in jobs[:-3]:  # not more than four batches of logits in memory
                j.result()
            if batch:
                p, x = [b[0] for b in batch], np.stack([b[1] for b in batch])
                jobs.append(pool.submit(lambda: (p, *metrics.compare(np.stack([np.asarray(ref[row[v]]) for v in p]), x))))
                batch.clear()

        for k in range(N + LATE):
            p, feed = np.full(16, -1), [[PAD_ID] * 3] * 16
            for u, v in ((A, k), (B, k - LATE)):
                if 0 <= v < N:
                    p[u], feed[u] = v, long[v : v + 3]
            for u in others:
                v = k - at[u][0]
                if v >= len(texts[at[u][1] % len(texts)]) - 2:
                    at[u], v = [k, at[u][1] + 14], 0
                if v >= 0:
                    p[u], feed[u] = v, texts[at[u][1] % len(texts)][v : v + 3]
            six.force(feed, p.tolist(), slot, [GREEDY] * 16)
            six.step()
            if k == 0:
                if stuck(six.d, "step 0"):
                    return
                one.capture()
                six.capture()
            if k in row or k - LATE in row:
                x = six.read_logits()
                if k in row:
                    held[k] = x[A].copy()
                    bad += not (np.isfinite(held[k]).all() and np.abs(held[k]).max() > 0)
                    batch.append((k, held[k]))
                    if len(batch) == 128:
                        flush()
                if k - LATE in row:
                    compared += 1
                    if (x[B] != (y := held.pop(k - LATE))).any():
                        differ.append((k - LATE, float(np.abs(x[B] - y).max()), x[B].copy() if len(differ) < 512 else None))
            if k % 1024 == 1023:
                print(f"RES step {k + 1}, {time.time() - t0:.1f} s, {len(differ)} of {compared} positions differ between the rows", flush=True)
        ttnn.synchronize_device(m)
        flush()
        print(f"RES forced {k + 1} steps in {time.time() - t0:.1f} s", flush=True)
        if stuck(six.d, "forced steps"):
            return
        out = [j.result() for j in jobs]
        p, kl, top1 = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out])
        check("every scored position there once, in both rows", (p == pos).all() and compared == len(pos), f"{len(p)} and {compared} of {len(pos)}")
        check("logits are numbers and not all zero", bad == 0, of=len(pos))
        for b, s in metrics.buckets(kl, top1, p, [0, 8192, 16384, 24576, 30720]):
            print("RES own_swe32k", b, s, flush=True)
        check(f"row {B}, {LATE} steps later, in another slot, beside other neighbours: every logit as in row {A}", not differ, f"{len(differ)} of {compared} positions differ; first {[d[:2] for d in differ[:5]]}", of=compared)
        kb, tb = kl.copy(), top1.copy()
        if d := [d for d in differ if d[2] is not None]:
            i = np.searchsorted(p, [v[0] for v in d])
            kb[i], tb[i] = metrics.compare(np.stack([np.asarray(ref[row[v[0]]]) for v in d]), np.stack([v[2] for v in d]))
        if os.environ.get("HY41_SAVE"):
            np.savez(os.environ["HY41_SAVE"], own_swe32k_kl=kl, own_swe32k_top1=top1, own_swe32k_pos=p, row11_kl=kb, row11_top1=tb, differ=np.array([d[0] for d in differ], np.int64))
        check("own_swe32k: KL mean at most 0.020, top-1 at least 95.0", kl.mean() <= 0.020 and top1.mean() >= 0.95, str(metrics.summary(kl, top1)))
        one.close()


def main(layers, n, ram):
    whole = layers == list(range(42))
    ck, g = Checkpoint(), [Golden(t) for t in TEXTS]
    tab = tables(ram)
    text, start = np.arange(16) % 4, np.arange(16) // 4 * (0 if "together" in sys.argv else 3)  # rows 4-15: copies, 3, 6, 9 steps later
    size = np.array([0 if u == UNUSED else min(n, len(g[text[u]].tokens)) - min(4, n // 4) * (u // 4 % 3) for u in range(16)])
    slot = np.random.default_rng(1).permutation(16)
    hist = [np.r_[120002, 120002, g[t].tokens] for t in text]
    at = [scored(g[t], n) for t in range(4)]
    need = np.where((size > 0) | (np.arange(16) == UNUSED), (size + 511) // 256 + 1, 0)  # blocks of 256 tokens, with room for the free run
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        one = OneUser(m, Weights(m, ck), tab, layers, slots=16, bail=300_000_000, pool_blocks=int(need.sum()) + 1, arena=Arena(m, M.PM_TOP + 4 * M.PM_GEN))
        six = SixteenUsers(one, bail=300_000_000)
        free = np.random.default_rng(2).permutation(np.arange(1, need.sum() + 1))
        for u in range(16):
            if need[u]:
                one.d.write_table(int(slot[u]), 0, free[: need[u]])
                free = free[need[u] :]
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)

        def force(k):
            p = np.where((k >= start) & (k - start < size), k - start, -1)
            six.force([hist[u][p[u] : p[u] + 3] if p[u] >= 0 else [PAD_ID] * 3 for u in range(16)], p.tolist(), slot.tolist(), [GREEDY] * 16)
            return p

        raw = [{} for _ in range(16)]
        keep, got, t0 = [set(a[0].tolist()) for a in at], [{} for _ in range(16)], time.time()
        for k in range(int((start + size).max())):
            p = force(k)
            f = six.step()
            if k < 2 and stuck(six.d, f"step {k}"):
                return one, six
            if any(p[u] >= 0 and (p[u] in keep[text[u]] or p[u] < 40 or p[u] % 64 == 63) for u in range(16)):
                x = six.read_logits()
                for u in range(16):
                    if 0 <= p[u] < 8:
                        raw[u][int(p[u])] = x[u].copy()
                for u in range(16):
                    if p[u] >= 0 and (p[u] in keep[text[u]] or p[u] < 40 or p[u] % 64 == 63):
                        got[u][int(p[u])] = x[u].copy() if u < 4 or p[u] not in got[u % 4] else rel(x[u], got[u % 4][int(p[u])])
            if k == 1:
                six.capture()
            if k % 256 == 255:
                print(f"RES step {k + 1}, {time.time() - t0:.1f} s", flush=True)
        ttnn.synchronize_device(m)
        print(f"RES forced {k + 1} steps in {time.time() - t0:.1f} s")
        if stuck(six.d, "forced steps"):
            return one, six
        if n < 50:  # what the one-user program makes of the texts, in the slot nobody uses
            for t in range(4):
                ref = []
                for q in range(min(n, 8)):
                    one.force(hist[t][q : q + 3], q, int(slot[UNUSED]))
                    one.step()
                    ttnn.synchronize_device(m)
                    ref.append(one.d.read_logits())
                if layers[0] == 0:  # the reference's residual behind these layers, through the norm that follows and the LM head
                    model = HyRef(ck)
                    sq, nl = Seq(hist[t][2 : 2 + len(ref)]), layers[-1] + 1
                    sq.x = torch.as_tensor(np.array(g[t].resid_out(layers[-1])[: len(ref)])).float()
                    with torch.no_grad():
                        if whole:
                            h = model.final(sq)
                        else:  # an item ends with the mix and the norm of the item that follows it in the whole model: here layer nl's attention
                            _, h = model.hc(sq.x, f"model.layers.{nl}.hc_attn_layer.hc_pre.", "attn_hc", lambda n, v: None)
                            h = rms(h, model.w(f"model.layers.{nl}.input_layernorm.weight"), model.c.eps)
                        want = model.logits(h).numpy()
                    for name, have in (("one user", ref), ("16 users", [raw[t].get(q) for q in range(len(ref))])):
                        print(f"RES   text {t}: {name} against the reference by position", [None if v is None else float(f"{rel(np.asarray(v), want[q]):.1e}") for q, v in enumerate(have)])
                for u in range(t, 16, 4):
                    print(f"RES   row {u:2d} text {t}: difference to the one-user program by position", [float(f"{rel(raw[u][q], ref[q]):.0e}") if q in raw[u] else None for q in range(len(ref))])
        same = [v for u in range(4, 16) for v in got[u].values()]
        check("copies in other rows and slots, later steps: logits bit for bit", all(v == 0.0 for v in same), f"{sum(v == 0.0 for v in same)} of {len(same)} rows", of=len(same))
        if any(v != 0.0 for v in same):
            for u in range(4, 16):
                print(f"RES   row {u}: largest difference by position", {q: float(f"{v:.1e}") for q, v in list(got[u].items())[:12]})
        fin = [np.isfinite(v).all() and np.abs(v).max() > 0 for u in range(4) for v in got[u].values()]
        check("logits finite and not all zero", all(fin), of=len(fin))
        if whole:
            for t in range(4):
                pos, rows = at[t]
                q = pos < size[t]
                if q.any():
                    kl, top1 = metrics.compare(np.asarray(g[t].logits()[rows[q]]), np.stack([got[t][int(v)] for v in pos[q]]))
                    for name, s in metrics.buckets(kl, top1, pos[q], [0, 512, 1024, 2048, 4096]):
                        print("RES", TEXTS[t], name, s, flush=True)
        # free run of all rows but the unused one, each from its own end
        last = [(hist[u][size[u] - 1 : size[u] + 2] if size[u] else [PAD_ID] * 3) for u in range(16)]
        pos = [int(s) - 1 for s in size]
        six.force(last, pos, slot.tolist(), [GREEDY] * 16)
        steps = 100
        f0 = six.step()
        t0 = time.perf_counter()
        for _ in range(steps):
            f = six.step()
        ttnn.synchronize_device(m)
        print(f"RES free run: {(time.perf_counter() - t0) / steps * 1e3:.3f} ms per step")
        run = np.stack([six.tokens(f0 + i) for i in range(steps + 1 - 12, steps + 1)]).T
        print("RES its last tokens, rows 0-3", run[:4].tolist())
        check("the unused row has no token, all others have", (run[UNUSED] == 0x1FFFF).all() and (np.delete(run, UNUSED, 0) < 120832).all(), of=run.size)
        if stuck(six.d, "free run"):
            return one, six
        # the one-user program goes on with a row's state, then the 16 again
        first = {}
        for u in (0, 2):
            one.force(last[u], pos[u], int(slot[u]))
            t = one.token(one.step())
            first[u] = t
        if one.d.stuck_report():
            check("one user after 16", False)
            return one, six
        six.force(last, pos, slot.tolist(), [GREEDY] * 16)
        t = six.tokens(six.step())
        check("next token from both programs after changes of bucket", all(first[u] == t[u] for u in first), f"{first} {t[[0, 2]].tolist()}", of=len(first))
        stuck(six.d, "after the changes")
        return one, six


if __name__ == "__main__":
    a, b = (int(v) for v in sys.argv[1].split("-"))
    layers = list(range(a, b + 1))
    if sys.argv[2] == "speed":
        speed(layers, "ram" in sys.argv)
    elif sys.argv[2] == "state":
        state(layers, "ram" in sys.argv)
    elif sys.argv[2] == "few":
        few(layers, "ram" in sys.argv)
    elif sys.argv[2] == "repeat":
        repeat(layers, "ram" in sys.argv, int(sys.argv[3]))
    elif sys.argv[2] == "ties":
        ties(layers, "ram" in sys.argv)
    elif sys.argv[2] == "swe":
        swe(layers, "ram" in sys.argv)
    elif sys.argv[2] == "texts":
        texts(layers, "ram" in sys.argv, "long" in sys.argv)
    else:
        main(layers, int(sys.argv[2]), "ram" in sys.argv)
    print("RES", "PASS" if ok else "FAIL", f"({len(EMPTY)} comparisons had nothing to compare: {EMPTY})" if EMPTY else "")
    sys.exit(not ok)
