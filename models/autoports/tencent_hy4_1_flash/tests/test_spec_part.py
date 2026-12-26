"""Where the verify pass parts from the one-user step on the soak's slots (tests/test_soak.py): logits and sampler looked at separately.

  HY41_SPEC=3 tools/djob.sh -n part -t 1500 -- python -u tests/test_spec_part.py [steps] [seeds]     logits' 256 best and everything else to <work>/spec/part.npz

1 forced: the one-user step runs freely, pass (one row) and 16-user program get its tokens. KL (one-user step || other) by step behind the prefill, so that a wrong start would show;
  every token given against the one that the host's copy of the sampler (ref/sampler.cpp) draws from the same program's logits with (seed, position + 1), 1 / 0.9 as fp32
2 rows: passes of four rows, each row's token against the host's draw from its logits
3 rounds: each stream started twice, as served (one trace), and with pass and drafter submitted apart, since the drafter writes its logits over the pass's: the lines have to be
  the same, and every accepted row's token the host's draw from the pass's logits
4 free: other seeds from the same state, both programs on their own tokens, until they part; against the rate that 1's logits give with the same noise on both

  ... tests/test_spec_part.py again     from part.npz: 3, and every step with KL above 1 in either program three times in each of the three (bit for bit?), all pairs of KL, and the
  one-user step behind a prefill of the whole text (is it the step, or the state that decode wrote?). Full logits to part_jumps.npz, the texts to jumps/slot<n>.json

  ... tests/test_spec_part.py cross     the same steps, each program's step on the state that each program (and prefill) wrote; the engram rows in L1 before the step against the
  tables; the state's words of some steps to jumps/state_*.npz; and as a control the short slots from position 0 by decode alone, without any prefill"""
import ctypes, json, os, sys, time
import numpy as np, torch, ttnn
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tests.test_soak import LENGTHS, MOST, prompt_ids
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID, Sampling

OUT = "/home/ttuser/bringup-hy41-opus56/work/spec/part.npz"
KEEP, EXTRA, DRAFTS, ROUNDS, FREE = 256, 8, 3, 40, 150
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)


class Host:
    """the device's sampler on the host; misses are named with the winner's lead"""

    def __init__(s):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ref"))
        from sampler_check import lib

        s.L, s.seen, s.miss = lib("off"), {}, {}
        s.L.draws_one.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64] + [ctypes.c_void_p] * 6 + [ctypes.c_int]

    def draw(s, x, seeds, pos, T=0.9):
        """tokens for the position behind `pos`, and the winner's lead"""
        n = len(seeds)
        x, q, p, inv = np.ascontiguousarray(x, np.float32), np.asarray(seeds, np.uint64), np.full(n, pos + 1, np.int64), np.full(n, 1 / T, np.float32)
        out, ref, gap = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n)
        s.L.draws_one(ptr(x), x.size, n, ptr(inv), ptr(q), ptr(p), ptr(out), ptr(ref), ptr(gap), 2)
        return out, gap

    def check(s, what, x, sampling, pos, token, where):
        if sampling.temperature:
            (t,), (g,) = s.draw(x, [sampling.seed], pos, sampling.temperature)
        else:
            b = np.partition(x, -2)[-2:]
            t, g = x.argmax(), b[1] - b[0]
        what = f"{what}, {'0.9' if sampling.temperature else 'greedy'}"
        s.seen[what] = s.seen.get(what, 0) + 1
        s.miss.setdefault(what, [])
        if t != token:
            s.miss[what].append((where, int(token), int(t), float(g)))

    def report(s):
        bad = 0
        for k, n in s.seen.items():
            m = [v for v in s.miss[k] if v[3] >= 1e-4]  # as tests/test_sampler.py: below that the SFPU's rounding decides
            bad += len(m)
            print(f"RES sampler, {k}: {n} tokens against the host's draw from the same logits: {len(s.miss[k])} others, {len(m)} with a lead of 1e-4 or more {'ok' if not m else 'WRONG'}", flush=True)
            for v in s.miss[k][:40]:
                print("RES    where, token, the host's, its lead:", *v, flush=True)
        return bad


def against(a, b):
    """KL(a || b), top-1 differs, a's lead of its best over b's best"""
    p, q = (torch.from_numpy(np.ascontiguousarray(v)).double().log_softmax(-1) for v in (a, b))
    return float((p.exp() * (p - q)).sum()), float(a.argmax() != b.argmax()), float(a[a.argmax()] - a[b.argmax()])


def jumps(b, again, hist, first, how, sync, repeats=3):
    z = np.load(OUT)
    k, tok, n = z["res"][..., 0], z["tokens"], z["res"].shape[2]
    at = [(int(s), int(i)) for s, i in zip(*np.where(k.max(0) > 1))]
    want, u, v, six = {s: [i for q, i in at if q == s] for s in range(16)}, b.u, b.verify, b.sixteen
    text = {}
    x = np.zeros((4, len(at), repeats, 120832), np.float32)  # one-user step, pass, 16 users, one-user step behind a prefill of the whole text
    os.makedirs(os.path.dirname(OUT) + "/jumps", exist_ok=True)
    for s in range(16):
        again(s)
        L, last = LENGTHS[s], max(want[s], default=-1)
        text[s] = hist[s] + [first[s]] + [int(t) for t in tok[s]]
        json.dump(dict(slot=s, prompt=L, steps=want[s], ids=text[s][2:]), open(f"{os.path.dirname(OUT)}/jumps/slot{s}.json", "w"))
        for w in range(repeats):
            for p in (0, 1):
                again(s)
                for i in range(last + 1):
                    if p == 0:
                        if i == 0:
                            u.force(text[s][L : L + 3], L, s, how[s])
                        t = u.token(u.step())
                        assert t == tok[s][i], f"slot {s} step {i}: the one-user step gives {t}, before {tok[s][i]}"
                    else:
                        v.block(text[s][L + i : L + i + 3], L + i, s, how[s])
                        v.tokens(v.step())
                    if i in want[s]:
                        sync()
                        x[p, at.index((s, i)), w] = u.d.read_logits() if p == 0 else v.read_logits()[0]
            for i in want[s]:
                b.snapshot_load(s, s, 256 * ((L - 1) // 256))
                e = 256 * ((L - 1) // 256)
                x[3, at.index((s, i)), w] = b.prefill(s, np.asarray(text[s][e : L + i + 3]), e, L + i + 1, "logits", GREEDY)
        again(s)
        print(f"slot {s}: {len(want[s])} steps", flush=True)
    for w in range(repeats):
        if w:
            for s in range(16):
                again(s)
        for i in range(max(i for _, i in at) + 1):
            six.force([text[s][LENGTHS[s] + i : LENGTHS[s] + i + 3] for s in range(16)], [q + i for q in LENGTHS], list(range(16)), how)
            six.tokens(six.step())
            if any(i == q for _, q in at):
                sync()
                y = six.read_logits()
                for j, (s, q) in enumerate(at):
                    if q == i:
                        x[2, j, w] = y[s]
    np.savez(OUT.replace(".npz", "_jumps.npz"), at=at, logits=x[:, :, 0])
    names = ("one user", "pass", "16 users", "one user behind a prefill")
    same = np.array([[all(np.array_equal(x[p, j, 0], x[p, j, w]) for w in range(repeats)) for j in range(len(at))] for p in range(4)])
    print(f"RES {len(at)} steps with KL above 1, {repeats} times: bit for bit the same in", ", ".join(f"{n} {int(q.sum())}" for n, q in zip(names, same)), flush=True)
    P = torch.from_numpy(x[:, :, 0]).double().log_softmax(-1)
    kl = lambda p, q: ((P[p].exp() * (P[p] - P[q])).sum(-1) + (P[q].exp() * (P[q] - P[p])).sum(-1)).numpy() / 2  # the same both ways
    pairs = {(p, q): kl(p, q) for p in range(4) for q in range(p + 1, 4)}
    for (p, q), y in pairs.items():
        print(f"RES {names[p]} and {names[q]}: KL (mean of both ways) mean {y.mean():.3f}, median {np.median(y):.3f}, above 1: {int((y > 1).sum())}", flush=True)
    alone = [sum(all(pairs[tuple(sorted((p, q)))][j] > 1 for q in range(4) if q != p) and all(pairs[a, c][j] < 0.5 for a in range(4) for c in range(a + 1, 4) if p not in (a, c)) for j in range(len(at))) for p in range(4)]
    print("RES alone against the three others, which agree:", ", ".join(f"{n} {a}" for n, a in zip(names, alone)), flush=True)
    for j, (s, i) in enumerate(at):
        print(f"RES slot {s} step {i} position {LENGTHS[s] + i}: " + ", ".join(f"{p}-{q} {y[j]:.2f}" for (p, q), y in pairs.items()) + " | best, probability: " + "; ".join(f"{int(P[p, j].argmax())} {float(P[p, j].max().exp()):.3f}" for p in range(4)), flush=True)


WRITERS, READERS, STATES, SHORT = ("one user", "pass", "16 users", "prefill"), ("one user", "pass", "16 users"), ((10, 292), (15, 235), (15, 105), (3, 77), (7, 94), (6, 20)), (10, 15, 3, 11, 2)


def sym(P, Q):
    """mean of both KL, [..., vocabulary] log-probabilities"""
    return ((P.exp() * (P - Q)).sum(-1) + (Q.exp() * (Q - P)).sum(-1)) / 2


def cross(b, again, hist, first, how, sync, m):
    from models.autoports.tencent_hy4_1_flash.tests.test_p_repeat import State
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import M

    z, t0, D = np.load(OUT), time.time(), os.path.dirname(OUT) + "/jumps"
    k, tok, n = z["res"][..., 0], z["tokens"], z["res"].shape[2]
    at = [(int(s), int(i)) for s, i in zip(*np.where(k.max(0) > 1))]
    want = {s: [i for q, i in at if q == s] for s in range(16)}
    text = {s: hist[s] + [first[s]] + [int(t) for t in tok[s]] for s in range(16)}  # position p is text[p + 2]
    u, v, six, state = b.u, b.verify, b.sixteen, State(m, b.u.d)
    x, rows = np.zeros((4, 3, len(at), 120832), np.float32), []
    os.makedirs(D, exist_ok=True)

    def step(p, s, i, read=True):  # program p's step i of slot s, its tokens given
        L, last3 = LENGTHS[s] + i, text[s][LENGTHS[s] + i : LENGTHS[s] + i + 3]
        if p == 0:
            u.force(last3, L, s, how[s])
            u.token(u.step())
        elif p == 1:
            v.block(last3, L, s, how[s])
            v.tokens(v.step())
        else:
            six.force([last3] + [[PAD_ID] * 3] * 15, [L] + [-1] * 15, [s] + [0] * 15, [how[s]] + [GREEDY] * 15)
            six.tokens(six.step())
        if read:
            sync()
            return u.d.read_logits() if p == 0 else (v if p == 1 else six).read_logits()[0].copy()

    def dump(w, s, i):
        if (s, i) in STATES:
            a = state.read()
            np.savez(f"{D}/state_{s}_{i}_{w}.npz", end=LENGTHS[s] + i, table=b.u.d.table[s], **{f"t{q}": y[:, pg] for q, (y, pg) in enumerate(zip(a, state.pages(s)))})

    def engram(s, i):
        """the rows that the one-user step going on by itself is about to use, on every chip, against the tables"""
        sync()
        u.settle()
        p = LENGTHS[s] + i
        r = b.tables.tiles(text[s][p : p + 3], 1, 1)[:, 0].reshape(4, 1536)
        for c, t in enumerate(ttnn.get_device_tensors(u.d.l1)):
            l1 = ttnn.to_torch(t).numpy().reshape(110, -1)[u.d.ix[u.d.r.root]]
            for g in range(4):
                got = l1[(M.EVR + g * M.EVS + 64) // 4 :][:768].astype(np.int64).astype(np.uint32).view(np.uint16)
                rows.append((s, i, c, g, int((got != r[g]).sum())))

    free = []
    for s in range(16):
        L, last = LENGTHS[s], max(want[s], default=-1)
        if last < 0:
            continue
        for w in range(3):
            again(s)
            for i in range(last + 1):
                if i not in want[s]:
                    if w == 0 and i and i - 1 not in want[s]:
                        u.token(u.step())  # goes on by itself, as in the soak
                    else:
                        step(w, s, i, False)
                    continue
                j = at.index((s, i))
                dump(w, s, i)
                if w == 0:
                    if i:
                        engram(s, i)
                        assert u.token(u.step()) == tok[s][i], (s, i)
                        sync()
                        alone = u.d.read_logits().copy()
                for p in sorted(range(3), key=lambda p: p == w):  # the writer last, so that the state goes on as its own
                    x[w, p, j] = step(p, s, i)
                if w == 0 and i:
                    free.append(np.array_equal(alone, x[0, 0, j]))
        e = 256 * ((L - 1) // 256)
        for i in want[s]:
            b.snapshot_load(s, s, e)
            b.prefill(s, np.asarray(text[s][e : L + i + 2]), e, L + i, "none", None)
            sync()
            dump(3, s, i)
            for p in range(3):
                x[3, p, at.index((s, i))] = step(p, s, i)
        again(s)
        print(f"slot {s}: {len(want[s])} steps on four states, {time.time() - t0:.0f} s", flush=True)
    np.savez(OUT.replace(".npz", "_cross.npz"), at=at, logits=x, engram=rows)
    bad = [r for r in rows if r[4]]
    print(f"RES engram rows before {len(rows) // 16} of these steps, 4 layers on 4 chips, against the tables: {len(bad)} of {len(rows)} differ {'ok' if not bad else f'WRONG (slot, step, chip, layer, values) {bad[:12]}'}", flush=True)
    print(f"RES the one-user step going on by itself and given its tokens: bit for bit the same {sum(free)} of {len(free)}", flush=True)
    P = torch.from_numpy(x.reshape(12, len(at), -1)).double().log_softmax(-1)
    K = np.array([[sym(P[a], P[c]).numpy() for c in range(12)] for a in range(12)]).reshape(4, 3, 4, 3, len(at))  # writer, reader, writer, reader
    for p in range(3):
        print(f"RES {READERS[p]}'s step on two states, steps with KL above 1 of {len(at)}: " + ", ".join(f"{WRITERS[a]} / {WRITERS[c]} {int((K[a, p, c, p] > 1).sum())}" for a in range(4) for c in range(a + 1, 4)), flush=True)
    for w in range(4):
        print(f"RES two programs on the state of {WRITERS[w]}: " + ", ".join(f"{READERS[a]} / {READERS[c]} {int((K[w, a, w, c] > 1).sum())}" for a in range(3) for c in range(a + 1, 3)), flush=True)
    st = np.mean([K[a, p, c, p] for p in range(3) for a in range(4) for c in range(a + 1, 4)], 0)
    pr = np.mean([K[w, a, w, c] for w in range(4) for a in range(3) for c in range(a + 1, 3)], 0)
    print(f"RES mean KL, same program on other states {st.mean():.3f}, other programs on the same state {pr.mean():.3f}; steps where the state / the program counts more than 4 times as much: {int((st > 4 * pr).sum())} / {int((pr > 4 * st).sum())}", flush=True)
    for j, (s, i) in enumerate(at):
        best = lambda w, p: f"{int(x[w, p, j].argmax())} {float(P[3 * w + p, j].max().exp()):.2f}"
        print(f"step {s:2d}/{i:3d} at {LENGTHS[s] + i:5d}: state {st[j]:6.2f} program {pr[j]:6.2f} | " + " | ".join(f"{WRITERS[w]}: " + ", ".join(best(w, p) for p in range(3)) for w in range(4)), flush=True)

    # the control: no prefill at all
    y = {}
    for s in SHORT:
        L = LENGTHS[s]
        y[s] = np.zeros((4, n, 120832), np.float32)  # one-user step and pass behind the prefill; both from position 0
        for w in range(2):
            again(s)
            for i in range(n):
                y[s][w, i] = step(w, s, i)
        for w in range(2):
            p = 0
            while p < L:
                q = min(8, L - p) if w else 1
                if w:
                    v.block(text[s][p : p + q + 2], p, s)
                    v.step()
                else:
                    u.force(text[s][p : p + 3], p, s)
                    u.step()
                p += q
            sync()
            for i in range(n):
                y[s][2 + w, i] = step(w, s, i)
        np.save(f"{D}/logits_slot{s}.npy", y[s])
        print(f"slot {s} from position 0: {time.time() - t0:.0f} s", flush=True)
    names = ("one user behind the prefill", "pass behind the prefill", "one user from 0", "pass from 0")
    K = {(a, c): np.stack([np.concatenate([sym(*(torch.from_numpy(y[s][q, i : i + 50]).double().log_softmax(-1) for q in (a, c))).numpy() for i in range(0, n, 50)]) for s in SHORT]) for a in range(4) for c in range(a + 1, 4)}
    for (a, c), q in K.items():
        print(f"RES control, {names[a]} / {names[c]}: KL mean {q.mean():.4f}, median {np.median(q):.5f}, above 0.3 / 1 / 3: {int((q > 0.3).sum())} / {int((q > 1).sum())} / {int((q > 3).sum())} of {q.size}; above 1 by slot {dict(zip(SHORT, (q > 1).sum(1).tolist()))}", flush=True)
    return len(bad) + sum(not f for f in free)


def rate(k, n):
    """events in n steps, with the exact 95% interval of a Poisson count"""
    from scipy.stats import chi2

    lo, hi = (chi2.ppf(0.025, 2 * k) / 2 if k else 0.0), chi2.ppf(0.975, 2 * k + 2) / 2
    return f"{k} in {n} steps, {100 * k / n:.2f} % ({100 * lo / n:.2f} to {100 * hi / n:.2f})"


def main(n, nseeds, only=False):
    torch.set_num_threads(4)
    assert n <= MOST and FREE <= MOST
    ids, how, host = prompt_ids(), [Sampling(0.9, 1000 + s) if s % 2 else GREEDY for s in range(16)], Host()
    os.environ.setdefault("HY41_PREFILL", "128,512,2048")
    pool = 1 << 18 if only == "cross" else 1 << 20  # whole states are read there
    os.environ["HY41_POOL_TOKENS"] = str(pool)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, pool, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        u, v, six, sync = b.u, b.verify, b.sixteen, lambda: ttnn.synchronize_device(m)
        page, hist, edge, first = 1, {}, {}, {}
        for s, k in enumerate(LENGTHS):
            c = -(-(k + MOST + 2) // 256)
            b.write_pages(s, 0, np.arange(page, page + c)), b.write_pages(s, c, np.zeros(1, np.int64))
            page += c
            hist[s] = [PAD_ID, PAD_ID] + ids[2500 * s : 2500 * s + k]
            edge[s] = (k - 1) // 256 * 256
            if edge[s]:
                b.prefill(s, np.asarray(hist[s][: edge[s] + 2]), 0, edge[s], "none", None)
            b.snapshot_save(s, edge[s], s)

        def again(s):
            """the prompt's end once more: what a run wrote into its unfinished group goes"""
            b.snapshot_load(s, s, edge[s])
            t = b.prefill(s, np.asarray(hist[s][edge[s] :]), edge[s], LENGTHS[s], "token", GREEDY)
            assert first.setdefault(s, t) == t, f"slot {s}: first token {t}, was {first[s]}"

        def one_row(s, sampling, count):
            """the pass on its own tokens, one row"""
            v.block((hist[s] + [first[s]])[-3:], LENGTHS[s], s, sampling)
            for _ in range(count):
                yield int(v.tokens(v.step())[0])
                if v.trace is None:
                    v.capture()

        def rounds():
            for s in range(16):
                L, sampling, seen = LENGTHS[s], Sampling(0.9, 3000 + s), []
                for start in range(3):  # 0: as served
                    again(s)
                    v.block((hist[s] + [first[s]])[-3:], L, s, sampling, drafts=DRAFTS, limit=256 * (-(-(L + MOST + 2) // 256)))
                    anchor, drafted, lines = L, [], []
                    for k in range(ROUNDS):
                        if start:
                            feed = v.step()
                            sync()
                            y = v.read_logits().copy()
                            v.draft()
                        else:
                            feed = v.round()
                        t = v.line(feed)
                        acc = int(t[8])
                        assert (anchor + acc + 1) & 0xFFFF == int(t[9]), (s, start, k, anchor, list(t))
                        lines.append([int(x) for x in t[2:10]])
                        if start:
                            for i, x in enumerate(drafted[:acc] + [int(t[2])]):  # the results of rows 0 .. acc
                                host.check(f"rounds, {'first' if k == 0 else 'later'} round of start {start}, row {i}", y[i], sampling, anchor + i, x, (s, k))
                        drafted, anchor = [int(x) for x in t[3 : 3 + DRAFTS]], anchor + acc + 1
                    sync()
                    seen.append(lines)
                other = [next((k for k, (a, c) in enumerate(zip(seen[0], x)) if a != c), None) for x in seen[1:]]
                lines_ok[s] = other == [None, None]
                print(f"RES slot {s}: {ROUNDS} rounds as served and apart, twice: {'the same lines ok' if lines_ok[s] else f'WRONG: other lines from round {other}'}, {anchor - L} tokens", flush=True)

        t0, lines_ok = time.time(), {}
        if only == "cross":
            for s in range(16):
                again(s)
            bad = cross(b, again, hist, first, how, sync, m)
            print(f"RES {'PASS' if not bad else 'FAIL'} cross: engram rows as in the tables, steps repeat; {time.time() - t0:.0f} s", flush=True)
            b.close()
            sys.exit(bool(bad))
        if only:
            rounds()
            jumps(b, again, hist, first, how, sync)
            bad = host.report() + sum(not x for x in lines_ok.values())
            print(f"RES {'PASS' if not bad else 'FAIL'} rounds: the tokens given are the sampler's draws from the pass's own logits; {time.time() - t0:.0f} s", flush=True)
            b.close()
            sys.exit(bool(bad))
        # 1
        one, text = np.empty((16, n, 120832), np.float32), {}
        res = np.zeros((2, 16, n, 4))  # pass, 16 users | slot | step | KL, top-1 differs, the one-user step's lead there, token differs
        drawn = np.zeros((16, n))  # share of EXTRA other seeds with which pass and one-user step draw different tokens
        best = np.zeros((2, 16, n, KEEP, 2), np.float32), np.zeros((2, 16, n, KEEP), np.int32), np.zeros((2, 16, n))  # one-user step, pass: [own, other's] logits of the own best ids; ids; logsumexp

        def keep(w, s, i, x, other):
            k = np.argpartition(x, -KEEP)[-KEEP:]
            best[0][w, s, i], best[1][w, s, i], best[2][w, s, i] = np.stack([x[k], other[k]], 1), k, float(torch.logsumexp(torch.from_numpy(x).double(), 0))

        for s in range(16):
            again(s)
            L, out = LENGTHS[s], []
            u.force((hist[s] + [first[s]])[-3:], L, s, how[s])
            for i in range(n):
                out.append(u.token(u.step()))
                sync()
                one[s, i] = u.d.read_logits()
                host.check("one-user step", one[s, i], how[s], L + i, out[i], (s, i))
            text[s] = hist[s] + [first[s]] + out
            again(s)
            for i in range(n):
                v.block(text[s][L + i : L + i + 3], L + i, s, how[s])
                x = int(v.tokens(v.step())[0])
                sync()
                y = v.read_logits()[0].copy()
                if v.trace is None:
                    v.capture()
                host.check("pass, one row", y, how[s], L + i, x, (s, i))
                res[0, s, i] = *against(one[s, i], y), x != out[i]
                more = [5_000_000 + 1000 * s + k for k in range(EXTRA)]
                drawn[s, i] = (host.draw(one[s, i], more, L + i)[0] != host.draw(y, more, L + i)[0]).mean()
                keep(0, s, i, one[s, i], y), keep(1, s, i, y, one[s, i])
            again(s)
            print(f"slot {s}: KL {res[0, s, :, 0].mean():.5f}, tokens that differ {int(res[0, s, :, 3].sum())} of {n}, {time.time() - t0:.0f} s", flush=True)
        print(f"RES one-user step and pass, {n} steps in 16 slots: {time.time() - t0:.1f} s", flush=True)
        for i in range(n):
            six.force([text[s][LENGTHS[s] + i : LENGTHS[s] + i + 3] for s in range(16)], [k + i for k in LENGTHS], list(range(16)), how)
            x = six.tokens(six.step())
            sync()
            z = six.read_logits()
            for s in range(16):
                host.check("16 users", z[s], how[s], LENGTHS[s] + i, int(x[s]), (s, i))
                res[1, s, i] = *against(one[s, i], z[s]), int(x[s]) != text[s][LENGTHS[s] + 3 + i]
        print(f"RES and 16 users: {time.time() - t0:.1f} s", flush=True)
        save = lambda **more: np.savez(OUT, res=res, drawn=drawn, lengths=LENGTHS, tokens=np.array([text[s][-n:] for s in range(16)]), best=best[0], ids=best[1], lse=best[2], **more)
        save()
        # 2: rows 0-3 of a pass, and 3: rounds. Greedy slots at 0.9 too, with another seed
        for s in range(16):
            L, sampling = LENGTHS[s], Sampling(0.9, 3000 + s)
            again(s)
            for i in range(0, min(80, n - 3), 4):
                v.block(text[s][L + i : L + i + 6], L + i, s, sampling)
                x = v.tokens(v.step())
                sync()
                y = v.read_logits()
                for r in range(4):
                    host.check(f"pass of 4, row {r}", y[r], sampling, L + i + r, int(x[r]), (s, i))
            print(f"slot {s}: rows and rounds, {time.time() - t0:.0f} s", flush=True)
        rounds()
        print(f"RES rows and rounds: {time.time() - t0:.1f} s", flush=True)
        # 4
        free = []
        for s in range(16):
            for k in range(nseeds):
                sampling = Sampling(0.9, 700_000 + 100 * s + k)
                again(s)
                u.force((hist[s] + [first[s]])[-3:], LENGTHS[s], s, sampling)
                a = [u.token(u.step()) for _ in range(FREE)]
                again(s)
                p = next((i for i, x in enumerate(one_row(s, sampling, FREE)) if x != a[i]), FREE)
                free.append((s, k, p))
            print(f"slot {s}: free runs, {time.time() - t0:.0f} s", flush=True)
        free = np.array(free)
        print(f"RES free runs: {time.time() - t0:.1f} s", flush=True)
        save(free=free)
        stuck = [(name, d.stuck(d.read())[:4]) for name, d in (("one", u.d), ("verify", v.d), ("sixteen", six.d)) if b.arena.now == name]
        print("RES waits that gave up in the program loaded last:", stuck, flush=True)

        bad = host.report() + sum(not x for x in lines_ok.values())
        long = np.array(LENGTHS) >= 2048
        for k, name in enumerate(("pass", "16 users")):
            r = res[k]
            for s in range(16):
                kl, i = r[s, :, 0], int(r[s, :, 3].argmax()) if r[s, :, 3].any() else None
                print(f"RES {name}, slot {s:2d} at {LENGTHS[s]:5d}, {'0.9' if s % 2 else 'greedy'}: KL step 0 {kl[0]:.5f}, 1 {kl[1]:.5f}, 2-9 {kl[2:10].mean():.5f}, later {kl[10:].mean():.5f}; top-1 differs {r[s, :, 1].mean():.4f}, token {r[s, :, 3].mean():.4f}, first at {i}"
                      + (f": KL {kl[i]:.5f}, lead {r[s, i, 2]:.3f}" if i is not None else ""), flush=True)
            for what, q in (("greedy slots", ~(np.arange(16) % 2 > 0)), ("0.9 slots", np.arange(16) % 2 > 0), ("all", np.ones(16, bool)), ("below 2048", ~long), ("from 2048", long)):
                if not q.any():
                    continue
                y = r[q]
                print(f"RES {name}, {what}: KL {y[..., 0].mean():.5f}, step 0 {y[:, 0, 0].mean():.5f}, 1-9 {y[:, 1:10, 0].mean():.5f}, later {y[:, 10:, 0].mean():.5f}; top-1 differs {rate(int(y[..., 1].sum()), y[..., 1].size)}; token {rate(int(y[..., 3].sum()), y[..., 3].size)}", flush=True)
        rng, by = np.random.default_rng(0), drawn.mean(1)
        boot = [by[rng.integers(0, 16, 16)].mean() for _ in range(4000)]
        print(f"RES same noise on both logits, {EXTRA} seeds a step: {100 * by.mean():.2f} % a step part (95% over slots {100 * np.percentile(boot, 2.5):.2f} to {100 * np.percentile(boot, 97.5):.2f}); by slot {np.round(100 * by, 2).tolist()}", flush=True)
        e, steps = int((free[:, 2] < FREE).sum()), int(np.minimum(free[:, 2] + 1, FREE).sum())
        print(f"RES free runs at 0.9: partings {rate(e, steps)}; by slot {[free[free[:, 0] == s, 2].tolist() for s in range(16)]}", flush=True)
        print(f"RES {'PASS' if not bad else 'FAIL'} the tokens given are the sampler's draws from the program's own logits", flush=True)
        b.close()
    sys.exit(bool(bad))


if __name__ == "__main__":
    if "cross" in sys.argv:
        main(300, 0, "cross")
    if "again" in sys.argv:
        main(300, 0, True)
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300, int(sys.argv[2]) if len(sys.argv) > 2 else 5)
