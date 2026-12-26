"""A prompt read by prefill and continued by decode, against the same tokens forced through decode one by one, and against the goldens.

  python tests/test_p_prompt.py text:prompt:more[:edge],... [sizes]   [loud] [stress=N] [noforce] [served]   (tools/djob.sh)   prompt: its length, more: forced tokens behind it; sizes: chunk sizes, 128,512

edge: a chunk ends there (a multiple of 256), so that the next one starts at that edge as behind a cached prefix, where a chunk
of 2048 overwrites rows of the sliding windows that it still needs; without it all chunks start at multiples of the largest size.

text "same": one token over and over: all tokens want the same few experts and the scores of earlier groups are equal; judged against the forced run only.
text "rep": the tokens of long32k over and over, for the time of a prompt of any length; nothing to compare with. "random": the same with random tokens.

served: the memory of the server: 16 users, a pool of 6144 blocks (1.5M tokens).
once: an own_* text is read once instead of four times, so without the check of repeats and without the forced run; with twice also a second time, for the repeat. keep=TEXT: its reference is not opened; the logits of
its scored positions go to work/own/kept_<P_TAG>TEXT_N.npz and tests/p_kept.py judges them once the reference is confirmed. The KL of every scored position of an own_* text is
kept in work/own, with P_TAG in the name, for tests/p_pair.py.
noforce: without the forced run, for long prompts: repeats are judged, the KL against the golden is only shown.

Only the assistant's tokens are scored, as in test_model.py: in other text (mixed4k 128-189) both ways are 0.6 nats from fp32.
Passes if the prefilled run is within 0.05 nats of the forced one and not more than 0.01 further from the golden than that one is.
Prefill comes first, when the state holds what the captures left (pad tokens), so a part of the state that it does not write shows
as a difference; then the forced run, which overwrites it; then prefill again: the logits must be the first ones bit for bit.
stress=N: then N chunks of mixed sizes, texts, starts and lengths (one in five starts at token 2048) with decode steps between some,
for hangs that come once in many chunks, the steps for one user or for 16 (15 users in slots 1 .. 15). After every 50 chunks (or a sixth of them), for the
first case's prompt and for prompts of 2048, 2049 and 2460 tokens, the last also with its second chunk from token 256 on: the slot's state becomes garbage (two kinds, in turns), then a
16-user step and directly behind it the prompt and one decode step. Its logits and its whole state in DRAM must be those from before
the chunks bit for bit, and so must the tokens of the 16-user step and all state that is not the slot's. After 40 s without progress tests/p_dump.py prints what the experts stage holds; the job's watchdog has to end the hang."""
import os, sys, time, zlib
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tests import p_dump
from models.autoports.tencent_hy4_1_flash.tests.test_p_repeat import JUNK, State
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.decode16.users import SixteenUsers
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE = 0x15A400  # what the 2048-token chain needs


def check_golden(text):
    """before anything is loaded: is the reference whole?"""
    g = Golden(text)  # opens tokens, roles and masks
    at, x = g.logit_positions(), g.logits()
    assert x.shape == (len(at), 120832), f"{text}: logits {x.shape} for {len(at)} positions"
    assert np.isfinite(x[[0, len(at) // 2, -1]]).all() and x[-1].any(), f"{text}: logits are not finished"


def main(cases, sizes):
    for text in {c[0] for c in cases} - {"rep", "random", "same"} - {x[5:] for x in sys.argv if x.startswith("keep=")}:
        check_golden(text)
    ck, tab, bad = Checkpoint(), E.Tables(), []
    n = next((int(x[7:]) for x in sys.argv if x.startswith("stress=")), 0)
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        blocks, many = max(48 if n else 256, max(c[1] + c[2] for c in cases) // 256 + 18), n or "served" in sys.argv  # stress reads the whole state often
        blocks = max(blocks, 6144) if "served" in sys.argv else blocks
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=blocks, arena=arena, slots=16 if many else 1)
        six = SixteenUsers(u, bail=300_000_000) if many else None
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 15)[: u.d.table.shape[1]])
        for s in range(1, 16 if many else 0):
            u.d.write_table(s, 0, [u.d.pool_blocks - s])
        taken = lambda: ttnn.get_memory_view(m, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 8
        was = taken()
        p = Prefill(m, ck, W, tab, u.d, arena, sizes)
        print(f"RES prefill's own DRAM: {(taken() - was) / 1e6:.0f} MB per chip, without traces", flush=True)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        u.force([120002] * 3, 0)
        u.step()
        if six:
            six.force([[120002] * 3] * 16, [-1] * 16, [0] * 16, [GREEDY] * 16)
            six.step()
        ttnn.synchronize_device(m)
        used = lambda: ttnn.get_memory_view(m, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank * 8
        u.capture()
        if six:
            six.capture()
        t0, was = time.time(), used()
        p.capture((lambda line: print("capture:", line, flush=True)) if "loud" in sys.argv else None)
        dram = ttnn.get_memory_view(m, ttnn.BufferType.DRAM)
        print(f"RES prefill captured in {time.time() - t0:.1f} s, traces {used() - was} bytes per chip; DRAM free {dram.total_bytes_free_per_bank * 8 / 1e6:.0f} MB per chip", flush=True)
        for text, k, more, *edge in cases:
            bad += [(text, k, w) for w in (timing(m, u, p, k, sizes, text) if text in ("rep", "random") else one(m, u, p, Same(k + more + 8) if text == "same" else Golden(text), text, k, more, sizes, *edge))]
        if n and not bad:
            bad += stress(m, u, six, p, *cases[0][:2], sizes, n)
        if six:
            six.close()
        u.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


def stress(m, u, six, p, text, n, sizes, rounds):
    names, rng = ("mixed4k", "reason", "code", "agentic"), np.random.default_rng(0)
    texts = [np.r_[[120002, 120002], np.asarray(Golden(t).tokens)].astype(np.int32) for t in names]
    c = p.chains[sizes[-1]]
    beat = os.environ.get("P_BEAT") or f"/tmp/p_beat_{os.getpid()}"
    say = lambda line: open(beat, "w").write(line)
    say("start")
    dump = p_dump.start(c, u.d.arena.l1, beat)

    def first(text, n, edge):
        ids, at = texts[names.index(text)], 0
        while at < n - 1:
            k = min(sizes[-1], (edge if at < edge else n - 1) - at)
            p.chunk(0, ids[at : at + k + 2], at, k)
            at += k
        u.force(ids[n - 1 : n + 2], n - 1)
        u.step()
        return u.d.read_logits().copy()

    def users(q):
        """a step of 15 users at position q, each in its text from another place on"""
        rows = [[120002] * 3] + [texts[s % 4][100 * s + q : 100 * s + q + 3].tolist() for s in range(1, 16)]
        six.force(rows, [-1] + [q] * 15, list(range(16)), [GREEDY] * 16)
        return six.step()

    P = 50
    for q in range(P + 1):
        users(q)
    users(P)
    t16 = np.asarray(six.tokens(six.one.feed)).copy()
    l16 = six.read_logits()[1:].copy()
    st, prompts = State(m, u.d), list(dict.fromkeys([(text, n, 0), ("mixed4k", 2048, 0), ("mixed4k", 2049, 0), ("mixed4k", 2460, 0), ("mixed4k", 2460, 256)]))
    mine, turn, ref, others = st.pages(0), 0, {}, None
    t0, count, wrong = time.time(), dict.fromkeys(sizes, 0), []

    def check(i):
        nonlocal turn, others
        turn += 1
        for j, (text, n, edge) in enumerate(prompts):  # every prompt meets the other garbage in the next check
            kind = (turn + j) % 2
            say(f"check behind {i} chunks: {text} {n}")
            whole = st.read()
            for x, at, v in zip(whole, mine, JUNK[kind]):
                x[:, at] = v
            st.write(whole)
            feed = users(P)
            a = first(text, n, edge)  # its first chunk is submitted while the 16-user step runs
            same16 = np.array_equal(t16, np.asarray(six.tokens(feed)))
            whole = st.read()
            part = [x[:, at].copy() for x, at in zip(whole, mine)]
            for x, at in zip(whole, mine):
                x[:, at] = 0
            if others is None:
                others = whole
            rest = all(np.array_equal(x, y) for x, y in zip(whole, others))
            a0, part0, kind0 = ref.setdefault((text, n, edge), (a, part, kind))
            same = np.array_equal(a, a0)
            real, behind, lines = st.compare(part0, kind0, part, kind, n, mine)
            w = [f"{text} {n} edge {edge}: {x}" for x, bad in (("logits", not same), ("state", real), ("tokens of 16 users", not same16), ("state of others", not rest), ("not finite", not np.isfinite(a).all())) if bad]
            wrong.extend(w)
            print(f"RES stress, behind {i} chunks, {text} {n}, first edge {edge}, garbage {kind} first, directly behind a 16-user step: {'DIFFERENT ' + str(w) if w else 'all equal'}; {real} words of its state differ, {behind} behind its end", flush=True)
            for line in lines[:6]:
                print("RES    ", line, flush=True)

    check(0)
    check(0)  # with the other garbage
    every = max(50, rounds // 6)  # a check reads the state of all slots ten times
    for i in range(rounds):
        T, w, edge = int(rng.choice(sizes)), int(rng.integers(4)), rng.random() < 0.2
        w = 0 if edge or T == 2048 else w  # the other texts are shorter
        ids = texts[w]
        at = 2048 if edge and T < 2048 else int(rng.integers((len(ids) - 6 - T) // 256 + 1)) * 256
        k = T if rng.random() < 0.5 else int(rng.integers(max(sizes[sizes.index(T) - 1] if sizes.index(T) else 0, 0) + 1, T + 1))
        steps = int(rng.integers(1, 5)) if rng.random() < 0.3 else 0
        many = rng.random() < 0.5
        line = f"chunk {i}: {names[w]} {at} to {at + k}, {T} tokens, {steps} decode steps for {16 if many else 1} behind it"
        count[T] += 1
        p.chunk(0, ids[at : at + k + 2], at, k)
        for q in range(at + k, at + k + steps):
            if many:
                users(P)
            else:
                u.force(ids[q : q + 3], q)
                u.step()
        if rng.random() < 0.5:  # the others follow each other without the host waiting, as chunks of a long prompt do
            ttnn.synchronize_device(m)
            say(line)
        if i % every == every - 1:
            print(f"stress: {i + 1} chunks, {time.time() - t0:.0f} s; {line}", flush=True)
            check(i + 1)
            say(line)
    users(P)
    same16 = np.array_equal(l16, six.read_logits()[1:])
    dump.kill()
    print(f"RES stress: {count} chunks of so many tokens in {time.time() - t0:.0f} s, no hang; wrong: {wrong or 'nothing'}; logits of the 16-user step behind them {'equal' if same16 else 'DIFFERENT'}", flush=True)
    return [("stress", n, w) for w in wrong + ["logits of 16 users"] * (not same16)]


def groups(p, T):
    """behind a chunk: how many different groups of a chip 32 neighbouring tokens want together, in the last layer with attention ->
    text. The fullest tile row of each pass of 512 tokens sets the attention's time (PREFILL.md)"""
    sel = [ttnn.to_torch(x).numpy().reshape(T, -1).astype(np.uint32, copy=False) for x in ttnn.get_device_tensors(p.chains[T].att["dsa"].t["sel"])]
    n = np.array([[len(np.unique(np.concatenate([np.ascontiguousarray(q[1:]).view(np.uint16)[: q[0]] for q in c[r : r + 32]]))) for r in range(0, T, 32)] for c in sel])
    return f"{n.mean():.0f} ({n.reshape(4, -1, min(16, T // 32)).max((0, 2)).tolist()})"


def timing(m, u, p, n, sizes, which="rep"):
    """a prompt of n tokens twice: as fast as it goes, then chunk by chunk"""
    text = np.asarray(Golden("long32k").tokens) if which == "rep" else np.random.default_rng(0).integers(0, 120000, n)
    ids = np.r_[[120002, 120002], np.tile(text, -(-n // len(text)))[: n + 1]].astype(np.int32)
    chunks = [(at, min(sizes[-1], n - 1 - at)) for at in range(0, n - 1, sizes[-1])]
    show = sorted({min(int(q), len(chunks) - 1) for q in [0, 1, *2.0 ** np.arange(1, 10), len(chunks) - 2] if q >= 0})
    d, wanted = [], {}

    def run(each):
        ttnn.synchronize_device(m)
        t0 = time.perf_counter()
        for i, (at, k) in enumerate(chunks):
            t1 = time.perf_counter()
            p.chunk(0, ids[at : at + k + 2], at, k)
            if each or i % 16 == 15:  # not more than 16 in the queue
                ttnn.synchronize_device(m)
            if each:
                d.append((time.perf_counter() - t1) * 1e3)
                if i in show and i and k == sizes[-1]:
                    wanted[at] = groups(p, k)
            if i % 64 == 63:
                print(f"{at + k} of {n} tokens", flush=True)
        ttnn.synchronize_device(m)
        t1 = time.perf_counter()
        u.force(ids[n - 1 : n + 2], n - 1)
        u.step()
        return t1 - t0, u.d.read_logits().copy()

    s, a = run(False)
    _, b = run(True)
    same = np.array_equal(a, b)
    print(f"RES SUMMARY {which}: prompt of {n} tokens: {s:.3f} s, {(n - 1) / s:.0f} tokens/s, {len(chunks)} chunks; one by one {sum(d) / 1e3:.3f} s, ms at token: "
          + ", ".join(f"{chunks[q][0]}: {d[q]:.1f}" for q in show) + f"; repeat {'equal' if same else 'DIFFERENT'}, logits {zlib.crc32(np.ascontiguousarray(a).tobytes()):08x}", flush=True)
    if wanted:
        print("RES groups per chip that 32 neighbours want, mean (fullest row of each pass), by the chunk's first token: " + "; ".join(f"{k}: {v}" for k, v in wanted.items()), flush=True)
    return [] if same and np.isfinite(a).all() else ["repeat"]


class Same:
    """one token over and over; no golden"""

    def __init__(self, n, token=1000):
        self.tokens, self.model_mask = np.full(n, token, np.int32), np.ones(n, bool)

    def logit_positions(self):
        return np.arange(len(self.tokens))


def one(m, u, p, g, text, n, more, sizes, edge=0):
    assert edge % 256 == 0 and edge < n - 1
    ids, bad = np.r_[[120002, 120002], np.asarray(g.tokens[: n + more])].astype(np.int32), []  # ids[i + 2]: position i

    def fill():
        at = 0
        while at < n - 1:
            k = min(sizes[-1], (edge if at < edge else n - 1) - at)
            t0 = time.perf_counter()
            p.chunk(0, ids[at : at + k + 2], at, k)
            if at == 0:
                host.append((time.perf_counter() - t0) * 1e3)
            at += k

    def tail():
        """-> logits of positions n - 1 .. n + more - 1"""
        out = []
        for i in range(n - 1, n + more):
            u.force(ids[i : i + 3], i)
            u.step()
            out.append(u.d.read_logits())
        return np.stack(out)

    def prefilled():
        ttnn.synchronize_device(m)
        t0 = time.perf_counter()
        fill()
        ttnn.synchronize_device(m)
        times.append((time.perf_counter() - t0) * 1e3)
        print(f"{text} {n}: filled {len(times)} times, now {more + 1} steps", flush=True)  # for the watchdog
        return tail()

    times, host = [], []  # host: until p.chunk returns for the first chunk
    a = prefilled()
    if u.d.stuck_report():
        sys.exit("RES FAIL stuck")
    at = np.arange(n - 1, n + more)
    mine = metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[at] & np.isin(at, g.logit_positions())
    if not mine.any():  # nothing to compare with: times, and the same bits each time
        for _ in range(3):
            if not np.array_equal(a, prefilled()):
                bad.append("repeat")
        print(f"RES SUMMARY {text} prompt {n}: prefill {min(times):.1f} ms (all {[round(t, 1) for t in times]}); repeats {'differ' if bad else 'equal'}; no golden here", flush=True)
        return bad + ["not finite"] * (not np.isfinite(a).all())
    once = "once" in sys.argv and text.startswith("own_")
    forced = "noforce" not in sys.argv and not once or text == "same"
    for i in range(n - 1 if forced else 0):
        u.force(ids[i : i + 3], i)
        u.step()
        if i % 4000 == 3999:
            ttnn.synchronize_device(m)
            print(f"forced decode: {i + 1} of {n - 1} tokens", flush=True)
    b = tail() if forced else None
    if f"keep={text}" in sys.argv:
        out = f"/home/ttuser/bringup-hy41-opus56/work/own/kept_{os.environ.get('P_TAG', '')}{text}_{n}.npz"
        np.savez(out, at=at[mine], logits=a[mine])
        print(f"RES {text} {n}: logits of {mine.sum()} positions kept in {out}, NOT JUDGED", flush=True)
    again = 3 if not once else 1 if "twice" in sys.argv else 0
    for _ in range(again):
        if not np.array_equal(a, prefilled()):
            bad.append("repeat")
    where = {int(q): i for i, q in enumerate(g.logit_positions())}
    ref = None if text == "same" or f"keep={text}" in sys.argv else np.asarray(g.logits()[[where[int(q)] for q in at[mine]]])
    kl = {}
    pairs = [("prefilled against the golden", ref, a[mine])]
    if forced:
        pairs = [("prefilled against forced", b[mine], a[mine]), *pairs, ("forced against the golden", ref, b[mine])]
    for name, x, y in [q for q in pairs if q[1] is not None and (ref is not None or "golden" not in q[0])]:
        k, top1 = metrics.compare(x, y)
        kl[name[:9] + name[-6:]] = k.mean()
        if name == "prefilled against the golden" and text.startswith("own_"):
            np.savez(f"/home/ttuser/bringup-hy41-opus56/work/own/prefilled_{os.environ.get('P_TAG', '')}{text}_{n}.npz", at=at[mine], kl=k, top1=top1)
        print(f"RES {text} {n} {name}: KL mean {k.mean():.4f}, first {k[0]:.4f}, max {k.max():.4f}, same top token {np.mean(top1):.3f}, n {len(k)}", flush=True)
    print(f"RES {text} {n}: the host is through with the first chunk in {min(host):.1f} ms (all {[round(t, 1) for t in host]})", flush=True)
    ttnn.synchronize_device(m)
    t0 = time.perf_counter()
    fill()
    u.force(ids[n - 1 : n + 2], n - 1)
    tok = u.token(u.step())
    first = (time.perf_counter() - t0) * 1e3
    print(f"RES SUMMARY {text} prompt {n}{f', a chunk starts at {edge}' if edge else ''}: prefill {min(times):.1f} ms (all {[round(t, 1) for t in times]}), with the first token {first:.1f} ms (token {tok}, by the logits {int(a[0].argmax())}); {'read once, repeats not looked at' if not again else f"read {again + 1} times, repeats {'differ' if bad else 'equal'}"}; logits {zlib.crc32(np.ascontiguousarray(a).tobytes()):08x}", flush=True)
    if not forced:
        return bad + ["not finite"] * (not np.isfinite(a).all())  # the distance to the golden is only shown: no forced run to judge it by
    vf, vg, fg = kl.values() if ref is not None else (*kl.values(), 0.0, 0.0)
    if not (np.isfinite(a).all() and vf <= 0.05 and vg <= fg + 0.01):
        bad.append("logits")
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    main([(c[0], *map(int, c[1:])) for c in (c.split(":") for c in a[0].split(","))], tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else (128, 512))
