"""A prompt read by prefill and continued by decode, against the same tokens forced through decode one by one, and against the goldens.

  python tests/test_p_prompt.py text:prompt:more,... [sizes]   [loud] [stress=N]   (tools/djob.sh)   prompt: its length, more: forced tokens behind it; sizes: chunk sizes, 128,512

Only the assistant's tokens are scored, as in test_model.py: in other text (mixed4k 128-189) both ways are 0.6 nats from fp32.
Passes if the prefilled run is within 0.05 nats of the forced one and not more than 0.01 further from the golden than that one is.
Prefill comes first, when the state holds what the captures left (pad tokens), so a part of the state that it does not write shows
as a difference; then the forced run, which overwrites it; then prefill again: the logits must be the first ones bit for bit.
stress=N: then N chunks of mixed sizes, texts, starts and lengths with decode steps between some, for hangs that come once in many
chunks. After 40 s without progress tests/p_dump.py prints what the experts stage holds; the job's watchdog has to end the hang. The
first case's prompt must give the same logits before and behind them."""
import json, os, subprocess, sys, time
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref import metrics
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE = 0x15A400  # what the 2048-token chain needs


def main(cases, sizes):
    ck, tab, bad = Checkpoint(), E.Tables(), []
    with mesh("FABRIC_1D_RING", trace=100_000_000) as m:
        t0 = time.time()
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=256, arena=arena)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks))
        taken = lambda: ttnn.get_memory_view(m, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 8
        was = taken()
        p = Prefill(m, ck, W, tab, u.d, arena, sizes)
        print(f"RES prefill's own DRAM: {(taken() - was) / 1e6:.0f} MB per chip, without traces", flush=True)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        used = lambda: ttnn.get_memory_view(m, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank * 8
        u.capture()
        t0, was = time.time(), used()
        p.capture((lambda line: print("capture:", line, flush=True)) if "loud" in sys.argv else None)
        dram = ttnn.get_memory_view(m, ttnn.BufferType.DRAM)
        print(f"RES prefill captured in {time.time() - t0:.1f} s, traces {used() - was} bytes per chip; DRAM free {dram.total_bytes_free_per_bank * 8 / 1e6:.0f} MB per chip", flush=True)
        for text, n, more in cases:
            bad += [(text, n, w) for w in one(m, u, p, Golden(text), text, n, more, sizes)]
        n = next((int(x[7:]) for x in sys.argv if x.startswith("stress=")), 0)
        if n and not bad:
            bad += stress(m, u, p, *cases[0][:2], sizes, n)
        u.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


def stress(m, u, p, text, n, sizes, rounds):
    names, rng = ("mixed4k", "reason", "code", "agentic"), np.random.default_rng(0)
    texts = [np.r_[[120002, 120002], np.asarray(Golden(t).tokens)].astype(np.int32) for t in names]
    c = p.chains[sizes[-1]]
    beat = os.environ.get("P_BEAT") or f"/tmp/p_beat_{os.getpid()}"
    say = lambda line: open(beat, "w").write(line)
    say("start")
    what = json.dumps(dict(xdefs=c.mlp.xdefs, readers=c.mlp.readers, workers=c.mlp.workers))
    here = os.path.dirname(os.path.abspath(__file__))
    dump = subprocess.Popen([sys.executable, "-u", here + "/p_dump.py", beat, "40", hex(u.d.arena.l1.buffer_address()), beat + ".npz", what])

    def first():
        ids = texts[names.index(text)]
        for at in range(0, n - 1, sizes[-1]):
            k = min(sizes[-1], n - 1 - at)
            p.chunk(0, ids[at : at + k + 2], at, k)
        u.force(ids[n - 1 : n + 2], n - 1)
        u.step()
        return u.d.read_logits()

    a, t0, count = first(), time.time(), dict.fromkeys(sizes, 0)
    for i in range(rounds):
        T, w = int(rng.choice(sizes)), int(rng.integers(4))
        ids = texts[w]
        at = int(rng.integers((len(ids) - 6 - T) // 256 + 1)) * 256
        k = T if rng.random() < 0.5 else int(rng.integers(max(sizes[sizes.index(T) - 1] if sizes.index(T) else 0, 0) + 1, T + 1))
        steps = int(rng.integers(1, 5)) if rng.random() < 0.3 else 0
        line = f"chunk {i}: {names[w]} {at} to {at + k}, {T} tokens, {steps} decode steps behind it"
        count[T] += 1
        p.chunk(0, ids[at : at + k + 2], at, k)
        for q in range(at + k, at + k + steps):
            u.force(ids[q : q + 3], q)
            u.step()
        if rng.random() < 0.5:  # the others follow each other without the host waiting, as chunks of a long prompt do
            ttnn.synchronize_device(m)
            say(line)
        if i % 50 == 49:
            print(f"stress: {i + 1} chunks, {time.time() - t0:.0f} s; {line}", flush=True)
    ttnn.synchronize_device(m)
    same = np.array_equal(a, first())
    dump.kill()
    print(f"RES stress: {count} chunks of so many tokens in {time.time() - t0:.0f} s, no hang; logits behind them {'equal' if same else 'DIFFERENT'}", flush=True)
    return [] if same else [("stress", n, "repeat")]


def one(m, u, p, g, text, n, more, sizes):
    ids, bad = np.r_[[120002, 120002], np.asarray(g.tokens[: n + more])].astype(np.int32), []  # ids[i + 2]: position i

    def fill():
        at = 0
        while at < n - 1:
            k = min(sizes[-1], n - 1 - at)
            p.chunk(0, ids[at : at + k + 2], at, k)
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
        return tail()

    times = []
    a = prefilled()
    if u.d.stuck_report():
        sys.exit("RES FAIL stuck")
    for i in range(n - 1):
        u.force(ids[i : i + 3], i)
        u.step()
    b = tail()
    for _ in range(3):
        if not np.array_equal(a, prefilled()):
            bad.append("repeat")
    at = np.arange(n - 1, n + more)
    mine = metrics.target_mask(g.model_mask, np.arange(len(g.tokens)))[at]
    where = {int(q): i for i, q in enumerate(g.logit_positions())}
    ref = np.asarray(g.logits()[[where[int(q)] for q in at[mine]]])
    kl = {}
    for name, x, y in (("prefilled against forced", b[mine], a[mine]), ("prefilled against the golden", ref, a[mine]), ("forced against the golden", ref, b[mine])):
        k, top1 = metrics.compare(x, y)
        kl[name[:9] + name[-6:]] = k.mean()
        print(f"RES {text} {n} {name}: KL mean {k.mean():.4f}, first {k[0]:.4f}, max {k.max():.4f}, same top token {np.mean(top1):.3f}, n {len(k)}", flush=True)
    ttnn.synchronize_device(m)
    t0 = time.perf_counter()
    fill()
    u.force(ids[n - 1 : n + 2], n - 1)
    tok = u.token(u.step())
    first = (time.perf_counter() - t0) * 1e3
    print(f"RES SUMMARY {text} prompt {n}: prefill {min(times):.1f} ms (all {[round(t, 1) for t in times]}), with the first token {first:.1f} ms (token {tok}, by the logits {int(a[0].argmax())}); repeats {'differ' if bad else 'equal'}", flush=True)
    vf, vg, fg = kl.values()
    if not (np.isfinite(a).all() and vf <= 0.05 and vg <= fg + 0.01):
        bad.append("logits")
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    main([(t, int(n), int(k)) for t, n, k in (c.split(":") for c in a[0].split(","))], tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else (128, 512))
