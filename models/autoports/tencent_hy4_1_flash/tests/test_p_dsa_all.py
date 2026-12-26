"""Prefill's sparse attention as the chain uses it: class Dsa, all stages, the block's base at 0x1000.

  python -m models.autoports.tencent_hy4_1_flash.tests.test_p_dsa_all layer,T,start,end,text ..          (tools/djob.sh; several cases, one after the other)
In: fp32 outputs of the first matmul; golden state of the tokens before `start`, large garbage elsewhere in the pool. Checks gate x
values against the golden and against fp64 math on the device's own choice, the choice against the golden's, and that a second run
over used memory (only the control block and the inputs are new, as in the chain) gives the same bits, and so do runs as a trace,
which are timed.
DSA_FRESH=N[,T]: then N traced runs, each over other garbage (p_fresh.py) in every DRAM place that the chunk has to write and in L1; the
output, the lists and the state must be the same bits every time. With T, every other run directly behind the chunk of T tokens in front.
DSA_EDGE=T:start:end,../..: sequences of chunks of the case's state (its end is the last of all), with and without the lists' shuffle left
empty for chunks that end by 2048. Every beginning of a sequence runs without a stop over the same garbage both ways: output of its last
chunk, lists and state must be the same bits, and the shuffles' counts must agree on every core. Then the time of the chunks in EDGE_TIME."""
import os, sys, threading, time, zlib
from types import SimpleNamespace
import numpy as np

from models.autoports.tencent_hy4_1_flash.tests.test_p_dsa import print, stalled


def front(m, A, mem):
    """-> (what a traced run of the chunk needs in front: its control block and its inputs from DRAM into L1, by a shuffle as in the chain)"""
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, shuffle as S

    B, pages = 0x1000, -(-A.d1["P_QRAW"] // 16384)
    im, tab = D.dram(m, mem[:, :, B // 4 : B // 4 + pages * 4096], 16384), D.dram(m, S.tables([[], [], [], []], [A.xy[q] for q in D.GRID]), 16384)
    return ("load", D.shuffle_program(A.st, tab, 1, 0, B + pages * 16384, [(im, pages, B)]), [tab, im, A.st.l1])


def fresh(m, A, layer, slot, pool, lat, key, table, output, runs, chunks, layers):
    """chunks: [(Dsa, load, start, end, chunk page, its block, which words of it belong to rows behind the end)], the tested one last; one in
    front of it runs in every other run. The rows behind the end get other garbage each time too: the chain may leave anything there"""
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tests.p_fresh import Same, garbage, get, put
    from models.autoports.tencent_hy4_1_flash.tt.prefill import dsa

    rng, blocks, tids, same = np.random.default_rng(1), lat.shape[1] // layers, [], Same()
    start, end = chunks[-1][2:4]
    n = end - start
    for a, load, *_ in chunks:
        ps = [load, *a.programs(layer)]
        for _, p, io in ps:  # a trace may only hold programs that are on the boards already
            ttnn.generic_op(io, p)
        ttnn.synchronize_device(m)
        tids.append(ttnn.begin_trace_capture(m, cq_id=0))
        for _, p, io in ps:
            ttnn.generic_op(io, p)
        ttnn.end_trace_capture(m, tids[-1], cq_id=0)
    lat, key = lat.reshape(4, -1, dsa.GROUP // 4), key.reshape(4, -1, dsa.KEYPAGE // 4)
    for run in range(runs):
        do = [0, 1][-1 - run % 2 :] if len(chunks) > 1 else [0]
        ttnn.synchronize_device(m)
        first = chunks[do[0]][2]
        own = blocks + table[slot, first // 256 : -(-end // 256)].astype(np.int64)
        a, k = lat.copy(), key.copy()  # what lies in front of the first chunk is golden, everything from there on garbage
        rows = (own[:, None] * 16 + np.arange(16)).reshape(-1)
        a[:, rows], k[:, own] = garbage(rng, (4, len(rows), a.shape[2])), garbage(rng, (4, len(own), k.shape[2]))
        part = garbage(rng, (4, layers * 16, dsa.PARTPAGE // 4))
        for t, v in zip(pool.pool, (a, k, part)):
            put(m, t, v)
        for x, *_ in chunks:
            for name in ("qa", "hw", "gate", "sel"):
                s = ttnn.get_device_tensors(x.t[name])[0].shape
                put(m, x.t[name], garbage(rng, (4, s[-2], s[-1])))
        l1 = A.st.read()
        l1[:, :, 1024:] = garbage(rng, l1[:, :, 1024:].shape)  # not the counters nobody resets
        A.st.fill(l1)
        for i in do:
            x, load, s, _, words, mem, free = chunks[i]
            put(m, load[2][1], np.where(free, garbage(rng, mem.shape), mem))
            put(m, x.t["chunk"], words)
            x.inputs(s)
            ttnn.execute_trace(m, tids[i], cq_id=0, blocking=False)  # behind each other without waiting, as in the chain
        ttnn.synchronize_device(m)
        now, was = [get(t) for t in pool.pool[:3]], (a, k, part)
        mine = blocks + table[slot, start // 256 : -(-end // 256)].astype(np.int64)
        places = ((mine[:, None] * 16 + np.arange(16)).reshape(-1), mine, np.array([16 + slot]))
        sel = get(A.t["sel"]).reshape(4, A.T, -1)[:, :n]
        ids, count = sel.view(np.uint16).copy(), sel[:, :, 0].astype(np.int64)
        ids[np.arange(ids.shape[2])[None, None] >= 2 + count[..., None]] = 0  # nobody reads what lies behind a list
        way = "" if len(do) == 1 else ", behind the chunk in front"  # that one's state is the device's, not the golden's: other bits
        out = output(A.st.read(), True)
        behind = out[n:]  # the experts take these rows as tokens: which experts they go to changes how the real tokens' work is cut
        if behind.any():
            same.bad.setdefault("not zero behind the end", []).append((run, int((behind != 0).sum()), []))
        off = [same.add("output" + way, out.view(np.uint32)), same.add("lists" + way, ids)]
        off += [same.add(what + way, x[:, q], y[:, q]) for what, x, y, q in zip(("latents", "group keys", "unfinished group"), now, was, places)]
        rest = [np.setdiff1d(np.arange(x.shape[1]), q) for x, q in zip(now, (rows, own, [16 + slot]))]
        stray = [int((x[:, q] != y[:, q]).sum()) for x, y, q in zip(now, was, rest)]
        print(f"RES fresh, run {run}{way}: words that differ from this way's first run: output, lists, latents, keys, unfinished group {off}; written outside of the chunks' blocks {stray}", flush=True)
        if any(stray):
            same.bad.setdefault("outside", []).append((run, sum(stray), []))
    for way in ("", ", behind the chunk in front"):
        if "latents" + way in same.wrote:  # garbage differs from what belongs there, so a word that no run changed was not written. A page: 16 tokens
            miss = int((~same.wrote["latents" + way][:, : (end - start) // 16]).sum())
            if miss:
                same.bad.setdefault("latents not written" + way, []).append((0, miss, []))
    for t in tids:
        ttnn.release_trace(m, t)
    return same.report("fresh")


def edge(m, ck, A, layer, slot, pool, lat, key, output, entry, plans):
    """entry(Dsa, start, end, load) as `fresh` takes it"""
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tests.p_fresh import garbage, get, put
    from models.autoports.tencent_hy4_1_flash.tt.prefill import dsa

    sizes, bad = {A.T: A}, []
    waste = garbage(np.random.default_rng(9), (4, 110, A.st.size // 4))
    times = [tuple(map(int, v.split(":"))) for v in os.environ.get("EDGE_TIME", "").split(",") if v]
    want = sorted({c for plan in [*plans, times] for c in plan})
    for T in sorted({c[0] for c in want} - {A.T}):
        sizes[T] = dsa.Dsa(m, ck, T, A.st.l1, 0x1000, [layer], pool, A.t["chunk"], fixed=A.fix)
        assert sizes[T].end <= A.st.size
    chunks, load, tids = {}, {}, {}
    for T, start, end in want:
        chunks[T, start, end] = c = entry(sizes[T], start, end, load.get(T))
        load[T] = c[1]
    for T, F in sizes.items():
        if T not in load:
            continue
        ps, c = [load[T], *F.programs(layer)], next(v for k, v in chunks.items() if k[0] == T)
        put(m, load[T][2][1], c[5])
        put(m, F.t["chunk"], c[4])
        F.inputs(*c[2:4])
        for _, p, io in ps:
            ttnn.generic_op(io, p)
        ttnn.synchronize_device(m)
        tids[T] = ttnn.begin_trace_capture(m, cq_id=0)
        for _, p, io in ps:
            ttnn.generic_op(io, p)
        ttnn.end_trace_capture(m, tids[T], cq_id=0)
    full = {T: F.lists for T, F in sizes.items()}

    def empty(on):
        for T, F in sizes.items():
            F.lists, F.sent = full[T] if on else {k: full[T][True] for k in (True, False)}, None  # None: the next chunk writes its table

    def go(c):
        F, ld, start, end, words, mem, _ = chunks[c]
        put(m, ld[2][1], mem)
        put(m, F.t["chunk"], words)
        F.inputs(start, end)
        ttnn.execute_trace(m, tids[c[0]], cq_id=0, blocking=False)

    def run(seed, plan):
        rng = np.random.default_rng(seed)
        ttnn.synchronize_device(m)
        for t, v in zip(pool.pool, (lat, key)):
            put(m, t, v.reshape(4, -1, v.shape[-1]))
        put(m, pool.pool[2], garbage(rng, get(pool.pool[2]).shape))
        for F in sizes.values():
            for name in ("qa", "hw", "gate", "sel"):
                s = ttnn.get_device_tensors(F.t[name])[0].shape
                put(m, F.t[name], garbage(rng, (4, s[-2], s[-1])))
        l1 = waste ^ garbage(rng, (4, 110, 1))
        l1[:, :, :1024] = A.st.read()[:, :, :1024]  # the counters go on
        A.st.fill(l1)
        for c in plan:
            go(c)
        ttnn.synchronize_device(m)
        l1 = A.st.read()
        f = l1[:, :, :16]  # p_s.hpp: arrivals counted, expected; chips ready, expected
        F, n = chunks[plan[-1]][0], plan[-1][2] - plan[-1][1]
        sel = get(F.t["sel"]).reshape(4, F.T, -1)[:, :n]
        ids, count = sel.view(np.uint16).copy(), sel[:, :, 0].astype(np.int64)
        ids[np.arange(ids.shape[2])[None, None] >= 2 + count[..., None]] = 0
        return dict(output=output(l1, True, F).view(np.uint32), lists=ids, **dict(zip(("latents", "group keys", "unfinished group"), map(get, pool.pool[:3])))), int((f[:, :, 0] != f[:, :, 4]).sum() + (f[:, :, 8] != f[:, :, 12]).sum())

    for i, plan in enumerate(plans):
        for k in range(1, len(plan) + 1):
            empty(False)
            a, x = run([i, k], plan[:k])
            empty(True)
            b, y = run([i, k], plan[:k])
            off, sent = {q: int((a[q] != b[q]).sum()) for q in a}, sizes[plan[k - 1][0]].sent
            fine = not any(off.values()) and x == y == 0 and np.isfinite(b["output"].view(np.float32)).all()
            bad += [] if fine else [f"{i}:{k}"]
            print(f"RES edge {i}, first {k} chunks, last {plan[k - 1]}, lists {'sent' if sent else 'not sent'}: words that differ {list(off.values())}; counts that disagree {x} {y}", flush=True)
    for c in times:
        took = []
        for on in (False, True, False, True):
            empty(on)
            go(c)
            for reps in (2, 100):
                ttnn.synchronize_device(m)
                t0 = time.perf_counter()
                for _ in range(reps):
                    ttnn.execute_trace(m, tids[c[0]], cq_id=0, blocking=False)
                ttnn.synchronize_device(m)
            took.append((time.perf_counter() - t0) / 100 * 1e6)
        print(f"RES edge, us per layer with its load, chunk {c}: lists sent, not needed, again: {' '.join(f'{v:.0f}' for v in took)}", flush=True)
    for t in tids.values():
        ttnn.release_trace(m, t)
    return bad


def case(m, fixed, layer, T, start, end, text):
    import torch, ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
    from models.autoports.tencent_hy4_1_flash.tt.decode.program import bf16, key_pages
    from models.autoports.tencent_hy4_1_flash.tt.prefill import device as D, dsa, plan as PL, shuffle as S
    from models.autoports.tencent_hy4_1_flash.tt.weights import image as I

    torch.set_num_threads(8)
    assert start % 256 == 0 and 0 < end - start <= T
    ck, g, n, R, rng = Checkpoint(), Golden(text), end - start, T // 32, np.random.default_rng(0)
    w = lambda k: ck.raw(f"model.layers.{layer}.self_attn.{k}").float()
    gold = lambda k, a=start, b=end: g.stage(layer, k)[a:b].float().numpy()
    c_ = "compressed_indexer."
    junk = lambda *s: (rng.standard_normal(s) * 1e3).astype(np.float32)

    def outputs(T, start, end):
        """of the first matmul, fp32"""
        x, n = g.stage(layer, "attn_in")[start:end].float(), end - start
        kv = torch.cat([x @ w(k).T for k in ("kv_a_proj_with_mqa.weight", c_ + "token_key_projection.weight", c_ + "head_weight_projection.weight")] + [torch.zeros(n, 16)], 1).numpy()
        return {"gate": np.concatenate([(x @ w("linear_gate.weight").T).numpy(), junk(T - n, 8192)]), "q_a": np.concatenate([(x @ w("q_a_proj.weight").T).numpy(), junk(T - n, 1024)]), "kv_a": np.concatenate([kv, junk(T - n, 736)])}

    P, _ = PL.plan(layer, ["gate", "q_a", "kv_a"], 6, I.offsets(layer))
    # decode's pool: two layers, the tested one second; blocks at random places
    blocks, layers, slot, nb = 24, 2, 3, -(-end // 256)
    table = np.zeros((16, 4096), np.uint16)
    table[slot, :nb] = 1 + rng.permutation(blocks - 1)[:nb]
    at = blocks + table[slot, : start // 256].astype(int)
    big = 0x7E007E00
    lat, key = np.full((4, layers * blocks, 16, dsa.GROUP // 4), big, np.uint32), np.full((4, layers * blocks, dsa.KEYPAGE // 4), 0x7F7F7F7F, np.uint32)
    if start:
        rows = np.concatenate([bf16(gold("latent", 0, start)), bf16(gold("k_rot", 0, start))], 1).reshape(-1, 16, 4, 4, 36, 16)
        gk = gold("index_group_keys", 0, start // 4).reshape(-1, 16, 4, 128)
        for c in range(4):
            lat[c, at] = np.ascontiguousarray(rows[:, :, c].transpose(0, 1, 3, 2, 4)).reshape(len(at), 16, -1).view(np.uint32)
            key[c, at] = np.ascontiguousarray(key_pages(gk[:, :, c])).view(np.uint32)
    st = D.Stage(m, 0x114000)
    st.write(np.full((4, 110, st.size // 4), big, np.uint32))
    same = lambda v, page: dsa.same(m, v, page)
    page = same(dsa.chunk_page(start, end, slot), 4096)
    pool = SimpleNamespace(pool=[D.dram(m, lat, dsa.GROUP), D.dram(m, key, dsa.KEYPAGE), same(np.full((layers * 16, dsa.PARTPAGE // 4), big, np.uint32), dsa.PARTPAGE), same(table, dsa.PTPAGE)],
                           pool_stride=(blocks * 2 * dsa.GROUP, blocks // 8 * dsa.KEYPAGE), dsa=[None, layer])  # fmt: skip
    A = dsa.Dsa(m, ck, T, st.l1, 0x1000, [layer], pool, page, fixed=fixed.setdefault(layer, None) or dsa.Fixed(m, ck, [layer], stop=None))
    fixed[layer] = A.fix
    A.st = st  # its own one knows the place, not the size
    assert A.end <= st.size
    per, B = A.d1["PD_PER"], 0x1000

    def block(A, start, end):
        """what lies in L1 when the attention of the chunk starts"""
        per, cols = A.d1["PD_PER"], A.d1["PD_COLS"]
        mem = np.full((4, 110, st.size // 4), big, np.uint32)
        mem[:, :, :1024] = 0
        mem[:, :, B // 4 :][:, :, :1024] = A.control(P)
        tl = {k: dsa.tiles(v) for k, v in outputs(A.T, start, end).items()}
        for i, (cx, y) in enumerate(D.GRID):
            for r in range(cx * per, min(A.R, cx * per + per)):
                for j, (seg, hf) in enumerate(P[y][1]):
                    o = (B + A.d1["P_IN"] + ((r - cx * per) * cols + j) * 4096) // 4
                    for ch in range(4):
                        mem[ch, i, o : o + 1024] = tl[seg][r, hf // 32 + (64 * ch if seg == "gate" else 0)].view(np.uint32)
        return mem

    mem = block(A, start, end)
    A.inputs(start)
    progs, outs = A.programs(layer), []

    def output(got, every=False, F=A):  # every: the rows behind the end too
        v, per = np.zeros((F.T, 32, 256), np.float32), F.d1["PD_PER"]
        for r in range(F.R):
            for h in range(32):
                o = (F.home + r % per * 8 * 2048) // 4
                u = np.ascontiguousarray(got[h // 8, h % 8 * 11 + r // per, o : o + 4096]).view(np.uint16)
                v[r * 32 : r * 32 + 32, h] = (u.astype(np.uint32) << 16).view(np.float32).reshape(8, 2, 2, 16, 16).transpose(1, 3, 0, 2, 4).reshape(32, 256)
        return v if every else v[:n]

    for run in range(2):
        st.fill(mem)
        for name, p, io in progs:
            ttnn.generic_op(io, p)
            ttnn.synchronize_device(m)
            print("RES run", run, name)
        got = st.read()
        outs.append(output(got))
        # the next run finds everything as this one left it, but for what the chain brings: control block and inputs
        new = got.copy()
        new[:, :, B // 4 : (B + A.d1["P_QRAW"]) // 4] = mem[:, :, B // 4 : (B + A.d1["P_QRAW"]) // 4]
        mem = new
    # as a trace: control block and inputs from DRAM by the shuffle in front, as in the chain
    load = front(m, A, mem)
    ttnn.generic_op(load[2], load[1])  # a trace may only hold programs that are on the boards already
    def timed(ps):
        tid = ttnn.begin_trace_capture(m, cq_id=0)
        for _, p, io in ps:
            ttnn.generic_op(io, p)
        ttnn.end_trace_capture(m, tid, cq_id=0)
        for reps in (2, 50):  # the first ones warm up
            ttnn.synchronize_device(m)
            t0 = time.perf_counter()
            for _ in range(reps):
                ttnn.execute_trace(m, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(m)
        ttnn.release_trace(m, tid)
        return (time.perf_counter() - t0) / 50 * 1e6

    # the first k programs, for every k: what each adds; the last trace holds all of them
    at = [timed([load, *progs[:k]]) for k in range(len(progs) + 1)]
    took, by = dict(load=at[0], all=at[-1]), {}
    for (name, *_), a, b in zip(progs, at, at[1:]):
        by.setdefault(name, []).append(b - a)
    print("RES us per program, all passes:", ", ".join(f"{k} {sum(v):.0f}" + (f" ({' '.join(f'{x:.0f}' for x in v)})" if len(v) > 1 else "") for k, v in by.items()))
    outs.append(output(st.read()))
    print(f"RES as a trace: {took['all'] - took['load']:.0f} us per layer (50 runs, without the load of {took['load']:.0f} us)")
    sel = np.stack([ttnn.to_torch(q).numpy().reshape(T, -1) for q in ttnn.get_device_tensors(A.t["sel"])]).astype(np.int64).astype(np.uint32)
    stale = []

    def entry(F, start, end, load=None):
        a, b = block(F, start, end), block(F, start, end)  # the rows behind the end are random
        k = -(-F.d1["P_QRAW"] // 16384) * 4096
        page = np.repeat(dsa.chunk_page(start, end, slot).reshape(1, -1), 4, 0)
        return F, load or front(m, F, a), start, end, page, a[:, :, B // 4 : B // 4 + k], (a != b)[:, :, B // 4 : B // 4 + k]

    if "DSA_FRESH" in os.environ:
        runs, *before = map(int, os.environ["DSA_FRESH"].split(","))
        chunks = [entry(A, start, end, load)]
        for t in [t for t in before if start >= t]:
            F = dsa.Dsa(m, ck, t, st.l1, 0x1000, [layer], pool, page, fixed=A.fix)
            assert F.end <= st.size
            chunks.insert(0, entry(F, start - t, start))
        stale = fresh(m, A, layer, slot, pool, lat, key, table, output, runs, chunks, layers)
    if "DSA_EDGE" in os.environ:
        plans = [[tuple(map(int, c.split(":"))) for c in p.split(",")] for p in os.environ["DSA_EDGE"].split("/")]
        assert max(c[2] for p in plans for c in p) <= end and max(c[1] for p in plans for c in p) <= start
        stale += ["edge " + w for w in edge(m, ck, A, layer, slot, pool, lat, key, output, entry, plans)]
    out, own, G = outs[0], np.arange(start, end) // 4, (end + 3) // 4
    pick, gs = np.zeros((n, G), bool), gold("index_selected").astype(np.int64)
    for q in range(n):
        if own[q] <= 511:
            pick[q] = np.arange(G) < own[q]
            continue
        for c in range(4):
            ids = np.ascontiguousarray(sel[c, q, 1:]).view(np.uint16)[: int(sel[c, q, 0])].astype(int) * 4 + c
            pick[q, ids[ids < G]] = True
    count = pick.sum(1)
    if os.environ.get("DSA_PICKS"):  # against decode's choice, saved by test_dsa.py
        np.savez(f"{os.environ['DSA_PICKS']}/prefill_{layer}_{start}.npz", pick=pick, start=start)
    print(f"RES checksums, to compare commits: output {zlib.crc32(np.ascontiguousarray(out).tobytes()):08x}, chosen groups {zlib.crc32(np.packbits(pick).tobytes()):08x}")
    off = [511 - int(pick[q, gs[q][gs[q] >= 0]].sum()) for q in range(n) if own[q] > 511]
    pick[np.arange(n), own] = True
    # fp64 on the device's choice, from the golden's queries and latents
    dbl = lambda k: w(k).double()
    q = (torch.from_numpy(gold("q_a_norm")).double() @ dbl("q_b_proj.weight").T).view(n, 32, 256)
    a = torch.arange(start, end).double()[:, None] * 1e7 ** (-torch.arange(0, 64, 2).double() / 64)
    e, o, C, Sn = q[..., 192::2], q[..., 193::2], a.cos()[:, None], a.sin()[:, None]
    qr = torch.stack([e * C - o * Sn, o * C + e * Sn], -1).flatten(2)
    kv = (torch.from_numpy(gold("latent", 0)).double() @ dbl("kv_b_proj.weight").T).view(end, 32, 448)
    s = torch.einsum("qhd,thd->hqt", q[..., :192], kv[..., :192]) + torch.einsum("qhd,td->hqt", qr, torch.from_numpy(gold("k_rot", 0)).double())
    mask = torch.from_numpy(np.repeat(pick, 4, 1)[:, :end]) & (torch.arange(end)[None] <= torch.arange(start, end)[:, None])
    E = torch.exp(s / 16) * mask[None]
    V = torch.einsum("hqt,thd->qhd", E, kv[..., 192:]) / (torch.exp(dbl("learnable_sink_param").reshape(32))[:, None] + E.sum(-1)).T[..., None]
    gate = gold("attn_gate").reshape(n, 32, 256)
    want, golden = V.numpy() * gate, gold("attn_heads").reshape(n, 32, 256).astype(np.float64) * gate
    rel = lambda a, b, ax: np.sqrt(((a - b) ** 2).sum(ax) / (b**2).sum(ax))
    f = lambda v: f"median {np.median(v):.1e} max {v.max():.1e}"
    et, eg = rel(out, want, (1, 2)), rel(out, golden, (1, 2))
    print("RES values that are not finite:", int((~np.isfinite(out)).sum()))
    print(f"RES per token against fp64 on the device's choice: {f(et)}; per token and head {f(rel(out, want, 2))}; against the golden {f(eg)}")
    if off:
        print(f"RES choice against the golden's: {np.mean(off):.2f} of 511 groups differ, at most {max(off)} ({len(off)} tokens)")
    same_ = [bool((outs[0].view(np.uint32) == v.view(np.uint32)).all()) for v in outs[1:]]
    same_bits = all(same_)
    print("RES second run and the last of the traced runs give the same bits:", *same_)
    fails = ["values"] * (not (np.isfinite(out).all() and et.max() < 1.5e-2)) + ["count"] * bool((count != np.minimum(own, 511)).any()) + ["repeat"] * (not same_bits) + ["fresh: " + w for w in stale]
    print("RES", "FAIL" if fails else "PASS", fails)
    st.free()
    return bool(fails)


def main(cases):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh

    bad, fixed = [], {}
    with mesh("FABRIC_1D_RING", trace=60_000_000) as m:
        for a in cases:
            guard = threading.Timer(280 if "DSA_EDGE" in os.environ else 200 if "DSA_FRESH" in os.environ else 110, stalled)
            guard.daemon = True
            guard.start()
            print("RES case", a)
            v = a.split(",")
            bad += [a] * case(m, fixed, *map(int, v[:4]), v[4])
            guard.cancel()
    print("RES ALL", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(sys.argv[1:])
