"""What the drafter does inside a served lane, after a real verify step: per lane of 16 and 8 rows, greedy cycles on one request; then the
context K, V the cycles stored against those that prefill stores for the same text, and the drafts of every cycle against those of stage B
alone on the same cache. Texts cannot show a fault here: wrong drafts only cost tokens per cycle. Exit code 1 unless all K, V agree and the
8-row lane commits at least 0.8 of what the 16-row one would have with 7 drafts. args: [prompt tokens] [cycles] [more: detail for a search]"""
import json, os, sys
from types import SimpleNamespace
W = os.path.expanduser("~/bringup-muse-opus56/work/"); os.environ["MUSE_SPECULATE"] = os.environ["MUSE_DRAFTER"] = "1"; os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, draft as DR, generator as G, kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh

N, CYCLES, MORE = int((sys.argv[1:] + ["9000"])[0]), int((sys.argv[2:] + ["16"])[0]), len(sys.argv) > 3
MASK = G.MASK_TOKEN


def fill(g, ids, blocks, start=0):
    return g.prefill([SimpleNamespace(tokens=np.array(ids), start=start, end=len(ids), blocks=np.array(blocks, np.int32), sample=True, params=(0.0, 1, 1.0), seed=0)], True)[0]


def cache(g, blocks, lo, hi):
    """[5 layers][k, v] -> [positions lo .. hi - 1, 8 heads, 128]"""
    p = torch.arange(lo, hi); q = torch.tensor(blocks)[p // 128] * 128 + p % 128; out = []
    for t in g.spec.drafter.full.kv:
        h = [[x[c][: max(blocks) + 1] for c in range(4)] for x in map(KV.read, t)]
        kv = [[KV.unpack(h[x][c]) for x in range(2)] for c in range(4)]
        out.append([torch.stack([kv[c][x][j].reshape(-1, 128)[q].float() for c in range(4) for x in range(2)], 1) for j in range(2)])
    return out


def compare(name, a, b):
    """largest over layers, k and v of the median relative error; the positions that are off"""
    e = torch.stack([torch.stack([(x - y).flatten(1).norm(dim=-1) / y.flatten(1).norm(dim=-1) for x, y in zip(u, v)]) for u, v in zip(a, b)])  # [layer, kv, position]
    bad = (e.amax((0, 1)) > 0.5).nonzero().flatten().tolist()
    print(f"OUT {name}: relative error by layer, k {[round(float(x), 3) for x in e[:, 0].median(-1)[0]]}, v {[round(float(x), 3) for x in e[:, 1].median(-1)[0]]}; {len(bad)} of {e.shape[-1]} positions off: {bad[:24]}", flush=True)
    return len(bad) / max(1, e.shape[-1])


def record(lane):
    ttnn.synchronize_device(lane.mesh); return ttnn.to_torch(ttnn.get_device_tensors(lane.accept.record)[0]).reshape(-1)[:64].numpy().copy()


def again(lane, rec, launch):
    """launch on the inputs of the cycle that left rec"""
    r = torch.zeros(1, 1, 1, 128, dtype=torch.int32); r[..., :64] = torch.from_numpy(rec.astype(np.int32)); r[..., 49 : 64] = MASK
    D.l1_sharded(lane.mesh, [G.SAMPLER_HUB], r, ttnn.uint32, into=lane.accept.record); launch(); return record(lane)[49 : 48 + lane.rows].tolist()


def begin(g, R, token, pos, blocks, traced):
    """the lane's start: loads the state of a cycle and drafts -> the first drafts"""
    lane = g.spec_by_rows[R]; table = np.zeros((R, 8192), np.int32); table[:, : len(blocks)] = blocks; g.spec = lane
    args = (np.full(R, token, np.int32), pos + np.arange(R, dtype=np.int32), np.zeros(R, np.int32), np.zeros(R, np.int32), table, [None] * R)
    if traced:
        g.spec_start(R, *args)
    else:  # start() without its trace
        kept, lane.trace, run_trace, ttnn.execute_trace = lane.trace, {"start": (None, None)}, ttnn.execute_trace, lambda *a, **k: lane.queue_start()
        try: lane.start(*args)
        finally: ttnn.execute_trace, lane.trace = run_trace, kept
    return record(lane)[49 : 48 + R].tolist()


def run(g, R, first, blocks, ids, traced):
    lane = g.spec_by_rows[R]; text, hist, differ = ids + [first], [], 0
    print(f"OUT {R} rows: first drafts {begin(g, R, first, N, blocks, traced)}", flush=True)
    for c in range(CYCLES):
        g.read_finish(g.spec_cycle()) if traced else lane.queue_cycle()
        rec = record(lane); n = int(rec[16]); text += rec[:n].tolist(); hist.append(n); assert rec[32] == len(text) - 1 and rec[48] == text[-1]
        drafts = rec[49 : 48 + R].tolist(); alone = again(lane, rec, lane.drafter.run_block); differ += drafts != alone
        if MORE and c < 3:
            print(f"OUT   cycle {c}: {n} tokens; drafts {drafts}; stage B alone {alone}", flush=True)
            for r in (24 - R, R):
                print(f"OUT     the {r}-row lane started there: {begin(g, r, text[-1], len(text) - 1, blocks, traced)}", flush=True)
            if c == 0:
                try8 = lambda name: print(f"OUT     8 rows {name}: {begin(g, 8, text[-1], len(text) - 1, blocks, traced)}", flush=True)  # noqa: E731,B023
                k = cache(g, blocks, 8960, 9088); n0 = len(text) - 1 - 8960
                print(f"OUT     largest |k|, |v| per layer before the anchor {[[round(float(x[:n0].norm(dim=-1).max()), 1) for x in l] for l in k]}, from it on {[[round(float(x[n0:].norm(dim=-1).max()), 1) for x in l] for l in k]}", flush=True)
                try8("again"); fill(g, ids[:300], SPARE); try8("after a prefill elsewhere"); scrub(g, [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])], seed=0); try8("after zeros")
                fill(g, text + [text[-1]] * (len(blocks) * 128 - len(text)), blocks); try8("after a prefill of the text and more tokens, here")
    return text, hist, differ


def scrub(g, cores, lo=0, hi=None, seed=12345):
    """noise (seed 0: zeros) in the L1 the next program finds in its CBs"""
    room = g.spec_by_rows[8].drafter.block.room; hi = hi or room; rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores): rt[c[0]][c[1]] = [lo, hi, seed and seed + i]
    k = ttnn.KernelDescriptor(kernel_source=DR.KD + "scrub.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=D.crs(cores), compile_time_args=[], runtime_args=rt, config=ttnn.WriterConfigDescriptor())
    cb = ttnn.CBDescriptor(total_size=room, core_ranges=D.crs(cores), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)])
    ttnn.generic_op([g.spec_by_rows[8].drafter.shared.sync] * 2, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))


def probe(g, ids, text, b, c):
    """what has to run before stage B of 8 rows for its drafts to be wrong"""
    s, d = N + 16, g.spec_by_rows[8].drafter.block; roles = dict(stream=d.st, hub=D.HUBS, prep=DR.PREP, sdpa=d.sd, rope=[DR.ROPE], owner=d.owners, walk=[DR.WALK]); every = [x for r in roles.values() for x in r]
    clean = lambda: fill(g, ids[:300], c)  # noqa: E731
    right = lambda R=8: next((i for i, (x, y) in enumerate(zip(begin(g, R, text[s], s, b, False), text[s + 1 :])) if x != y), R - 1)  # noqa: E731
    def after(name, *steps):
        clean(); [f() for f in steps]; r = [right(), right(16), right()]; clean(); r.append(right()); print(f"OUT   after {name}: 8 rows {r[0]} right, 16 rows {r[1]}, 8 rows again {r[2]}, after a prefill {r[3]}", flush=True); return r[0]
    def idle(R):
        lane = g.spec_by_rows[R]; lane.load([0] * R, [-1] * R); return lane
    dec = lambda R: lambda: idle(R).dec.run()  # noqa: E731
    after("a prefill"); after("decode 16", dec(16)); after("decode 8", dec(8))
    after("sampler 16", lambda: g.spec_by_rows[16].sampler.run(g.spec_by_rows[16].program)); after("decode 16, zeros", dec(16), lambda: scrub(g, every, seed=0)); after("zeros", lambda: scrub(g, every, seed=0))
    after("noise", lambda: scrub(g, every))
    for r, cores in roles.items():
        if after(f"noise in {r}", lambda: scrub(g, cores)) == 7: continue
        lo, hi = 0, d.room // 64 * 64
        while hi - lo > 64:  # the noise that matters
            mid = (lo + hi) // 128 * 64; clean(); scrub(g, cores, lo, mid)
            if right() < 7: hi = mid
            else:
                clean(); scrub(g, cores, mid, hi)
                if right() == 7: print("OUT     no single place"); break
                lo = mid
        print(f"OUT     {r}: bytes {lo} .. {hi} of the arena, units {lo / 512} .. {hi / 512}", flush=True)
    for r, cores in roles.items(): after(f"decode 16, zeros in {r}", dec(16), lambda: scrub(g, cores, seed=0))


if __name__ == "__main__":
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]][:N]; mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); nb = (N + 17 * CYCLES + 16) // 128 + 1; g.allocate_kv(-(-5 * nb // 8) * 8 + 8, 128, 8192)
        sets = [list(range(1 + i * nb, 1 + i * nb + nb)) for i in range(5)]; b, SPARE, mean = sets.pop(), sets.pop(0), {}  # every run in blocks no other run has filled
        g.warmup_prefill(False); g.warmup_decode(False)
        for traced in (False,) if MORE else (True,):
            if traced:
                g.warmup_prefill(True); g.warmup_decode(True)
            for R in (16, 8):
                a = sets.pop(); first = fill(g, ids, a); text, hist, differ = run(g, R, first, a, ids, traced); mean[R] = np.minimum(hist, 8).mean(); got = cache(g, a, N, len(text) - 1)
                if MORE:  # the last cycle's A + B once more, now after a program of the drafter
                    lane = g.spec_by_rows[R]; rec = record(lane); lo = len(text) - 1 - hist[-1]; again(lane, rec, lane.drafter.run); twice = cache(g, a, lo, len(text) - 1)
                fill(g, text, b)
                want = cache(g, b, N, len(text) - 1)
                print(f"OUT {R} rows, {'traced' if traced else 'untraced'}: tokens per cycle {hist}, {mean[R]:.2f} counting at most 8; cycles whose drafts differ from stage B's alone: {differ}", flush=True)
                off = compare(f"{R} rows, context the cycles stored", got, want); ok &= off < 0.1
                if MORE:
                    compare("  the whole window", cache(g, a, max(0, N - 2048), N), cache(g, b, max(0, N - 2048), N))
                    compare("  the last cycle's rows", [[x[lo - N :] for x in l] for l in got], [[x[lo - N :] for x in l] for l in want])
                    compare("  the same after a second launch of A + B", twice, [[x[lo - N :] for x in l] for l in want])
                    s = lambda t, c: D.read_sharded(t, c)[0].flatten().tolist(); lane = g.spec_by_rows[R]; dr = lane.drafter.full
                    print(f"OUT   pos {s(lane.dec.pos, lane.dec.cores)[:48]} state {s(lane.dec.state, [D.HUBS[1]])} starts {s(dr.starts, [D.HUBS[1]])} rings {dr.ring >> 10}, {lane.drafter.block.ring >> 10} of {dr.room >> 10}", flush=True)
                    if os.environ.get("DUMP"): torch.save(dict(taps=D.read_sharded(lane.dec.taps, lane.dec.st), rec=rec, text=text, hist=hist, got=got, want=want), f"{os.environ['DUMP']}/lane{R}{'t' if traced else 'u'}.pt")
        ok &= bool(mean[8] > 0.8 * mean[16])
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
