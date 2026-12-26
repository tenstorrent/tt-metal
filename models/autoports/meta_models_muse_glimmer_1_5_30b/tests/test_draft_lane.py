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


def names():
    """word of the config registers -> its fields (cfg_defines.h: ADDR32 of the state registers, then those of the threads)"""
    import re
    from pathlib import Path
    f, out = (Path(DR.__file__).parents[4] / "tt_metal/hw/inc/internal/tt-1xx/blackhole/cfg_defines.h").read_text(), {}
    cut = f.index("// Registers for ALU")  # the threads' come first
    for m in re.finditer(r"#define (\w+)_ADDR32 (\d+)", f): out.setdefault((m.start() > cut, int(m[2])), []).append(m[1])
    return out


SEQ = [0]


def state(g):
    """[4 chips x cores, 3072] the registers of every core (kernels/draft/state.cpp)"""
    dr = g.spec_by_rows[8].drafter.block; cores = [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])]; SEQ[0] += 1
    base = dr.words()[:, dr.cores.index(dr.st[0]), 4 * 129].unique().tolist(); assert len(base) == 1 and base[0]
    out = ttnn.from_torch(torch.zeros(1, 1, len(cores), 3072, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=g.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(g.mesh))
    def kernel(cfg):
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(cores): rt[c[0]][c[1]] = [base[0], out.buffer_address(), i, 0x51A7E000 + SEQ[0]]
        return ttnn.KernelDescriptor(kernel_source=DR.KD + "state.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=D.crs(cores), compile_time_args=[], runtime_args=rt, config=cfg)
    cb = lambda i, n: ttnn.CBDescriptor(total_size=n, core_ranges=D.crs(cores), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=4096)])  # noqa: E731
    ks = [kernel(ttnn.ReaderConfigDescriptor()), kernel(ttnn.WriterConfigDescriptor()), kernel(ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=True))]
    ttnn.generic_op([dr.shared.sync, out], ttnn.ProgramDescriptor(kernels=ks, semaphores=[], cbs=[cb(0, 12288), cb(1, 4096)]))
    r = torch.cat([ttnn.to_torch(t)[0, 0] for t in ttnn.get_device_tensors(out)]).to(torch.int64) & 0xFFFFFFFF; ttnn.deallocate(out); return r


def registers(g, ids, text, b, c):
    """registers that differ after the same stage B of 8 rows in the right and in the wrong state: those it does not set itself"""
    lane, s = g.spec_by_rows[8], N; dr = lane.drafter; full = dr.block; name = names()
    right = lambda: next((i for i, (x, y) in enumerate(zip(begin(g, 8, text[s], s, b, False), text[s + 1 :])) if x != y), 7)  # noqa: E731
    snap = {"right": [], "wrong": []}
    for k in ("right", "wrong", "right", "wrong"):
        fill(g, ids[:300], c); r = [right()]
        if k == "wrong": lane.dec.run(); lane.sampler.run(lane.program); lane.accept.run(); dr.run(); r.append(right())
        snap[k].append(state(g)); r.append(right()); print(f"OUT   {k}: {r} drafts right (the last one after the registers were read)", flush=True)
    if os.environ.get("DUMP"): torch.save(snap, os.environ["DUMP"] + "/registers.pt")
    (a, a2), (w, w2) = snap["right"], snap["wrong"]; d = (a == a2) & (w == w2) & (a != w); roles = dict(stream=full.st, hub=D.HUBS, prep=DR.PREP, sdpa=full.sd, rope=[DR.ROPE])
    where = {(x, y): [r for r, cs in roles.items() if (x, y) in cs] for x in range(D.GRID[0]) for y in range(D.GRID[1])}; every = list(where)
    print(f"OUT   {int(d.any(0).sum())} words differ on some core; {int(((a != a2) | (w != w2)).any(0).sum())} are not reproducible", flush=True)
    for i in d.any(0).nonzero().flatten().tolist():
        on = d[:, i].nonzero().flatten().tolist(); role = {}
        for o in on: role[str(where[every[o % len(every)]])] = role.get(str(where[every[o % len(every)]]), 0) + 1
        what = f"config {i // 224} word {i % 224} {name.get((True, i % 224), name.get((False, i % 224)))}" if i < 672 else f"thread {(i - 672) // 68} word {(i - 672) % 68} {name.get((False, (i - 672) % 68))}" if i < 876 else f"word {i}"
        print(f"OUT     {what}: {len(on)} cores {role}, e.g. {every[on[0] % len(every)]}: {int(a[on[0], i]):#x} right, {int(w[on[0], i]):#x} wrong", flush=True)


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
    return text, hist, differ


def scrub(g, cores, lo=0, hi=None, seed=12345):
    """noise (seed 0: zeros) in the L1 the next program finds in its CBs"""
    room = g.spec_by_rows[8].drafter.block.room; hi = hi or room; rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores): rt[c[0]][c[1]] = [lo, hi, seed and seed + i]
    k = ttnn.KernelDescriptor(kernel_source=DR.KD + "scrub.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=D.crs(cores), compile_time_args=[], runtime_args=rt, config=ttnn.WriterConfigDescriptor())
    cb = ttnn.CBDescriptor(total_size=room, core_ranges=D.crs(cores), format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)])
    ttnn.generic_op([g.spec_by_rows[8].drafter.shared.sync] * 2, ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))


def probe(g, ids, text, b, c):
    """which program with live rows makes the next stage B of 8 rows wrong, and what then differs in its first half layer"""
    lane, s = g.spec_by_rows[8], N; dr = lane.drafter; full = dr.block
    half = DR.Draft(full.mesh, full.w, stages="B", layers=1, halves=1, **{k: getattr(full, k) for k in ("taps", "pos", "state", "table", "table_width", "kv", "record", "tokens", "embed_rows", "rows", "shared", "fidelity", "dtypes")})
    clean = lambda: fill(g, ids[:300], c)  # noqa: E731
    def reset():  # another number of layers counts differently: all counters from zero
        ttnn.synchronize_device(g.mesh); sh = full.shared; D.l1_sharded(g.mesh, sh.cores, torch.zeros(1, len(sh.cores), 1, 976 + 192 * sh.marks, dtype=torch.int32), ttnn.uint32, into=sh.sync)
        D.l1_sharded(g.mesh, [D.HUBS[0]], torch.zeros(1, 1, 1, 1024, dtype=torch.int32) - 1, ttnn.uint32, into=sh.sums)
    def right(R=8, s=N): return next((i for i, (x, y) in enumerate(zip(begin(g, R, text[s], s, b, False), text[s + 1 :])) if x != y), R - 1)
    dec, sam, acc, ab = lane.dec.run, lambda: lane.sampler.run(lane.program), lane.accept.run, dr.run
    steps = {"decode": [dec], "sampler": [sam], "accept": [acc], "A + B": [ab], "decode, sampler": [dec, sam], "decode, sampler, accept": [dec, sam, acc], "all": [dec, sam, acc, ab]}; broken = None
    for name, fs in steps.items():
        clean(); r0 = right(); [f() for f in fs]; r = right(); print(f"OUT   {name} with live rows: {r0} right before, {r} after", flush=True)
        if r < 7 and not broken:
            broken = fs; every = [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])]
            for what, f in (("again", lambda: None), ("zeros", lambda: scrub(g, every, seed=0)), ("noise", lambda: scrub(g, every)), ("16 rows", lambda: right(16)), ("a prefill", clean)): f(); print(f"OUT     then {what}: {right()} right", flush=True)
            for at in (5, 40, 300, 2000, 2100, 4000, 8100):
                clean(); right(8, at); [f() for f in fs]; print(f"OUT     with its rows at {at}: {right()} right", flush=True)
    if not broken: return
    roles = dict(stream=full.st, hub=D.HUBS, prep=DR.PREP, sdpa=full.sd, rope=[DR.ROPE]); snap = {}
    for k in ("right", "wrong"):
        clean(); right(); [f() for f in broken] if k == "wrong" else None; reset(); dr.block = half
        try: right()
        finally: dr.block = full
        snap[k] = {r: half.peek(cores, 0, DR.UNITS[r] * 512) for r, cores in roles.items()}; reset()
    for r, cores in roles.items():
        x, y = (snap[k][r].reshape(4, len(cores), DR.UNITS[r], -1) for k in ("right", "wrong")); d = (x != y).any(-1); units = d.any(0).any(0).nonzero().flatten().tolist(); runs = []
        for u in units:
            if runs and runs[-1][1] == u - 1: runs[-1][1] = u
            else: runs.append([u, u])
        print(f"OUT     {r}: units that differ {runs[:60]}; chips {d.any(1).any(1).tolist()}, cores {d.any(0).any(1).nonzero().flatten().tolist()}", flush=True)
    if os.environ.get("DUMP"): torch.save(snap, os.environ["DUMP"] + "/snap.pt")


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
                if MORE and R == 16: (registers if sys.argv[3] == "registers" else probe)(g, ids, text, b, SPARE); mean[8] = 0; break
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
