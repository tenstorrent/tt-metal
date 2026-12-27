"""What the drafter does inside a served lane, after real verify steps: per lane of 16 and 8 rows, greedy cycles on one request; then the
context K, V the cycles stored against those that prefill stores for the same text, and the drafts of every cycle against those of stage B
alone. Texts cannot show a fault here: wrong drafts only cost tokens per cycle. Then stage B of 8 rows alone from one position, after a
prefill and again after one decode step with live rows: what decode leaves in the cores must not reach it (kernels/draft/clear_rows.hpp).
Decode and prefill round differently, and at some positions the model makes 1 % at layer 20 into 100 % at layer 40, the same for both against
fp32 (DESIGN.md, K, V of decode and prefill). So a position is wrong if its context is off by more than 0.1 + twice what the model's own K, V are
there, in the layers behind the taps; none may be. The prompt of 8180 tokens takes the cycles across 8192.
Exit code 1 unless all K, V agree, those of both lanes bit for bit, the 8-row lane commits at least 0.8 of what the 16-row one would have with
7 drafts, the drafts after the decode step are those before it and the keys' rows 8-31 are zeros. args: [prompt tokens] [cycles]"""
import json, os, sys
from types import SimpleNamespace
W = os.path.expanduser("~/bringup-muse-opus56/work/"); os.environ["MUSE_SPECULATE"] = os.environ["MUSE_DRAFTER"] = "1"; os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import decode as D, draft as DR, generator as G, kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.prefill import TAP_LAYERS

N, CYCLES = int((sys.argv[1:] + ["8180"])[0]), int((sys.argv[2:] + ["16"])[0])
MASK = G.MASK_TOKEN


def fill(g, ids, blocks, start=0):
    return g.prefill([SimpleNamespace(tokens=np.array(ids), start=start, end=len(ids), blocks=np.array(blocks, np.int32), sample=True, params=(0.0, 1, 1.0), seed=0)], True)[0]


def cache(layers, blocks, lo, hi):
    """[layer][k, v] -> [positions lo .. hi - 1, heads, 128]"""
    p = torch.arange(lo, hi); q = torch.tensor(blocks)[p // 128] * 128 + p % 128; out = []
    for t in layers:
        heads = [KV.unpack(chip[: max(blocks) + 1]) for x in t for chip in KV.read(x)]
        out.append([torch.stack([h[j].reshape(-1, 128)[q].float() for h in heads], 1) for j in range(2)])
    return out


def compare(name, a, b):
    """[position]: the largest relative error over layers, k and v"""
    e = torch.stack([torch.stack([(x - y).flatten(1).norm(dim=-1) / y.flatten(1).norm(dim=-1) for x, y in zip(u, v)]) for u, v in zip(a, b)])  # [layer, kv, position]
    print(f"OUT {name}: relative error by layer, k {[round(float(x), 3) for x in e[:, 0].median(-1)[0]]}, v {[round(float(x), 3) for x in e[:, 1].median(-1)[0]]}", flush=True)
    return e.amax((0, 1))


def record(lane):
    ttnn.synchronize_device(lane.mesh); return ttnn.to_torch(ttnn.get_device_tensors(lane.accept.record)[0]).reshape(-1)[: 4 * lane.dec.places].numpy().copy()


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


def run(g, R, first, blocks, ids):
    lane = g.spec_by_rows[R]; text, hist, differ = ids + [first], [], 0; begin(g, R, first, N, blocks, True)
    for _ in range(CYCLES):
        g.read_finish(g.spec_cycle()); rec = record(lane); n = int(rec[16]); text += rec[:n].tolist(); hist.append(n); assert rec[32] == len(text) - 1 and rec[48] == text[-1]
        drafts = rec[49 : 48 + R].tolist(); differ += drafts != again(lane, rec, lane.drafter.run_block)
    return text, hist, differ


def low_rows(lane):
    """nonzero values in rows 8-31 of the last layer's keys on the prep cores"""
    k = lane.drafter.block.peek(DR.PREP, 256, 4 * 2048).contiguous().view(torch.int16).reshape(4, len(DR.PREP), 4, 4, 16, 16); return int((k[..., 2:, :, :] != 0).sum() + (k[..., :2, 8:, :] != 0).sum())


if __name__ == "__main__":
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]][:N]; mesh = open_mesh(); ok = True
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); nb = (N + 17 * CYCLES + 16) // 128 + 1; g.allocate_kv(-(-4 * nb // 8) * 8 + 8, 128, 8192)
        sets = [list(range(1 + i * nb, 1 + i * nb + nb)) for i in range(4)]; b, spare, mean = sets.pop(), sets.pop(), {}  # every run in blocks no other run has filled
        for traced in (False, True): g.warmup_prefill(traced); g.warmup_decode(traced)
        both, stored = (g.spec.drafter.full.kv, [[g.kv[l + 1]] for l in TAP_LAYERS]), {}  # the second: K, V the model itself makes of what the drafter's context is made of
        for R in (16, 8):
            a = sets.pop(); first = fill(g, ids, a); text, hist, differ = run(g, R, first, a, ids); mean[R] = np.minimum(hist, 8).mean(); end = len(text) - 1
            stored[R], model = (cache(x, a, N, end) for x in both)
            print(f"OUT {R} rows: tokens per cycle {hist}, {mean[R]:.2f} counting at most 8; cycles whose drafts differ from stage B's alone: {differ}", flush=True)
            fill(g, text, b); e, m = (compare(f"{R} rows, {n} the cycles stored", x, cache(y, b, N, end)) for n, x, y in zip(("context", "the model's own K, V"), (stored[R], model), both))
            top, wrong = (e - 2 * m).argsort(descending=True)[:4].tolist() + e.argsort(descending=True)[:4].tolist(), (N + (e > 0.1 + 2 * m).nonzero().flatten()).tolist()
            print(f"OUT {R} rows: {len(wrong)} of {len(e)} positions from {N} on are wrong {wrong[:24]}; {int((m < 0.1).sum())} have own errors under 0.1; nearest to wrong, then largest, context (own): " + ", ".join(f"{N + i}: {e[i]:.2f} ({m[i]:.2f})" for i in top), flush=True)
            ok &= not wrong and not differ and bool((m < 0.1).float().mean() > 0.5)
        same = all(torch.equal(x[: len(y)], y[: len(x)]) for u, v in zip(*stored.values()) for x, y in zip(u, v)); print(f"OUT the lanes stored the same context: {same}", flush=True); ok &= same
        lane = g.spec_by_rows[8]; fill(g, ids[:300], spare); before = begin(g, 8, text[N], N, b, False); lane.dec.run(); after = begin(g, 8, text[N], N, b, False); low = low_rows(lane)
        right = next((i for i, (x, y) in enumerate(zip(after, text[N + 1 :])) if x != y), 7)
        print(f"OUT 8 rows from {N}: drafts after a prefill {before}, after a decode step {after} ({right} right); {low} values in the keys' rows 8-31", flush=True)
        ok &= bool(mean[8] > 0.8 * mean[16]) and before == after and not low
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
