"""One request alone in the 16-row lane, or in each of the 8 groups of the 32-row lane, blocks of its own: the same 40 cycles again and again, in turn
from two first tokens: each run finds the other text's K, V in its blocks, not its own, so a row nobody stores shows too. Drafts,
anchors and positions must be the same every time and in every group, so must the drafter's stored K, V after the run, and the committed tokens the
plain text (one row, one token per step, KV of its own). A drafter that races shows in about one launch of a thousand, and only here: a text stays right
with any drafts. args: [runs=250] [rows=16]"""
import hashlib, json, os, sys
import torch
from collections import Counter
from types import SimpleNamespace as NS
RUNS, R = map(int, (sys.argv[1:] + ["250", "16"][len(sys.argv) - 1 :])[:2]); sys.argv[1:] = []; os.environ["MUSE_SPEC_LANES"] = str(R)
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft_lane import W, G, cache, close_mesh, fill, np, open_mesh, record, ttnn
C, P, SIZE = 40, 2100, 16 if R == 16 else 4; Q = np.arange(0, R, SIZE)  # the groups' leaders


def run(g, first, table):
    tok = np.zeros(R, np.int32); tok[Q] = first; row = np.arange(R, dtype=np.int32)
    g.spec_start(R, tok, P + row % SIZE, row // SIZE * SIZE, np.zeros(R, np.int32), table, [None] * R); cycles, text = [], [first]
    for i in range(C + 1):
        r = record(g.spec)  # draws, committed, positions, tokens: R words each
        if any((f[Q[:1, None] + np.arange(SIZE)] != f[Q[:, None] + np.arange(SIZE)]).any() for f in (r[2 * R : 3 * R], r[3 * R : 4 * R])):
            print(f"OUT cycle {i}: groups differ {r[3 * R : 4 * R].reshape(-1, SIZE).tolist()}", flush=True); cycles.append("groups differ"); break
        if i:
            text += r[: int(r[R])].tolist()
        assert int(r[2 * R]) == P + len(text) - 1 and int(r[3 * R]) == text[-1], (i, r.tolist())
        cycles.append([int(r[2 * R]), r[3 * R : 3 * R + SIZE].tolist()])
        if i < C:
            g.read_finish(g.spec_cycle())
    return cycles, text


def stored(g, table, end):
    """digests of the K, V that every group's cycles stored, P to end, and of the whole cache: past a run's end stands what the run before left"""
    at = P // 128; blocks = table[:, at : end // 128 + 1]; x = torch.stack([x for u in cache(g.spec.drafter.full.kv, blocks.reshape(-1).tolist(), 0, 128 * blocks.size) for x in u])
    own = {hashlib.sha256(y[:, P - 128 * at : end - 128 * at].contiguous().numpy().tobytes()).hexdigest()[:12] for y in x.unflatten(1, (len(table), -1)).unbind(1)}; h = hashlib.sha256()
    for t in (s for pair in g.spec.drafter.full.kv for t in pair for s in ttnn.get_device_tensors(t)):
        h.update(ttnn.to_torch(t, dtype=torch.float32).contiguous().numpy().tobytes())
    return "groups differ" if len(own) > 1 else own.pop(), h.hexdigest()[:12]


if __name__ == "__main__":
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]; mesh = open_mesh(); ok = False
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); need, n = (P + SIZE * C) // 128 + 2, len(Q) + 1; g.allocate_kv(n * need + 16, 128, 8192)
        for t in (False, True): g.warmup_prefill(t); g.warmup_decode(t)
        table = np.zeros((n, 8192), np.int32); table[:, :need] = 1 + np.random.default_rng(0).permutation(n * need).reshape(n, need)  # the last one's: the plain text
        firsts = {fill(g, ids[:P], t[:need].tolist()) for t in table}; assert len(firsts) == 1; first = firsts.pop()
        plain = [[first], [next(i for i in ids[P:] if i != first)]]
        for x in plain:
            while len(x) < SIZE * C + 2:
                s = NS(batch=1, inputs=([x[-1]], [P + len(x) - 1]), table=table[-1:], dirty=True, sampling=NS(temperature=[0.0], top_k=[1], top_p=[1.0], seed=[0]), device_sampling=True)
                x.append(int(g.read_finish(g.decode(s))[0]))
        seen, wrong, kv = [], 0, []
        for i in range(RUNS):
            x = plain[i % 2]; cycles, text = run(g, x[0], np.repeat(table[:-1], SIZE, 0)); seen.append(cycles); kv.append(stored(g, table[:-1], P + len(text) - 1)); wrong += text != x[: len(text)]
            if i % 50 == 49:
                print(f"OUT {i + 1} runs: {len({json.dumps(c) for c in seen})} kinds, {len({k for k, _ in kv})} of their K, V, {len(set(kv[1:]))} of the whole cache from run 1 on, {wrong} texts unlike the plain one", flush=True)
        common = lambda x: [Counter(x[k::2]).most_common(1)[0][0] for k in range(2)]; odd = 0  # noqa: E731  of each text
        keys, wholes, usuals = common([k for k, _ in kv]), common([k for _, k in kv]), [json.loads(c) for c in common([json.dumps(c) for c in seen])]
        for i, c in enumerate(seen):
            usual, key = usuals[i % 2], keys[i % 2]; at = next((k for k in range(C + 1) if k >= min(len(c), len(usual)) or c[k] != usual[k]), None)
            same = kv[i][0] == key and (kv[i][1] == wholes[i % 2] or not i)  # nothing stood past the end of run 0
            if at is not None or not same:
                odd += 1; print(f"OUT run {i}: K, V {'as usual' if same else f'unlike: {kv[i]}, usual {key, wholes[i % 2]}'}" + (f"; drafts unlike from cycle {at} on: {c[at : at + 1]}, usual {usual[at : at + 1]}" if at is not None else ""), flush=True)
        ok = not odd and not wrong and not any("groups differ" in u for u in usuals + keys); print(f"OUT {odd} of {RUNS} runs ({RUNS * (C + 1)} launches) unlike the usual one, {wrong} texts unlike the plain one", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
