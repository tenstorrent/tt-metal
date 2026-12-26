"""One request alone in the 16-row lane, the same 40 cycles again and again: drafts, anchors and positions must be the same every time, so must the
drafter's stored K, V after the run, and the committed tokens the plain text (one row, one token per step, KV of its own). A drafter that races
shows in about one launch of a thousand, and only here: a text stays right with any drafts. args: [runs=250]"""
import hashlib, json, os, sys
import torch
from collections import Counter
from types import SimpleNamespace as NS
RUNS = int((sys.argv[1:] + ["250"])[0]); sys.argv[1:] = []; os.environ["MUSE_SPEC_LANES"] = "16"
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft_lane import W, G, close_mesh, fill, np, open_mesh, record, ttnn
C, P, R = 40, 2100, 16


def run(g, first, table):
    tok = np.zeros(R, np.int32); tok[0] = first; zero = np.zeros(R, np.int32)
    g.spec_start(R, tok, P + np.arange(R, dtype=np.int32), zero, zero, table, [None] * R); cycles, text = [], [first]
    for i in range(C + 1):
        r = record(g.spec)  # draws, committed, positions, tokens: R words each
        if i:
            text += r[: int(r[R])].tolist()
        assert int(r[2 * R]) == P + len(text) - 1 and int(r[3 * R]) == text[-1], (i, r.tolist())
        cycles.append((int(r[2 * R]), r[3 * R : 4 * R].tolist()))
        if i < C:
            g.read_finish(g.spec_cycle())
    return cycles, text


def stored(g):
    h = hashlib.sha256()
    for t in (s for pair in g.spec.drafter.full.kv for t in pair for s in ttnn.get_device_tensors(t)):
        h.update(ttnn.to_torch(t, dtype=torch.float32).contiguous().numpy().tobytes())
    return h.hexdigest()[:12]


if __name__ == "__main__":
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]; mesh = open_mesh(); ok = False
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); need = (P + R * C) // 128 + 2; g.allocate_kv(2 * need + 16, 128, 8192)
        for t in (False, True): g.warmup_prefill(t); g.warmup_decode(t)
        table = np.zeros((2, 8192), np.int32); table[:, :need] = 1 + np.random.default_rng(0).permutation(2 * need).reshape(2, need)
        first, again = (fill(g, ids[:P], t[:need].tolist()) for t in table); assert first == again; plain = [first]
        while len(plain) < R * C + 2:
            s = NS(batch=1, inputs=([plain[-1]], [P + len(plain) - 1]), table=table[1:], dirty=True, sampling=NS(temperature=[0.0], top_k=[1], top_p=[1.0], seed=[0]), device_sampling=True)
            plain.append(int(g.read_finish(g.decode(s))[0]))
        seen, wrong, kv = [], 0, []
        for i in range(RUNS):
            cycles, text = run(g, first, np.repeat(table[:1], R, 0)); seen.append(cycles); kv.append(stored(g)); wrong += text != plain[: len(text)]
            if i % 50 == 49:
                print(f"OUT {i + 1} runs: {len({json.dumps(c) for c in seen})} kinds, {len(set(kv))} of K, V, {wrong} texts unlike the plain one", flush=True)
        keys = Counter(kv).most_common(1)[0][0]; usual = json.loads(Counter(json.dumps(c) for c in seen).most_common(1)[0][0]); odd = 0
        for i, c in enumerate(seen):
            at = next((k for k in range(C + 1) if list(c[k]) != usual[k]), None)
            if at is not None or kv[i] != keys:
                odd += 1; print(f"OUT run {i}: K, V {'as usual' if kv[i] == keys else 'unlike'}" + (f"; drafts unlike from cycle {at} on: {c[at]}, usual {usual[at]}" if at is not None else ""), flush=True)
        ok = not odd and not wrong; print(f"OUT {odd} of {RUNS} runs ({RUNS * (C + 1)} launches) unlike the usual one, {wrong} texts unlike the plain one", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
