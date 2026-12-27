"""Several prompts of one call share prefill chunks (tt/packing.py). On random calls (lengths 1 to 1500, some behind a stored prefix, some behind blocks
another row of the call writes, some not sampled) the packed call must leave what the same rows leave one call each: first tokens (seeded, greedy),
logits, the K, V of every written position in all layers, and the drafter's context K, V, bit for bit. Then the time of n prompts of 128 tokens,
packed and one by one. args: [calls=12]"""
import json, os, random, sys, time
os.environ.update(MUSE_SPECULATE="1", MUSE_DRAFTER="1")
W = os.path.expanduser("~/bringup-muse-opus56/work/"); os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch, ttnn
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import generator as G
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import PrefillRow

POOL, PREFIX = 800, 1024  # tokens of the prefix that stands in the cache


def stored(tensors, rows):
    """K, V of the positions every row wrote: [tensors, chips, tokens, 128] x (k, v), row after row"""
    out = []
    for t in tensors:
        x = KV.read(t)
        for r in rows:
            b = torch.as_tensor(np.asarray(r.blocks[r.start // 128 :]), dtype=torch.long)
            for c in x:
                out += [h.reshape(-1, 128)[: r.end - r.start].contiguous().clone() for h in KV.unpack(c[b])]
    return out


if __name__ == "__main__":
    calls = int((sys.argv[1:] + ["12"])[0]); ids = np.array([i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]], np.int32)
    mesh = open_mesh(); ok = True; rng = random.Random(5)
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); g.allocate_kv(POOL, 128, 8192)
        for trace in (False, True):
            g.warmup_prefill(trace); g.warmup_decode(trace)
        caches = [*g.kv, *[t for pair in g.pf.draft["cache"] for t in pair]]; submits, submit = [], g.pf.submit
        g.pf.submit = lambda rows, want=None: (submits.append(len(rows)), submit(rows, want))[1]
        prefix = list(range(1, 9)); g.prefill([PrefillRow(ids[:PREFIX], 0, PREFIX, np.array(prefix), False, None, 0, 0)], False)

        def call(first):
            """rows with blocks from `first` on; the same calls and texts whatever `first` is"""
            rows, at = [], first
            for i in range(rng.randint(2, 16)):
                n, kind, k = rng.choice([rng.randint(1, 128), rng.randint(1, 500), rng.randint(1, 1500)]), rng.random(), rng.randrange(20000)
                tok, blocks, start = ids[k : k + n], [], 0
                if kind < 0.3:
                    tok, blocks, start = np.concatenate([ids[:PREFIX], tok]), list(prefix), PREFIX
                elif kind < 0.6 and (w := [r for r in rows if r.end // 128 > r.start // 128]):  # a hit on blocks a row of this call writes
                    r = rng.choice(w); m = rng.randint(r.start // 128 + 1, r.end // 128)
                    tok, blocks, start = np.concatenate([r.tokens[: 128 * m], tok]), list(r.blocks[:m]), 128 * m
                need = -(-len(tok) // 128) - len(blocks); blocks += range(at, at + need); at += need
                params = rng.choice([(1.0, 64, 0.95), (0.0, 1, 1.0)])
                rows.append(PrefillRow(tok, start, len(tok), np.array(blocks), rng.random() < 0.85, params, rng.getrandbits(40), i))
            assert at <= first + (POOL - 10) // 2, at
            return sorted(rows, key=lambda r: r.start)

        for c in range(calls):
            device, state = c % 3 != 2, rng.getstate(); a = call(10); rng.setstate(state); b = call(10 + (POOL - 10) // 2)
            if not device:
                for r in (*a, *b): r.params = None
            submits.clear(); x = g.prefill(a, device); packed = list(submits); submits.clear(); y = [g.prefill([r], device)[0] for r in b]; single = len(submits)
            same = [(p is None and q is None) or np.array_equal(p, q) for p, q in zip(x, y)]
            kv = [torch.equal(p, q) for p, q in zip(stored(caches, a), stored(caches, b))]; good = all(same) and all(kv) and any(n > 1 for n in packed); ok &= good
            print(f"OUT call {c}: {'ok' if good else 'WRONG'}; {len(a)} rows, {'tokens' if device else 'logits'}, chunks {packed} against {single}; answers equal {sum(same)} of {len(same)}; "
                  f"K, V equal {sum(kv)} of {len(kv)}", flush=True)
        for n in (1, 2, 3, 4, 8, 16):
            rows = [PrefillRow(ids[200 * i : 200 * i + 128], 0, 128, np.array([10 + i]), True, (1.0, 64, 0.95), i, i) for i in range(n)]; ms = {}
            for name, run in (("packed", lambda: g.prefill(rows, True)), ("one by one", lambda: [g.prefill([r], True) for r in rows])):
                t = []
                for _ in range(8):
                    t0 = time.time(); run(); t.append((time.time() - t0) * 1e3)
                ms[name] = sorted(t)[4]
            print(f"OUT {n} prompts of 128 tokens to their first tokens: packed {ms['packed']:.1f} ms, one by one {ms['one by one']:.1f}", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
