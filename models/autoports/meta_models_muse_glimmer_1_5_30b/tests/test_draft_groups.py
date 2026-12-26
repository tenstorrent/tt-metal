"""The drafts of 1, 2, 4 and 8 requests side by side in the 16-row lane, at contexts of 2K to 9K tokens, against those of the same requests
alone in the same rows (the other groups idle): cycle by cycle the same position, anchor and drafts. Texts cannot show a fault here, wrong
drafts only cost tokens per cycle. Alone a core never holds more than one block of a layer, with 8 long contexts it holds 6.
With 8 the drafter's last residual is the same too, bit for bit (up to 4 groups its last bits depend on the others: prep_c.cpp).
Prints a digest of the drafts and of the drafter's last residual (to compare commits), tokens per cycle and ms per cycle.
Exit code 1 unless every draft is the same. args: [cycles] [groups ...]"""
import hashlib, os, sys, time
CYCLES, SIZES = int((sys.argv[1:] + ["40"])[0]), [int(x) for x in sys.argv[2:]] or [1, 2, 4, 8]
sys.argv[1:] = []; os.environ.setdefault("MUSE_SPEC_LANES", "16")
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft_lane import W, D, G, close_mesh, fill, json, np, open_mesh, record, ttnn

PROMPTS = [2100, 9000, 5300, 8185, 3500, 7300, 6200, 4090]


def go(g, live, size, start, tables, cycles):
    """-> per live group its cycles: (position of the anchor, the anchor, drafts)"""
    lane = g.spec; tok, pos, table = np.zeros(16, np.int32), np.full(16, -1, np.int32), np.zeros((16, 8192), np.int32)
    for q in range(16 // size):
        rows = slice(q * size, (q + 1) * size); table[rows, : len(tables[q])] = tables[q]
        if q in live:
            tok[q * size], pos[rows] = start[q][1], start[q][0] + np.arange(size)
    g.spec_start(size, tok, pos, (np.arange(16) // size * size).astype(np.int32), np.zeros(16, np.int32), table, [None] * 16)
    out = {q: [] for q in live}
    for i in range(cycles + 1):
        rec = record(lane)
        for q in live:
            r = q * size; out[q].append((int(rec[32 + r]), int(rec[48 + r]), rec[49 + r : 48 + r + size].tolist()))
        if i < cycles:
            g.read_finish(g.spec_cycle())
    # the drafter's last residual, bit for bit: [faces][rows][16 columns]; tests/test_draft_lane.py, common.hpp (X)
    return out, lane.drafter.full.peek(lane.dec.st, 464, 8 * 16 * 128).contiguous().numpy().astype(np.int64).reshape(-1, 16, 16)


if __name__ == "__main__":
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]; mesh = open_mesh(); ok = True
    digest = lambda x: hashlib.sha256(x).hexdigest()[:12]  # noqa: E731
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); need = [(n + 33 * CYCLES + 32) // 128 + 1 for n in PROMPTS]
        g.allocate_kv(-(-sum(need) // 8) * 8 + 8, 128, 8192); free = iter(np.random.default_rng(0).permutation(sum(need)) + 1); tables = [[int(next(free)) for _ in range(n)] for n in need]
        for traced in (False, True): g.warmup_prefill(traced); g.warmup_decode(traced)
        text = [ids[977 * i : 977 * i + n] for i, n in enumerate(PROMPTS)]; start = [(len(t), fill(g, t, b)) for t, b in zip(text, tables)]
        for groups in SIZES:
            size = 16 // groups; lane = g.spec; both, x = go(g, range(groups), size, start, tables, CYCLES); t0 = time.time(); hs = [g.spec_cycle() for _ in range(CYCLES)]; g.read_finish(hs[-1]); ms = (time.time() - t0) / CYCLES * 1e3
            solo = {q: go(g, [q], size, start, tables, CYCLES) for q in range(groups)}; alone = {q: s[0][q] for q, s in solo.items()}
            rows = lambda y, q: y[:, q * size : (q + 1) * size]; apart = {PROMPTS[q]: int((rows(x, q) != rows(solo[q][1], q)).sum()) for q in solo}  # noqa: E731
            wrong = {PROMPTS[q]: sum(a != b for a, b in zip(both[q], alone[q])) for q in range(groups)}; per = lambda h: (h[-1][0] - h[0][0]) / CYCLES  # noqa: E731
            good = not any(wrong.values()) and (groups < 8 or not any(apart.values())); ok &= good
            for q in range(groups):  # (cycle, side by side, alone, alone again)
                if wrong[PROMPTS[q]]:
                    again = go(g, [q], size, start, tables, CYCLES)[0][q]
                    print("OUT unlike", PROMPTS[q], [(i, a, b, c) for i, (a, b, c) in enumerate(zip(both[q], alone[q], again)) if not a == b == c][:12], flush=True)
            print(f"OUT {groups} groups of {size}: {'ok' if good else 'WRONG'}; cycles unlike the request's alone {wrong}, numbers of the last residual {apart} of {x[:, :size].size}; tokens per cycle {np.mean([per(h) for h in both.values()]):.2f}, alone "
                  f"{np.mean([per(h) for h in alone.values()]):.2f}; {ms:.2f} ms per cycle; digest of the drafts {digest(json.dumps(both).encode())}, residual {digest(x.astype(np.uint32).tobytes())}", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
