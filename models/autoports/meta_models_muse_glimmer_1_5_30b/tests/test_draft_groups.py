"""The drafts of 1, 2, 4 and 8 requests side by side in the 16-row lane, and of 8 and 16 in the 32-row one, at contexts of 2K to 9K tokens, against those of the same requests
alone in the same rows (the other groups idle): cycle by cycle the same position, anchor and drafts. Texts cannot show a fault here, wrong
drafts only cost tokens per cycle. Alone a core never holds more than one block of a layer, with 8 long contexts it holds 6.
Every run starts on blocks with another text's K, V from the prompt's end on: the run before left the right ones, and a row nobody stores must show.
With 8 the drafter's last residual is the same too, bit for bit (up to 4 groups its last bits depend on the others: prep_c.cpp).
Prints a digest of the drafts and of the drafter's last residual (to compare commits), tokens per cycle and ms per cycle.
Exit code 1 unless every draft is the same. args: [cycles] [rows:groups ...]"""
import hashlib, os, sys, time
CYCLES, SIZES = int((sys.argv[1:] + ["40"])[0]), [tuple(map(int, x.split(":"))) for x in sys.argv[2:] or "16:1 16:2 16:4 16:8 32:8 32:16".split()]
sys.argv[1:] = []; os.environ["MUSE_SPEC_LANES"] = ",".join(sorted({str(r) for r, _ in SIZES}))
from models.autoports.meta_models_muse_glimmer_1_5_30b.tests.test_draft_lane import W, D, G, close_mesh, fill, json, np, open_mesh, record, ttnn

PROMPTS = [2100, 9000, 5300, 8185, 3500, 7300, 6200, 4090, 8300, 2047, 6500, 9100, 4500, 8000, 300, 5700]


def residual(lane):
    """the drafter's last one, bit for bit: [half tiles][rows][16 columns] (common.hpp, X)"""
    f = lane.drafter.full; x = f.peek(lane.dec.st, f.x_at, 8 * f.rows * 128).contiguous().numpy().astype(np.int64)
    return x.reshape(-1, f.rows // 16, 2, 16, 16).swapaxes(1, 2).reshape(-1, f.rows, 16)


def soil(g, text, blocks):
    """another text's K, V from the prompt's last block on, then the prompt's own again -> its first token"""
    n = len(text) // 128 * 128; other = (text[:n] + 9 * text[::-1])[: 128 * len(blocks) - 1]
    fill(g, other, blocks, n); return fill(g, text, blocks, min(n, len(text) - 1) // 128 * 128)


def go(g, R, live, size, start, tables, cycles):
    """-> per live group its cycles: (position of the anchor, the anchor, drafts)"""
    for q in live:
        assert soil(g, start[q][2], tables[q]) == start[q][1], ("the first token", q)
    lane = g.spec_by_rows[R]; f = lane.dec.places; tok, pos, table = np.zeros(R, np.int32), np.full(R, -1, np.int32), np.zeros((R, 8192), np.int32)
    for q in range(R // size):
        rows = slice(q * size, (q + 1) * size); table[rows, : len(tables[q])] = tables[q]
        if q in live:
            tok[q * size], pos[rows] = start[q][1], start[q][0] + np.arange(size)
    g.spec_start(size, tok, pos, (np.arange(R) // size * size).astype(np.int32), np.zeros(R, np.int32), table, [None] * R)
    out = {q: [] for q in live}
    for i in range(cycles + 1):
        rec = record(lane)
        for q in live:
            r = q * size; out[q].append((int(rec[2 * f + r]), int(rec[3 * f + r]), rec[3 * f + r + 1 : 3 * f + r + size].tolist()))
        if i < cycles:
            g.read_finish(g.spec_cycle())
    return out, residual(lane)


if __name__ == "__main__":
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]; mesh = open_mesh(); ok = True
    digest = lambda x: hashlib.sha256(x).hexdigest()[:12]  # noqa: E731
    try:
        g = G.Generator.build(None, mesh, max_batch=16, max_seq_len=1 << 20); need = [(n + 33 * CYCLES + 32) // 128 + 1 for n in PROMPTS]
        g.allocate_kv(-(-sum(need) // 8) * 8 + 8, 128, 8192); free = iter(np.random.default_rng(0).permutation(sum(need)) + 1); tables = [[int(next(free)) for _ in range(n)] for n in need]
        g.warmup_prefill(False); g.warmup_decode(False)
        for lane in g.spec_by_rows.values():
            residual(lane)  # its program: none may be built once traces are captured
        g.warmup_prefill(True); g.warmup_decode(True)
        text = [ids[977 * i : 977 * i + n] for i, n in enumerate(PROMPTS)]; start = [(len(t), fill(g, t, b), t) for t, b in zip(text, tables)]
        for R, groups in SIZES:
            size = R // groups; both, x = go(g, R, range(groups), size, start, tables, CYCLES); t0 = time.time(); hs = [g.spec_cycle() for _ in range(CYCLES)]; g.read_finish(hs[-1]); ms = (time.time() - t0) / CYCLES * 1e3
            solo = {q: go(g, R, [q], size, start, tables, CYCLES) for q in range(groups)}; alone = {q: s[0][q] for q, s in solo.items()}
            rows = lambda y, q: y[:, q * size :][:, :size]; apart = {PROMPTS[q]: int((rows(x, q) != rows(solo[q][1], q)).sum()) for q in solo}  # noqa: E731
            wrong = {PROMPTS[q]: sum(a != b for a, b in zip(both[q], alone[q])) for q in range(groups)}; per = lambda h: (h[-1][0] - h[0][0]) / CYCLES  # noqa: E731
            good = not any(wrong.values()) and (size > 2 or not any(apart.values())); ok &= good
            for q in range(groups):  # (cycle, side by side, alone, alone again)
                if wrong[PROMPTS[q]]:
                    again = go(g, R, [q], size, start, tables, CYCLES)[0][q]
                    print("OUT unlike", PROMPTS[q], [(i, a, b, c) for i, (a, b, c) in enumerate(zip(both[q], alone[q], again)) if not a == b == c][:12], flush=True)
            print(f"OUT {R} rows, {groups} groups of {size}: {'ok' if good else 'WRONG'}; cycles unlike the request's alone {wrong}, numbers of the last residual {apart} of {x[:, :size].size}; tokens per cycle {np.mean([per(h) for h in both.values()]):.2f}, alone "
                  f"{np.mean([per(h) for h in alone.values()]):.2f}; {ms:.2f} ms per cycle; digest of the drafts {digest(json.dumps(both).encode())}, residual of the last 16 rows {digest(x[:, -16:].astype(np.uint32).tobytes())}", flush=True)
        g.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
