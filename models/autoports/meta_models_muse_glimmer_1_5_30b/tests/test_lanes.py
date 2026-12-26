"""The speculation lanes of 32, 16 and 8 rows together: requests of 1 to 16 users whose cycles change lanes at random must keep their plain
text; the time of a cycle in each lane; and the tokens a cycle commits with the lane held fixed: with 7 drafts the 8-row lane must commit
nearly what the 16-row one would have (bad drafts never show in the texts). args: [tokens per request] [trials]"""
import json, os, random, sys, time
LIMIT, TRIALS = (int(x) for x in (sys.argv[1:] + ["200", "3"][len(sys.argv) - 1 :])[:2]); sys.argv = sys.argv[:1]
import numpy as np, torch
from test_spec_deep import BLOCK, CONTEXT, USERS, W, Plugin, plain
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

CASES = [[37], [9000], [8100, 2500], [3500, 9400, 5000], [2500, 9000, 8100, 12000], [2050, 8190, 9000, 37, 3500, 8300], [2050, 8190, 9000, 37, 3500, 4095, 8300, 5000, 2100, 6200, 700]]


def times(gen):
    """every request with blocks of its own, all at the same depth"""
    for at in (4096, 32768, 131072, 1048576 - 4096):
        for rows, groups in ((r, g) for r, groups in gen.spec_lanes.items() for g in groups):
            first = np.arange(rows, dtype=np.int32) // (rows // groups) * (rows // groups)
            table = np.random.default_rng(1).integers(1, 8000, (rows, 8192)).astype(np.int32)[first]; pos = (at + np.arange(rows) - first).astype(np.int32)
            gen.spec_start(rows, np.full(rows, 1000, np.int32), pos, first, np.full(rows, max(0, at - 2047), np.int32), table, [(1.0, 64, 0.95, 7)] * rows)
            for _ in range(3):
                gen.read_finish(gen.spec_cycle())
            t0 = time.perf_counter(); [gen.read_finish(gen.spec_cycle()) for _ in range(25)]
            print(f"OUT time position {at}, {rows} rows, {groups} requests: {(time.perf_counter() - t0) / 25 * 1e3:.2f} ms per cycle", flush=True)


if __name__ == "__main__":
    os.environ["MUSE_DRAFTER"] = "1"; os.environ["MUSE_SPEC_LANES"] = "32,16,8"; mesh = open_mesh(); ok = True
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((8192, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        times(m.gen); w = m.spec.widths; own, mine, texts = w.best, list(range(1500, 1500 + CONTEXT // BLOCK)), {}
        for case in ([37], [9000]):
            got = {}
            for lane in (16, 8):
                w.best = lambda rows, streams, lane=lane: lane
                p, c, hist = Plugin(m, 1500), dict(m.stats.c), []
                saw = w.saw; w.saw = lambda s, n, size: (hist.append(n), saw(s, n, size))
                for i in range(3):
                    p.add(ids[977 * i : 977 * i + case[0]], 50 + i, 1.0, limit=LIMIT)
                    while p.live:
                        p.step()
                w.saw = saw; got[lane] = np.minimum(hist, 8).mean()
                print(f"OUT accept {case} {lane} rows: {np.mean(hist):.2f} tokens per cycle, {got[lane]:.2f} counting at most 8; first cycles {hist[:24]}", flush=True)
            ok &= bool(got[8] > 0.8 * got[16])
        w.best = lambda rows, streams: random.choice([r for r in w.lanes if w.fits(r, len(streams))]) if random.random() < 0.3 else own(rows, streams)
        for trial in range(TRIALS):
            for i, case in enumerate(CASES):
                random.seed(100 * trial + i); p = Plugin(m, 1500); c = dict(m.stats.c)
                qs = [p.add(ids[977 * i : 977 * i + n], 50 + i, float((trial + i) % 2), limit=LIMIT) for i, n in enumerate(case)]
                while p.live:
                    p.step()
                n = {k: m.stats.c[k] - c[k] for k in c}; bad = []
                for q in qs:
                    k = (q["n"], q["seed"], q["t"])
                    if len(texts.get(k, [])) < len(q["text"]):
                        texts[k] = plain(m, dict(q, text=q["text"] + [0] * 30), mine)
                    d = next((j for j in range(len(q["text"])) if q["text"][j] != texts[k][j]), None)
                    if d is not None:
                        bad.append((q["n"], d - q["n"]))
                ok &= not bad and (len(case) not in (1, 2) or n["spec_switches"] > 0)
                print(f"OUT trial {trial} {case}: {'ok' if not bad else 'WRONG'}, {n['spec_tokens'] / n['spec_users']:.2f} tokens per cycle, {n['spec_switches']} changes, "
                      f"{n['spec_narrow']} of {n['spec_users']} narrow {bad}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
