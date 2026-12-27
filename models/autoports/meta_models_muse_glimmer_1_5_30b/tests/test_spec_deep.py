"""Speculation with 1 to 16 users far into their contexts, over tables as wide as the server's: every text must equal the request's plain text
(alone, one row, one token per step). The prompts are real text; greedy and sampled. DEEP: the lane of 16 or 32 rows, across
16384 and 32768 tokens, beside a longer request that was alone in the first 16 rows before. A text need not show every K, V that is wrong:
tests/test_spec_kv.py compares those. args: [tokens per request] [drafter 0/1]"""
import glob, json, os, random, sys, time
os.environ["MUSE_SPECULATE"] = "1"; os.environ["MUSE_DRAFTER"] = sys.argv[2] if len(sys.argv) > 2 else "1"; os.environ["SIM_CONTEXT"] = "65536"
W = os.path.expanduser("~/bringup-muse-opus56/work/")
os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import torch
from plugin_sim import BLOCK, CONTEXT, USERS, Plugin, params, prefill, table
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

# prompt lengths of the requests that run side by side
CASES = [[2500, 2600], [3500, 5300, 5000, 9400], [37, 2049, 4096, 9000], [1900, 2000, 2040, 8100], [8180, 8190, 8300, 12000], [9000], [8100, 300], [5000, 600, 7000],
         [2040, 8185, 9000, 300, 3500, 4090, 8300, 5000], [8190, 1900, 12000, 8188, 700],
         [2040, 8185, 9000, 300, 3500, 4090, 8300, 5000, 2100, 6200], [2050, 8190, 9000, 37, 3500, 4095, 8300, 5000, 2100, 6200, 1900, 9500, 700, 7300, 8100, 2600]]
DEEP = [(16, [16370, 32750, 8180]), (32, [16370, 32750, 8180, 16374, 32753])]; LONG = 42000  # more than 64 blocks beyond


def plain(m, q, blocks):
    text = q["text"][: q["n"]]
    text = text + prefill(m, [text], [blocks], sp=params(1, [q["seed"]], q["t"])).reshape(-1).tolist(); s, m.spec = m.spec, None
    while len(text) < len(q["text"]):
        o = m.decode_forward(torch.tensor([[text[-1]]]), torch.tensor([len(text) - 1]), table(blocks), m.kv, sampling_params=params(1, [q["seed"]], q["t"]), reload_inputs=True, reload_sampling_params=True)
        text.append(int(o[0, 0]))
    m.spec = s
    return text


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 200; mesh = open_mesh(); ok = True
    ids = 3 * [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((8192, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        random.seed(0); mine = list(range(1500, 1500 + CONTEXT // BLOCK))
        lanes = m.spec.widths; own = lanes.best
        for lane, case in [(None, c) for c in CASES] + DEEP:
            for t in (0.0, 1.0):
                p = Plugin(m, 1500); qs = []
                if lane:
                    lanes.best = lambda rows, streams: 16; qs.append(p.add(ids[:LONG], 49, t, limit=3 * limit))
                    for _ in range(20):
                        p.step()
                lanes.best = (lambda rows, streams, lane=lane: lane) if lane else own
                c = dict(m.stats.c); qs += [p.add(ids[977 * i : 977 * i + n], 50 + i, t, limit=limit) for i, n in enumerate(case)]
                while p.live:
                    p.step()
                n = {k: m.stats.c[k] - c[k] for k in c}; bad = []
                for q in qs:
                    x = plain(m, q, mine); d = next((i for i in range(len(x)) if x[i] != q["text"][i]), None)
                    if d is not None:
                        bad.append((q["n"], d - q["n"], x[d : d + 3], q["text"][d : d + 3]))
                ok &= not bad
                print(f"OUT {f'{lane} rows, beside {LONG}: ' if lane else ''}{case} t {t}: {'ok' if not bad else 'WRONG'}, {n['spec_tokens'] / max(1, n['spec_users']):.2f} tokens per cycle {bad}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
