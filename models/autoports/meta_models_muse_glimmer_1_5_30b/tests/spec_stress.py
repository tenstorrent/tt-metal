"""How often do four groups go wrong while they cross one tile boundary? Without the drafter: every cycle commits one token. Prints the number
of trials whose text differs from the plain one. args: trials [offset] [tokens]. The switches of a single cause: MUSE_DEFS (tt/decode.py)"""
import json, os, random, sys
ARGS = [int(x) for x in sys.argv[1:]]; sys.argv = sys.argv[:1]
os.environ["MUSE_DRAFTER"] = "0"
import torch
from test_spec_deep import BLOCK, CONTEXT, USERS, W, Plugin, plain
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

if __name__ == "__main__":
    trials, offset, tokens = (ARGS + [40, 150, 45][len(ARGS):])[:3]; os.environ["MUSE_DRAFTER"] = "0"; mesh = open_mesh(); case = [3500, 5300, 5000, 9400]
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((800, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        mine = list(range(600, 600 + CONTEXT // BLOCK)); full = []
        for i, n in enumerate(case):
            full.append(plain(m, dict(text=ids[977 * i : 977 * i + n] + [0] * (offset + tokens + 40), n=n, seed=50 + i, t=0.0), mine))
        # the reference starts from the same prompt: prefill and decode write K, V that differ in the last bits
        full = [plain(m, dict(text=full[i][: n + offset] + [0] * (tokens + 40), n=n + offset, seed=50 + i, t=0.0), mine) for i, n in enumerate(case)]
        hits = []
        for trial in range(trials):
            random.seed(trial); p = Plugin(m, 600); qs = [p.add(full[i][: n + offset], 50 + i, 0.0, limit=tokens) for i, n in enumerate(case)]
            while p.live:
                p.step()
            bad = [(i, next(j for j in range(len(q["text"])) if q["text"][j] != full[i][j]) - case[i]) for i, q in enumerate(qs) if q["text"] != full[i][: len(q["text"])]]
            if bad:
                hits.append((trial, bad))
        print(f"OUT {os.environ.get('MUSE_DEFS', '')} ring {os.environ.get('MUSE_KVRING', 4)}: {len(hits)} of {trials} trials wrong {hits[:12]}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
