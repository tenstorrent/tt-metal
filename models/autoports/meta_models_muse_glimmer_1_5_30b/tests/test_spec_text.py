"""Speculation on real text: the GPQA prompts of the reference acceptance runs, sampled at temperature 1.0 through the adapter on the
boards. Prints tokens per cycle (all, and after the first 300 tokens of a reply), ms per host step and ms per token at 1, 2, 4 and 8
users, next to the fp32 drafter's numbers. args: [tokens per reply] [users ...]"""
import json, os, random, sys, time
os.environ["MUSE_SPECULATE"] = os.environ["MUSE_DRAFTER"] = "1"
W = os.path.expanduser("~/bringup-muse-opus56/work/")
os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from plugin_sim import BLOCK, CONTEXT, USERS, Plugin
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

FP32 = {1: 4.07, 2: 3.53, 4: 2.78}  # after the first 300 tokens
if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 1500; sizes = [int(x) for x in sys.argv[2:]] or [1, 2, 4, 8]
    texts = json.load(open(W + "ref/draft/texts_gpqa.json")); mesh = open_mesh()
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, CONTEXT)
        m.allocate_kv_cache_per_layer([((400, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        random.choice = lambda x: x[0]  # always the full number of drafts
        for users in sizes:
            p, queue, steps, late, spans, t0 = Plugin(m, 350), list(enumerate(texts)), 0, [], [], time.time(); full = 0.0; per = {}
            while queue or p.live:
                while queue and len(p.live) < users:
                    i, t = queue.pop(0); q = p.add(t["ids"][: t["model"].index(1)], 1000 + i, 1.0, limit=limit); q["name"] = t["name"]
                live = list(p.live); before = [len(q["text"]) for q in live]; t1 = time.time(); p.step(); dt = time.time() - t1; steps += 1
                for q, b in zip(live, before):
                    n = len(q["text"]) - b; spans.append(n); per.setdefault(q["name"], []).append((b - q["n"], n))
                    if b - q["n"] >= 300:
                        late.append(n)
                    if q in p.live and {200001, 200008} & set(q["text"][b:]):
                        p.drop(q)
                if len(live) == users:
                    full += dt; per.setdefault("steps", []).append((len(live), dt))
            each = [np.mean([n for at, n in v if at >= 300]) for k, v in per.items() if k != "steps" and any(at >= 300 for at, n in v)]
            boot = [np.mean(np.random.default_rng(s).choice(each, len(each))) for s in range(2000)]; st = [d for _, d in per["steps"]]
            print(f"OUT {users} users: {np.mean(spans):.2f} tokens per step, after 300 tokens {np.mean(late):.2f} (fp32 {FP32.get(users, 0)}), by reply {np.mean(each):.2f} [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}] "
                  f"{[round(float(x), 2) for x in each]}; step {np.mean(st) * 1e3:.2f} ms, median {np.median(st) * 1e3:.2f}; {np.mean(st) * 1e3 / np.mean(spans):.2f} ms per token and user; {m.stats.c}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
