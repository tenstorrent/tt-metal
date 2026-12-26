"""tests/plugin_sim.py's random schedule through the adapter on the boards, speculation on: every request's text must equal its plain
text (alone, one row, one token per step). args: [steps] [trials]. Then ms per cycle, and the host's share of it."""
import os, random, sys, time
os.environ["MUSE_SPECULATE"] = "1"
os.environ.setdefault("MUSE_TT_CACHE", os.path.expanduser("~/bringup-muse-opus56/work/tt_cache"))
sys.path.insert(0, os.path.dirname(__file__))
import torch, ttnn
from plugin_sim import BLOCK, CONTEXT, USERS, Plugin, plain, schedule, words
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

if __name__ == "__main__":
    steps, trials = (int(x) for x in (sys.argv[1:] + ["400", "2"][len(sys.argv) - 1 :])[:2])
    mesh = open_mesh(); ok = True
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, CONTEXT)
        m.allocate_kv_cache_per_layer([((400, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        for t in range(trials):
            done = schedule(Plugin(m, 350), steps, t); bad = 0
            for q in done:
                x = plain(m, q)
                if x != q["text"]:
                    bad += 1; at = next(i for i in range(len(x)) if x[i] != q["text"][i])
                    print(f"OUT DIFF prompt {q['n']} at {at} of {len(x)}, temperature {q['t']}, host {q['host']}", flush=True)
            ok &= bad == 0
            print(f"OUT trial {t}: {len(done)} requests, {bad} differ; {m.stats.c}", flush=True)
        for users in (1, 2, 4, 8, 16):
            p = Plugin(m, 350); random.seed(users); random.choice = lambda x: x[0]
            for i in range(users):
                p.add(words(300, i), i, 1.0, limit=10**6)
            for _ in range(5): p.step()
            c = dict(m.stats.c); t0 = time.time()
            for _ in range(60): p.step()
            dt, n = time.time() - t0, {k: m.stats.c[k] - c[k] for k in c}
            print(f"OUT {users} users: {dt / 60 * 1e3:.2f} ms per host step, {n['spec_cycles']} cycles, {n['spec_tokens'] / max(1, n['spec_users']):.2f} tokens per user and cycle", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
