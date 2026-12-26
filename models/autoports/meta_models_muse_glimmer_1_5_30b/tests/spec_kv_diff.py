"""Where speculation goes wrong: runs requests side by side, then compares the K, V every layer stored with those of the plain run, token by
token, and lists drafts that are no token ids. args: limit [prompt lengths]; a tool for test_spec_deep.py's failures"""
import glob, json, os, sys
os.environ["MUSE_SPECULATE"] = "1"; os.environ.setdefault("MUSE_DRAFTER", "1"); os.environ["SIM_CONTEXT"] = "16384"
W = os.path.expanduser("~/bringup-muse-opus56/work/")
os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from plugin_sim import BLOCK, CONTEXT, USERS, Plugin
from test_spec_deep import plain
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

if __name__ == "__main__":
    limits = [int(x) for x in sys.argv[1].split(",")]; case = [int(x) for x in sys.argv[2].split(",")]; mesh = open_mesh()
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((800, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        finish, log = m.gen.read_finish, []
        def spy(h):
            r = np.asarray(finish(h)); log.append(r.copy()); return r
        for limit in limits:
            log.clear(); m.gen.read_finish = spy; p = Plugin(m, 600); p.drop = p.live.remove; qs = [p.add(ids[977 * i : 977 * i + n], 50 + i, 0.0, limit=limit) for i, n in enumerate(case)]; own = {}
            while p.live:
                for i, q in enumerate(qs):
                    if q["blocks"]:
                        own[i] = list(q["blocks"])
                p.step()
            m.gen.read_finish = finish
            for c, r in enumerate(log):
                if len(r) >= 64 and ((r[:16] < 0) | (r[:16] >= 202048) | (r[48:64] < 0) | (r[48:64] >= 202048)).any():
                    print("OUT ids out of range, cycle", c, r[:64].tolist(), flush=True); break
            zero = next((c for c, r in enumerate(log) if len(r) >= 64 and any(r[16 + g] > 0 and r[g] == 0 for g in range(16))), None)
            if zero is not None:
                for c in range(max(0, zero - 2), zero + 1):
                    print("OUT cycle", c, "of", len(log), log[c][:64].tolist(), flush=True)
            for i, q in enumerate(qs):
                mine = list(range(600, 600 + CONTEXT // BLOCK)); x = plain(m, q, mine); d = next((j for j in range(len(x)) if x[j] != q["text"][j]), len(x)); bad = []
                d = min(d, len(own[i]) * BLOCK); n = -(-d // BLOCK); a = torch.tensor(own[i][:n]); b = torch.tensor(mine[:n])
                for l in range(52):
                    t = KV.read(m.gen.kv[l]); f = lambda s: torch.cat([torch.cat(KV.unpack(t[c][s]), -1).reshape(-1, 256)[: d - 1] for c in range(4)], -1)  # noqa: E731,B023
                    e = (f(a) != f(b)).any(-1).nonzero().flatten().tolist()
                    if e:
                        bad.append((l, len(e), e[:6], e[-1]))
                print(f"OUT limit {limit} request {i} ({q['n']}): text equal to {d - q['n']} of {len(x) - q['n']}; layers with other K, V: {len(bad)} {bad[:8]}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
