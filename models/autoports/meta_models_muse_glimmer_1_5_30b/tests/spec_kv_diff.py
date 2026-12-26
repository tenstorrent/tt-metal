"""Where speculation goes wrong: runs requests side by side, then compares the K, V every layer stored with those of the plain run, token by
token, and lists drafts that are no token ids. args: limit prompt,lengths trials [drafter 0/1]; a tool for test_spec_deep.py's failures"""
import json, os, random, sys
os.environ["MUSE_SPECULATE"] = "1"; os.environ.setdefault("MUSE_DRAFTER", "1"); os.environ["SIM_CONTEXT"] = "16384"
W = os.path.expanduser("~/bringup-muse-opus56/work/")
os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from plugin_sim import BLOCK, CONTEXT, USERS, Plugin
from test_spec_deep import plain
os.environ["MUSE_DRAFTER"] = sys.argv[4] if len(sys.argv) > 4 else "0"  # test_spec_deep reads argv for its own
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

if __name__ == "__main__":
    limit, trials = int(sys.argv[1]), int(sys.argv[3]); case = [int(x) for x in sys.argv[2].split(",")]; mesh = open_mesh()
    ids = [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((800, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        finish, log, texts, mine, found = m.gen.read_finish, [], {}, list(range(600, 600 + CONTEXT // BLOCK)), 0
        def spy(h):
            r = np.asarray(finish(h)); log.append(r.copy()); return r
        for trial in range(trials):
            random.seed(trial); log.clear(); m.gen.read_finish = spy; p = Plugin(m, 600); p.drop = p.live.remove
            qs = [p.add(ids[977 * i : 977 * i + n], 50 + i, 0.0, limit=limit) for i, n in enumerate(case)]
            while p.live:
                p.step()
            m.gen.read_finish = finish; wrong = []
            for i, q in enumerate(qs):
                if i not in texts:
                    texts[i] = plain(m, dict(q, text=q["text"] + [0] * 40), mine)
                x, y = texts[i], q["text"]; n = min(len(x), len(y)); d = next((j for j in range(n) if x[j] != y[j]), None)
                if d is not None:
                    wrong.append((i, d))
            print(f"OUT trial {trial}: {len(log)} records, differ at {[(i, d - qs[i]['n']) for i, d in wrong]}", flush=True)
            for i, d in wrong if not os.environ.get("BRIEF") else []:
                q, y = qs[i], qs[i]["text"]; c = next((c for c, r in enumerate(log) if len(r) >= 64 and any(r[32 + g] > d and r[16 + g] > 0 for g in [4 * i])), None)
                for k in range(max(0, (c or 0) - 2), (c or 0) + 2):
                    print("OUT   cycle", k, "tokens", log[k][:16].tolist(), "counts", log[k][16:32].tolist(), "next", log[k][32:48].tolist(), "drafts", log[k][48:64].tolist(), flush=True)
                print("OUT   plain", texts[i][d - 3 : d + 6], "speculated", y[d - 3 : d + 6], "position", d, "blocks", q["blocks"][d // BLOCK - 1 :], flush=True)
                plain(m, dict(q, text=y[: d + 1]), mine); n = -(-d // BLOCK); a = torch.tensor(q["blocks"][:n]); b = torch.tensor(mine[:n])
                for l in range(52):
                    t = KV.read(m.gen.kv[l]); f = lambda s: torch.cat([torch.cat(KV.unpack(t[c][s]), -1).reshape(-1, 256)[: d - 1] for c in range(4)], -1)  # noqa: E731,B023
                    u, v = f(a), f(b); e = (u != v).any(-1).nonzero().flatten().tolist()
                    if e:
                        w = (u != v)[e[0]].nonzero().flatten().tolist(); print(f"OUT   layer {l}: {len(e)} positions differ {e[:8]} .. {e[-1]}; at {e[0]}: {len(w)} of 1024 values {w[:4]}, max |difference| {(u - v)[e[0]].abs().max():.3g}", flush=True)
                        if l > 8:
                            break
                else:
                    print("OUT   all K, V before it are equal" if not e else "", flush=True)
            found += bool(wrong)
            if found == int(os.environ.get("STOP_AFTER", 3)):
                break
        m.gen.close()
    finally:
        close_mesh(mesh)
