"""The speculator's step where a cycle has no room, on the boards. 1. Generator.one_token gives the tokens of plain decoding, greedy and seeded,
at positions in a context and at its last one, with other lanes' steps in between. 2. The end of the context as in test_speculator_host.py
(test_no_room_for_a_cycle): others leave while a request comes to its end; every text equals its plain text. With the drafter on the boards no trial needed the one-row
step, so 3.: tests/plugin_sim.py's random schedule, room for a cycle denied at random while an answer is completed; every text equals its plain text. args: [trials=60]"""
import os, random, sys
os.environ["MUSE_SPECULATE"] = "1"
os.environ.setdefault("MUSE_TT_CACHE", os.path.expanduser("~/bringup-muse-opus56/work/tt_cache"))
sys.path.insert(0, os.path.dirname(__file__))
import torch
from plugin_sim import BLOCK, CONTEXT, USERS, Plugin, deny_room, plain, prefill, schedule, words
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import speculator
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

if __name__ == "__main__":
    trials = int((sys.argv[1:] + ["60"])[0])
    mesh = open_mesh(); ok = True
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, CONTEXT)
        m.allocate_kv_cache_per_layer([((400, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)

        for n, t in ((200, 0.0), (200, 1.0), (300, 1.0), (1000, 1.0), (2035, 1.0), (2040, 0.0), (2040, 1.0), (2300, 1.0), (CONTEXT - 24, 0.0), (CONTEXT - 24, 1.0)):
            p = Plugin(m, 350); q = p.add(words(n, n), 11, t, limit=24)
            while p.live: p.step()
            want = plain(m, q); same = q["text"] == want
            prefill(m, [want[:n]], [q["blocks"]], sp=None, mask=[False])
            got = []
            blocks = torch.zeros(m.table.shape[1], dtype=torch.int64); blocks[: len(q["blocks"])] = torch.tensor(q["blocks"])
            for i in range(n + 1, len(want)):  # the plain run took position n - 1 from the prefill, which differs from decode in the last bits
                got.append(m.gen.one_token(want[i - 1], i - 1, m.placed[blocks.numpy()], (t, 64, 0.95, 11)))
                if i % 5 == 0:  # another request's prefill and first step
                    o = Plugin(m, 340); o.free = [b for b in o.free if b not in q["blocks"]]; o.add(words(60, i), 3, 1.0, limit=3); o.step()
            at = next((j for j, (x, y) in enumerate(zip(got, want[n + 1 :])) if x != y), None); good = same and at is None; ok &= good
            print(f"OUT one token at a time from {n}, temperature {t}: {'ok' if good else 'WRONG'}, {len(got)} tokens; speculated text equals the plain one: {same}; first difference: {at}", flush=True)

        eos = speculator.EOS
        for name, ends in (("the model's", eos), ("every token", frozenset(range(202048)))):
            speculator.EOS, bad = ends, 0
            for k in range(trials):
                random.seed(k); p = Plugin(m, 380)
                users, edge, leave = random.choice([2, 2, 3, 9]), CONTEXT - random.randint(18, 60), random.randint(1, 14)
                q = p.add(words(edge, k), 5, random.choice([0.0, 1.0]), limit=10**6)
                others = [p.add(words(50 + i, k * 50 + i), 6 + i, limit=10**6) for i in range(users - 1)]
                for i in range(60):
                    if i == leave:
                        for x in others: p.drop(x)
                    if q not in p.live: break
                    p.step()
                bad += len(q["text"]) != CONTEXT or q["text"] != plain(m, q)
            ok &= bad == 0
            print(f"OUT end of the context, end tokens: {name}: {trials} requests, {bad} differ; {m.stats.c['spec_single_tokens']} single tokens so far", flush=True)
        speculator.EOS = eos; deny_room(1)
        for t in range(3):
            before = m.stats.c["spec_single_tokens"]; done = schedule(Plugin(m, 350), 300, t); bad = sum(plain(m, q) != q["text"] for q in done)
            n = m.stats.c["spec_single_tokens"] - before; ok &= bad == 0 and n > 0 and len(done) > 0
            print(f"OUT room denied at random, schedule {t}: {len(done)} requests, {bad} differ; {n} single tokens", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
