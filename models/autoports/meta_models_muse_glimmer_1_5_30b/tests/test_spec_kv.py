"""No cycle may write into another request's K, V. A request of 25000 tokens runs alone in the 16-row lane, so that all the rows of the block table have
held its blocks; then three shorter ones join it, take over some of those rows and generate across 8192 and 16384 tokens. Every block of every layer
that is not theirs (the long request's, except from its last one on, and the free ones) must be the same before and after, bit for bit; and what they
generated must have left the K, V of the plain text (one row, one token per step, blocks of its own), the text the plain one.
Until a5e089cf685 the rows of a unit before a multiple of 8192 tokens were stored with the entry of the block 64 further on. args: [rounds=3]"""
import json, os, random, sys, zlib
ROUNDS = int((sys.argv[1:] + ["3"])[0]); sys.argv[1:] = []
os.environ.update(MUSE_SPECULATE="1", MUSE_DRAFTER="1", MUSE_SPEC_LANES="16", SIM_CONTEXT="32768")
W = os.path.expanduser("~/bringup-muse-opus56/work/"); os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from plugin_sim import BLOCK, USERS, Plugin
from test_spec_deep import plain
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

LONG, POOL, SPARE, LIMIT = 25000, 1032, 640, 40  # more than 64 blocks beyond the second boundary; blocks from SPARE on: the plain texts'


def sums(m):
    """[52 layers, 4 chips, blocks]: a checksum of every block"""
    return np.array([[[zlib.crc32(b) for b in chip] for chip in KV.read(t).contiguous().numpy()] for t in m.gen.kv])


if __name__ == "__main__":
    ids = 2 * [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]; mesh = open_mesh(); ok = True
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((POOL, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        cycle, crossed = m.gen.spec_cycle, {8192: 0, 16384: 0}
        def spec_cycle():  # counts the cycles with a unit of 4 rows on both sides of a boundary
            for s in m.spec.streams:
                for u in range(s.end, s.end + m.spec._size(), 4):
                    for b in crossed:
                        crossed[b] += u < b < u + 4
            return cycle()
        m.gen.spec_cycle = spec_cycle; random.seed(0); p = Plugin(m, SPARE); a = p.add(ids[:LONG], 1, 0.0, limit=4000)
        for r in range(ROUNDS):
            for _ in range(20):
                p.step()  # alone
            while m.spec.flight is not None:
                m.spec._resolve(False)
            before, start = sums(m), (len(a["text"]) - 1) // BLOCK; crossed.update({b: 0 for b in crossed})
            new = [p.add(ids[977 * (3 * r + i) :][:n], 50 + i, 0.0, limit=LIMIT) for i, n in enumerate((8180 - r, 16370 - r, 8171 + r))]
            p.drop = p.live.remove  # their blocks stay theirs until the round is checked
            while len(p.live) > 1:
                p.step()
            del p.drop
            theirs = {0} | {b for q in new for b in q["blocks"]} | set(a["blocks"][start:])  # 0: what a row without a block may write to
            unlike = (sums(m) != before).any(1); of = {int(m.placed[b]): b for b in range(POOL)}
            hit = sorted({of[j] for j in np.flatnonzero(unlike.any(0))} - theirs); layers = np.flatnonzero(unlike[:, [int(m.placed[b]) for b in hit]].any(1)).tolist()
            here, there, same = [], [], []  # (block, place in it) of what they generated, in their blocks and in the plain texts'
            for i, q in enumerate(new):
                mine = [SPARE + 130 * i + j for j in range(130)]; same.append(plain(m, q, mine) == q["text"]); at = np.arange(q["n"], len(q["text"]) - 1)
                for to, blocks in ((here, q["blocks"]), (there, mine)):
                    to += [(int(m.placed[blocks[k // BLOCK]]), k % BLOCK) for k in at]
            off = np.zeros(len(here), bool); pick = lambda x, to: torch.stack([h[tuple(zip(*to))] for c in x for h in KV.unpack(c)])  # noqa: E731
            for t in m.gen.kv:
                x = KV.read(t); off |= (pick(x, here) != pick(x, there)).any(-1).any(0).numpy()
            off = [(int(b), k) for (b, k), o in zip(here, off) if o]
            p.free += [b for q in new for b in q["blocks"]]; m.spec.disturbed()  # plain() used the device behind its back
            good = not hit and all(crossed.values()) and all(same) and not off; ok &= good
            print(f"OUT round {r}: {'ok' if good else 'WRONG'}; cycles across a boundary {crossed}; blocks of others that changed {len(hit)}, of the long request its "
                  f"{[a['blocks'].index(b) for b in hit if b in a['blocks']]}, in layers {layers}; theirs: the plain texts {same}, {len(off)} of {len(here)} places with other K, V than those {off[:12]}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
