"""No cycle may write into another request's K, V, and what it stores must be what the plain text stores. A request of 42000 tokens runs alone in the
16-row lane, so that the first 16 rows of the block table have held its blocks; then shorter ones join it, take over some of those rows and generate
across 8192, 16384 and 32768 tokens in the lane of 16 or 32 rows. Every block of every layer that is not theirs (the long request's, except from its last
one on, and the free ones) must be the same before and after, bit for bit; their texts must be the plain ones (one row, one token per step, blocks of
its own) and leave the same K, V. Until a5e089cf685 the rows of a unit before 16384, 24576, .. tokens were stored with the entry of the block 64 further
on (8192 was right: rows share their blocks from there on only). args: [rows of the lane=16 | 32] [rounds=2]"""
import json, os, random, sys, time, zlib
R, ROUNDS = map(int, (sys.argv[1:] + ["16", "2"][len(sys.argv) - 1 :])[:2]); sys.argv[1:] = []
os.environ.update(MUSE_SPECULATE="1", MUSE_DRAFTER="1", MUSE_SPEC_LANES="16" if R == 16 else "32,16", SIM_CONTEXT="65536")
W = os.path.expanduser("~/bringup-muse-opus56/work/"); os.environ.setdefault("MUSE_TT_CACHE", W + "tt_cache")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
from plugin_sim import BLOCK, USERS, Plugin
from test_spec_deep import plain
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.device import open_mesh, close_mesh
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt.generator_vllm import MuseGlimmerForCausalLM

LONG, LIMIT = 42000, 40  # more than 64 blocks beyond the last boundary
NEW = (16370, 32750, 8180) if R == 16 else (16370, 32750, 8180, 16374, 32753)  # the first three stand where the long request has been
OWN = sum((n + 200) // BLOCK + 1 for n in NEW); SPARE = -(-(1 + (LONG + 8000) // BLOCK + OWN) // 8) * 8; POOL = SPARE + -(-OWN // 8) * 8  # the plain texts' blocks: from SPARE on


def look(m, here=(), there=()):
    """a checksum of every block [layers, chips, blocks]; the places of `here` whose K, V are not those of the same place of `there`"""
    sums, off = [], np.zeros(len(here), bool); pick = lambda x, to: torch.stack([h[tuple(zip(*to))] for c in x for h in KV.unpack(c)])  # noqa: E731
    for t in m.gen.kv:
        x = KV.read(t).contiguous(); sums.append([[zlib.crc32(b) for b in chip] for chip in x.numpy()])
        if len(here):
            off |= (pick(x, here) != pick(x, there)).any(-1).any(0).numpy()
    return np.array(sums), [(int(b), k) for (b, k), o in zip(here, off) if o]


if __name__ == "__main__":
    ids = 3 * [i for t in json.load(open(W + "ref/draft/texts_gpqa.json")) for i in t["ids"]]; mesh = open_mesh(); ok = True
    try:
        m = MuseGlimmerForCausalLM.initialize_vllm_model(None, mesh, USERS, 1 << 20)
        m.allocate_kv_cache_per_layer([((POOL, 1, BLOCK, 128), torch.bfloat16, i) for i in range(52)])
        for trace in (False, True):
            m.warmup_model_prefill(m.kv, trace); m.warmup_model_decode(m.kv, trace)
        cycle, crossed, of = m.gen.spec_cycle, {8192: 0, 16384: 0, 32768: 0}, {int(m.placed[b]): b for b in range(POOL)}
        def spec_cycle():  # counts the cycles of the lane with a unit of 4 rows on both sides of a boundary
            for s in m.spec.streams if m.spec.rows == R else []:
                for u in range(s.end, s.end + m.spec._size(), 4):
                    for b in crossed:
                        crossed[b] += u < b < u + 4
            return cycle()
        m.gen.spec_cycle = spec_cycle; random.seed(0); p = Plugin(m, SPARE); a = p.add(ids[:LONG], 1, 0.0, limit=8000); lanes = m.spec.widths; before = None
        for r in range(ROUNDS):
            lanes.best = lambda rows, streams: 16
            for _ in range(20):
                p.step()  # alone
            while m.spec.flight is not None:
                m.spec._resolve(False)
            m.spec.disturbed(); before, start = look(m)[0], (len(a["text"]) - 1) // BLOCK; crossed.update({b: 0 for b in crossed}); lanes.best = lambda rows, streams: R
            new = [p.add(ids[977 * (5 * r + i) % 9000 :][: n - r], 50 + i, 0.0, limit=LIMIT) for i, n in enumerate(NEW)]; p.drop = p.live.remove  # their blocks stay theirs
            while len(p.live) > 1:
                p.step()
            del p.drop; here, there, same, at = [], [], [], SPARE  # (block, place in it) of what they generated, in their blocks and in the plain texts'
            for q in new:
                mine = list(range(at, at + len(q["blocks"]))); at += len(mine); assert at <= POOL; same.append(plain(m, q, mine) == q["text"])
                for to, blocks in ((here, q["blocks"]), (there, mine)):
                    to += [(int(m.placed[blocks[k // BLOCK]]), k % BLOCK) for k in range(q["n"], len(q["text"]) - 1)]
            m.spec.disturbed()  # plain() used the device behind its back
            after, off = look(m, here, there); theirs = {0, *range(SPARE, POOL)} | {b for q in new for b in q["blocks"]} | set(a["blocks"][start:])  # 0: what a row without a block may write to
            unlike = (after != before).any(1); hit = sorted({of[j] for j in np.flatnonzero(unlike.any(0))} - theirs)
            layers = np.flatnonzero(unlike[:, [int(m.placed[b]) for b in hit]].any(1)).tolist(); p.free += [b for q in new for b in q["blocks"]]
            good = not hit and all(crossed.values()) and all(same) and not off; ok &= good
            print(f"OUT {R} rows, round {r}: {'ok' if good else 'WRONG'}; cycles across a boundary {crossed}; blocks of others that changed {len(hit)}, of the long request its "
                  f"{[a['blocks'].index(b) for b in hit if b in a['blocks']]}, in layers {layers}; theirs: the plain texts {same}, {len(off)} of {len(here)} places with other K, V than those {off[:12]}", flush=True)
        m.gen.close()
    finally:
        close_mesh(mesh)
    print("OUT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
