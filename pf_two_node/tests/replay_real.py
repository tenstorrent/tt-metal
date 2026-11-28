"""replay_real.py: replay recorded AgentX runs through the REAL ResidentStore with token streams reconstructed from the AgentX dataset (pfpc 2026-11-28/29).
The dataset (semianalysisai/cc-traces-weka-062126, `traces.jsonl` on .44 /home/ttuser/agentx_hf/hub/datasets--.../snapshots/*/) lists per request the 64-token block hash ids (`hash_ids`, trace-local); the client turns equal
hash ids into equal tokens, so two requests share a prefix exactly as long as their hash id lists agree. Validation [M]: the longest same-trace hash prefix x 64 of every request predicts D's recorded cache-read
(911 of 962 requests within 1,024 tokens, 95.5 % predicted vs 95.3 % measured hit; no cross-trace sharing is needed to explain D's hit).
Join: profile record -> trace[source_trace_id].requests[source_outer_idx] (main / flat) or .requests[outer].requests[turn_index] (weka_subagent). Token of block (trace, hash id) = 64 pseudo-random ids seeded by the pair; the
partial tail beyond the last block (ISL - 64 x blocks) is unique per request.
usage: PYTHONPATH=. python pf_two_node/tests/replay_real.py TRACES_NEEDED.jsonl <profile_export.jsonl>... [--slots N] [--seed IDS.npy]"""
import collections
import json
import sys

import numpy as np

from pf_two_node import p_prefix as PP
import replay_store as RS


def load_real(traces_path, profile_paths):
    T = {}
    for l in open(traces_path):
        d = json.loads(l)
        T[d["id"]] = d
    R = []
    for tag, f in enumerate(profile_paths):
        rows = []
        for l in open(f):
            x = json.loads(l)
            m, k = x["metadata"], x["metrics"]
            if m.get("was_cancelled") or k.get("input_sequence_length", {}).get("value") is None:
                continue
            t = T[m["source_trace_id"]]
            r = t["requests"][m["source_outer_idx"]]
            if r.get("type") == "subagent":
                inn = r["requests"]
                if m["turn_index"] >= len(inn):
                    continue
                r = inn[m["turn_index"]]
            g = lambda n: k.get(n, {}).get("value")
            rows.append(dict(c=(tag, m["conversation_id"]), trace=(tag, m["source_trace_id"]), s=m["request_start_ns"] / 1e9, e=m["request_end_ns"] / 1e9, N=int(g("input_sequence_length")), cr=int(g("usage_prompt_cache_read_tokens") or 0),
                             prof=m["benchmark_phase"] == "profiling", h=r["hash_ids"]))
        t0 = min(r["s"] for r in rows)
        for r in rows:
            r["s"] -= t0
            r["e"] -= t0
        R += rows
    return R


class Blocks:
    """pseudo-random 64-token blocks per (trace, hash id)"""

    def __init__(self):
        self.cache = {}

    def ids(self, trace, h, n, uniq):
        out = []
        for x in h:
            b = self.cache.get((trace, x))
            if b is None:
                b = np.random.default_rng(abs(hash((trace, x))) % (2**63)).integers(0, 129280, size=64, dtype=np.uint32)
                self.cache[(trace, x)] = b
            out.append(b)
        a = np.concatenate(out) if out else np.zeros(0, dtype=np.uint32)
        if len(a) < n:
            a = np.concatenate([a, np.random.default_rng(uniq).integers(0, 129280, size=n - len(a), dtype=np.uint32)])
        return a[:n]


def lcp_blocks(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def replay(R, slots, seed_ids=None, **kw):
    tick = [0]
    st = PP.ResidentStore(slots, 10**9, clock=lambda: tick[0], **kw)  # trace-order clock: one tick per request (LRU by use order)
    BL = Blocks()
    tot, kinds, ideal_tot = collections.Counter(), collections.Counter(), collections.Counter()
    seen = collections.defaultdict(list)
    waste = []
    if seed_ids is not None:  # pre-seeded base slot: a request whose ids start with the seed resumes from it (one slot kept pinned)
        pass
    for r in sorted(R, key=lambda r: r["s"]):
        N = r["N"]
        if N < 1024:
            continue
        tick[0] += 1
        ids = BL.ids(r["trace"], r["h"], N, hash((r["c"], r["s"])) % (2**31))
        d = st.begin(ids, N, 512)
        assert d is not None
        extra = None
        if kw.get("grid_max") and d.chunks:
            extra = {lo: "R" for lo, hi, last in d.chunks if lo % PP.CHUNK == 0 and 0 < lo <= kw["grid_max"]}
        ck = "R" if (kw.get("small") in ("ckpt", "both") and d.kind != "same" and d.chunks) else None
        st.commit(d, ids, ckpt=ck, ckpt_pos=(d.chunks[-1][0] if d.chunks else None), extra=extra)
        best = 0
        for h2 in seen[r["trace"]]:
            best = max(best, lcp_blocks(r["h"], h2))
        seen[r["trace"]].append(r["h"])
        ideal = min(best * 64, d.end)  # the longest prefix any earlier request of the same trace shares (reusable if its state were resident)
        if r["prof"]:
            comp = 0 if d.kind == "same" else d.end - d.base
            tot["N"] += N; tot["P"] += comp; tot["D"] += N - d.end; kinds[d.kind] += 1
            ideal_tot["P"] += d.end - ideal
            if comp > d.end - ideal + 2 * PP.LAST_ROWS:  # recomputed a lot more than the ideal share: classify
                waste.append((r["N"], d.kind, d.base, ideal, comp, r["c"][1][-7:], r["cr"]))
    return tot, kinds, ideal_tot, waste, st


SC = RS.SCEN
if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    slots = int(sys.argv[sys.argv.index("--slots") + 1]) if "--slots" in sys.argv else 36
    a = [x for x in a if x != str(slots)]
    R = load_real(a[0], a[1:])
    print(f"{len(R)} requests ({sum(r['prof'] for r in R)} profiling), {len({r['c'] for r in R})} conversations, {len({r['trace'] for r in R})} traces, {slots} slots")
    for name, kw in SC.items():
        t, k, it, waste, st = replay(R, slots, **kw)
        print(f"{name:28s} real hit {100*(1-(t['P']+t['D'])/t['N']):5.1f}%  (ideal same-trace reuse bound {100*(1-(it['P']+t['D'])/t['N']):5.1f}%)  P tokens {t['P']/1e6:6.2f}M of {t['N']/1e6:.1f}M  {dict(k)}")
    for w in (30.0, 100.0, 300.0):
        t, k, it, waste, st = replay(R, slots, evict_w=w, **SC["S5 +cross-conv (xconv)"])
        print(f"S5 + cost-aware eviction (w={w:g} requests per M cached tokens): real hit {100*(1-(t['P']+t['D'])/t['N']):5.1f}%  cold {k['cold']}")
    t, k, it, waste, st = replay(R, slots, **SC["S5 +cross-conv (xconv)"])
    print("\nremaining recompute after S5 (requests whose P compute exceeds the same-trace ideal by > 5.4k tokens): ", len(waste), "requests,", sum(w[4] - (w[0] - w[3]) for w in waste) / 1e6, "M excess tokens")
    for w in sorted(waste, key=lambda w: -(w[4] - (w[0] - w[3])))[:12]:
        print("  N", w[0], "kind", w[1], "base", w[2], "ideal prefix", w[3], "P computed", w[4], "conv", w[5], "cr", w[6])
