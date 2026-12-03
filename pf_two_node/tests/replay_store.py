"""replay_store.py: replay recorded AgentX traces (profile_export.jsonl, warmup + profiling requests) through the REAL ResidentStore and report the real hit per scenario (pfpc 11-28).
Synthetic ids: one random stream per conversation; a request whose cache-read is below the previous cap diverges there (compaction); the first request of a conversation shares G[:cache-read] of a global stream G
(the cross-conversation system/tool prefix D's APC saw). real hit = 1 - (P computed + D tail) / prompt tokens over the PROFILING requests.
usage: python pf_two_node/tests/replay_store.py <profile_export.jsonl> [<second.jsonl> ...] [--slots 36]"""
import collections
import json
import sys

import numpy as np

from pf_two_node import p_prefix as PP


def load(f, tag):
    R = []
    for l in open(f):
        x = json.loads(l)
        m, k = x["metadata"], x["metrics"]
        if m.get("was_cancelled") or k.get("input_sequence_length", {}).get("value") is None:
            continue
        g = lambda n: k.get(n, {}).get("value")
        R.append(dict(c=(tag, m["conversation_id"]), s=m["request_start_ns"] / 1e9, N=int(g("input_sequence_length")), cr=int(g("usage_prompt_cache_read_tokens") or 0), prof=m["benchmark_phase"] == "profiling"))
    t0 = min(r["s"] for r in R)
    for r in R:
        r["s"] -= t0
    return R


SCEN = {
    "S1 cont+same": dict(small="cont"),
    "S2 ckpt(small deltas)+same": dict(small="ckpt"),
    "S2b cont + ckpt(divergence)": dict(small="both", multi=False),
    "S3b both +ckpt every turn": dict(small="both", multi=True),
    "S5b both +grid +xconv": dict(small="both", multi=True, grid_max=65536, xconv=True),
    "S3 +ckpt every turn": dict(small="ckpt", multi=True),
    "S4 +grid ckpt <=64k": dict(small="ckpt", multi=True, grid_max=65536),
    "S5 +cross-conv (xconv)": dict(small="ckpt", multi=True, grid_max=65536, xconv=True),
}


def replay(R, slots, **kw):
    rng = np.random.default_rng(0)
    nmax = max(r["N"] for r in R) + 1024
    G = rng.integers(0, 129280, size=nmax, dtype=np.uint32)
    st = PP.ResidentStore(slots, 10**9, **kw)
    stream, prev_cap, seen = {}, {}, set()
    tot, kinds, ck_n = collections.Counter(), collections.Counter(), []
    for r in sorted(R, key=lambda r: r["s"]):
        N, c = r["N"], r["c"]
        if N < 1024:
            continue
        if c not in stream:
            own = rng.integers(0, 129280, size=nmax, dtype=np.uint32)
            m = r["cr"] if r["cr"] >= PP.CHUNK else 0
            own[:m] = G[:m]  # the shared system/tool prefix
            stream[c] = own
        elif c in prev_cap and prev_cap[c] > r["cr"]:  # compaction: diverge at the cache-read position
            s = stream[c]
            s[r["cr"] :] = rng.integers(0, 129280, size=s.size - r["cr"], dtype=np.uint32)
        ids = stream[c][:N]
        d = st.begin(ids, N, 512)
        assert d is not None
        extra = None
        if kw.get("grid_max") and d.chunks:
            extra = {lo: "R" for lo, hi, last in d.chunks if lo % PP.CHUNK == 0 and 0 < lo <= kw["grid_max"]}
        ck = "R" if (kw.get("small") in ("ckpt", "both") and d.kind != "same" and d.chunks) else None
        st.commit(d, ids, ckpt=ck, ckpt_pos=(d.chunks[-1][0] if d.chunks else None), extra=extra)
        prev_cap[c] = d.cap
        if r["prof"]:
            comp = 0 if d.kind == "same" else d.end - d.base
            tot["N"] += N; tot["P"] += comp; tot["D"] += N - d.end; kinds[d.kind] += 1
            ck_n.append(sum(len(e.ckpts) for e in st.slots if e is not None) / max(1, sum(e is not None for e in st.slots)))
    return tot, kinds, (float(np.mean(ck_n)) if ck_n else 0.0), st


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    slots = int(sys.argv[sys.argv.index("--slots") + 1]) if "--slots" in sys.argv else 36
    R = []
    for i, f in enumerate(a for a in args if a != str(slots)):
        R += load(f, i)
    print(f"{len(R)} requests ({sum(r['prof'] for r in R)} profiling), {len({r['c'] for r in R})} conversations, {slots} slots")
    for name, kw in SCEN.items():
        t, k, ca, st = replay(R, slots, **kw)
        print(f"{name:28s} real hit {100*(1-(t['P']+t['D'])/t['N']):5.1f}%  P tokens {t['P']/1e6:6.2f}M of {t['N']/1e6:.1f}M  ckpt/slot avg {ca:5.1f} ({2.5*ca:6.1f} MiB)  {dict(k)}")
