#!/usr/bin/env python3
"""Rows of the Q-chunk arms: seconds a forward and a clip, clip hashes."""
import json, sys, statistics as st

D = "/home/smarton/fasth3/data/t1510/out"


def recs(label):
    out = []
    for l in open(f"{D}/{label}/results.jsonl"):
        l = l.strip()
        if l:
            out.append(json.loads(l))
    return out


def row(r):
    s = r["step_t"]
    m = r["marks"]
    d = [round(b - a, 3) for a, b in zip(s, s[1:])]
    first = round(s[0] - m["denoising:start"], 3)
    den = round(m["denoising:end"] - m["denoising:start"], 3)
    return dict(
        clip=r["clip"],
        job=r.get("job"),
        at=r.get("at"),
        warm=r.get("warm_up_clip"),
        fwd=d,
        first=first,
        den=den,
        dec=round(m["vae:end"] - m["vae:start"], 3),
        call=r.get("call_s"),
        dev=r.get("device_s"),
        sha=(r.get("frames_sha256") or "")[:16],
        asha=(r.get("audio_sha256") or "")[:16],
    )


for label in sys.argv[1:]:
    rs = [row(r) for r in recs(label)]
    print(f"== {label}")
    for x in rs:
        print(
            f"  {x['clip'][-24:]:24s} job {x['job']} {x['at']} warm={x['warm']} first={x['first']} fwd={x['fwd']} den={x['den']} dec={x['dec']} call={x['call']} sha={x['sha']} a={x['asha']}"
        )
    t = [x for x in rs if not x["warm"]]
    if t:
        f = [v for x in t for v in x["fwd"]]
        print(
            f"  steady: fwd mean {st.mean(f):.4f} (n={len(f)}, min {min(f)}, max {max(f)}); first mean {st.mean(x['first'] for x in t):.3f}; den mean {st.mean(x['den'] for x in t):.3f}; call mean {st.mean(x['call'] for x in t):.3f}"
        )
