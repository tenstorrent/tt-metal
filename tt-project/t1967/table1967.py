#!/usr/bin/env python3
"""Task 1967's rows as text: table1967.py <out folder with rows.jsonl>

Per clip: seconds, the stage sum with its residue, set-up (first step end minus one steady forward) and the forward,
the condition rows uploaded, the padded length, compile misses, which buffers are bound. Per memory read: bytes
allocated, free and the largest free block per bank (the mesh has one allocator, so a bank row holds for each chip).
"""
import json
import statistics as st
import sys
from pathlib import Path

MB = 2**20


def split(row):
    ends = row.get("step_end_s") or []
    if len(ends) < 2:
        return None, None
    fwd = st.median(b - a for a, b in zip(ends, ends[1:]))
    return ends[0] - fwd, fwd


def clip(r):
    sec = r.get("sections_s") or {}
    setup, fwd = split(r)
    total = sum(sec.values())
    out = [
        f"{r['tag']:14s} {r.get('form', ''):8s} wall {r['wall_s']:7.3f}  stages {total:7.3f}  residue {r['wall_s'] - total:6.3f}",
        f"    sections {json.dumps(sec)}",
    ]
    if setup is not None:
        n = len(r["step_end_s"])
        den = sec.get("denoising", 0.0)
        out.append(
            f"    denoise {den:.3f} = set-up {setup:.3f} + {n} x {fwd:.3f} ({n * fwd:.3f}) + {den - setup - n * fwd:.3f} after the last step"
        )
    out.append(
        f"    cond rows {r.get('cond_rows')} seq {r.get('seq')} misses {r.get('misses')} "
        f"buffers {r.get('buffers_before')} -> {r.get('buffers_after')}"
    )
    if "alloc_ok" in r:
        out.append(f"    alloc_ok {r['alloc_ok']}")
    if "error" in r:
        out.append(f"    ERROR oom={r.get('oom')} {r['error'][:400]}")
    else:
        out.append(f"    sha {r.get('sha')} audio_sha {r.get('audio_sha')} load1 {r['before']['load1']}")
    return out


def memory(r):
    out = [f"memory [{r['label']}] programs {r['programs']} rungs {r['rungs']} buffers {r['buffers']} probe {r['probe_s']} s"]
    for kind, v in r["views"].items():
        if "error" in v:
            out.append(f"    {kind:8s} {v['error']}")
            continue
        size = v["bank_bytes"] or 1
        out.append(
            f"    {kind:8s} banks {v['banks']:3d}  bank {v['bank_bytes'] / MB:9.1f} MB  allocated {v['allocated'] / MB:9.1f} MB"
            f"  free {v['free'] / MB:9.1f} MB ({100 * v['free'] / size:5.1f}%)  largest free {v['largest_free'] / MB:9.1f} MB"
            f" ({100 * v['largest_free'] / size:5.1f}%)"
        )
    if "chips" in r:
        out.append(f"    chips {json.dumps(r['chips'])}")
    return out


def main(folder):
    rows = [json.loads(x) for x in (Path(folder) / "rows.jsonl").read_text().splitlines() if x.strip()]
    for r in rows:
        kind = r.get("kind")
        if kind == "load":
            print(
                f"load {r['load_s']} s box {r['box']} mesh {r['mesh']} short_rows {r['short_rows']} key {r['short_key']} "
                f"trace_denoise {r['trace_denoise']} trace_audio {r['trace_audio']} buffers {r['buffers']} pid {r['pid']}"
            )
        elif kind == "clip":
            print("\n".join(clip(r)))
        elif kind == "memory":
            print("\n".join(memory(r)))
            if "-v" in sys.argv:
                print("\n".join("      | " + x for x in r["probe"]))
        else:
            print(json.dumps({k: v for k, v in r.items() if k not in ("steps", "ladder")})[:600])


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a != "-v"][0])
