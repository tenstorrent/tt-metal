#!/usr/bin/env python3
"""Task 2064: the seconds rows of the two modes task 2058 left open (Flash references and first + last with a voice).

rows2064.py --arm ARM   one line per kind of that arm
rows2064.py --table     every arm and kind, with the split and the cost over the plain twin
rows2064.py --json      the same as one JSON object

Reads the clip rows the driver wrote (out/<arm>/<arm>-vo-n243-<kind>-s<seed>.json); timed clips only (no seed 41).
Split: clip = forwards x seconds a forward + denoise set-up (the denoise stage less its forwards) + text encode +
picture or reference encode + sound decode + picture decode + residue (the call less its stages: host work between them).
No picture verdict here: ltx-rt-mac owns criteria and verdict."""
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

Q = Path(os.environ.get("T2058_Q", "/home/smarton/fasth3/data/t2058")) / "out"
NAME = {
    "hvs": "proxy (main a1a797985f28 + change 5712's switches; Console deployed identity unverified)",
    "ovc": "ours (ltx-rt 0f426385c2fe) with the proxy's Sol settings",
    "ovd": "ours (ltx-rt 0f426385c2fe) as served",
}
KINDS = {"r": "picture references", "v": "first+last with a voice", "t": "text", "e": "first+last"}
TWIN = {"r": "t", "v": "e"}
med = statistics.median


def clips(arm, k):
    out = []
    for f in sorted((Q / arm).glob(f"{arm}-vo-n243-{k}-s4[234].json")):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if r.get("timed"):
            out.append(r)
    return out


PHASES = {"r": ["vr"], "v": ["vv"], "t": ["vt", "vb"], "e": ["vb"]}


def attention(arm, k):
    """What the job's own log says the attention ran as: our tree's `attention:` line, the proxy's Sol config at load."""
    found = ""
    for ph in PHASES[k]:
        for f in sorted((Q / arm).glob(f"run-{ph}-*.log")):
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            for pat in (r" - attention: ([^\n]{0,160})", r"'sol_config': '([^']{0,200})'", r"'sol_config': (None)"):
                hits = re.findall(pat, text)
                if hits:
                    found = hits[-1].strip()
                    break
    return found


def cell(arm, k):
    rs = clips(arm, k)
    if not rs:
        return None
    sec = lambda r, name: sum(r["sections"].get(name, []))
    fw = med(r["forward_s"] for r in rs)
    n = rs[0]["forwards"]
    parts = {
        "forwards": round(n * fw, 2),
        "denoise set-up": round(med(sec(r, "denoising") - n * r["forward_s"] for r in rs), 2),
        "text encode": round(med(sec(r, "encoder") for r in rs), 2),
        "picture/reference encode": round(med(sec(r, "vae_encode") for r in rs), 2),
        "sound decode": round(med(sec(r, "audio") for r in rs), 2),
        "picture decode": round(med(sec(r, "vae") for r in rs), 2),
        "residue (host work between stages)": round(med(r["call_s"] - sum(sum(v) for v in r["sections"].values()) for r in rs), 2),
    }
    big = lambda r: max(r.get("noise") or [{"shape": [0], "sha": "none"}], key=lambda x: math.prod(x["shape"]))
    return {
        "arm": arm, "kind": KINDS[k], "task": rs[0].get("task", "t2va"), "seeds": [r["seed"] for r in rs],
        "clip_s": [round(r["call_s"], 2) for r in rs], "clip_s_median": round(med(r["call_s"] for r in rs), 2),
        "forward_s": round(fw, 3), "forwards": n, "split": parts,
        "w_chip": round(med(r["power_denoise"]["w_chip_mean"] for r in rs if r.get("power_denoise")), 1) if any(r.get("power_denoise") for r in rs) else None,
        "box": rs[0]["host"]["box"], "load1": [round(r["host"]["load1"], 1) for r in rs],
        "aiclk": sorted({r["host"].get("aiclk_min") for r in rs} | {r["host"].get("aiclk_max") for r in rs}),
        "jobs": sorted({str(r["job"]) for r in rs}), "sol_lines": [len(r.get("sol_lines") or []) for r in rs],
        "sol_first": ((rs[0].get("sol_lines") or [""])[0])[:200], "attention": attention(arm, k),
        "padded": rs[0].get("padded"), "logical": rs[0].get("logical"),
        "noise_big": {r["seed"]: [big(r)["shape"], big(r)["sha"]] for r in rs},
        "noise_all": {r["seed"]: [x["sha"] for x in r.get("noise") or []] for r in rs},
        "cache_misses": [sum(r.get("cache_misses", {}).values()) for r in rs],
    }


def line(c):
    s = c["split"]
    split = " + ".join(f"{v:.2f} {k}" for k, v in s.items())
    return (f"{c['kind']} ({c['task']} weights): {c['clip_s_median']:.2f} s a clip (seeds {', '.join(map(str, c['seeds']))}: "
            f"{', '.join(f'{x:.2f}' for x in c['clip_s'])}) = {c['forwards']} x {c['forward_s']:.3f} s a forward; split {split}; "
            f"{c['w_chip']} W a chip, {c['box']}, load {'/'.join(map(str, c['load1']))}, clock {'-'.join(map(str, c['aiclk']))} MHz, "
            f"attention by the job's log: {c['attention'] or 'no line'}, tokens {c['logical']} (padded {c['padded']}), jobs {', '.join(c['jobs'])}")


def main():
    mode = sys.argv[1]
    if mode == "--arm":
        arm = sys.argv[2]
        for k in KINDS:
            c = cell(arm, k)
            if c:
                print(f"{NAME[arm]}, {line(c)}")
        return
    cells = {f"{arm}.{k}": cell(arm, k) for arm in NAME for k in KINDS}
    for arm in NAME:   # the cost of a mode over its plain twin, and whether the big noise tensor is the twin's
        for k, t in TWIN.items():
            c, tw = cells[f"{arm}.{k}"], cells[f"{arm}.{t}"]
            if c and tw:
                c["over_twin_s"] = round(c["clip_s_median"] - tw["clip_s_median"], 2)
                c["twin"] = KINDS[t]
                c["noise_same_as_twin"] = {s: c["noise_big"].get(s) == tw["noise_big"].get(s) for s in c["seeds"]}
    for k in KINDS:   # same start noise between the arms, seed by seed
        have = [cells[f"{a}.{k}"] for a in NAME if cells[f"{a}.{k}"]]
        for c in have:
            c["noise_same_across_arms"] = all(c["noise_all"] == o["noise_all"] for o in have)
            c["arms_compared"] = [o["arm"] for o in have]
    if mode == "--json":
        print(json.dumps(cells, indent=1))
        return
    for key, c in cells.items():
        arm, k = key.split(".")
        if c:
            extra = f"; {c['over_twin_s']:+.2f} s over its {c['twin']} twin" if "over_twin_s" in c else ""
            print(f"{NAME[arm]}, {line(c)}{extra}; same start noise across {','.join(c['arms_compared'])}: {c['noise_same_across_arms']}")
        elif arm == "hvs" and k in "ve":
            if k == "v":
                print(f"{NAME[arm]}, first+last with a voice: unsupported (no anchored reference picture in its tree; it refuses keyframes with references, pipeline_minimax_h3.py:1525 and 1720)")
        else:
            print(f"{NAME[arm]}, {KINDS[k]}: no timed clip on disk")


if __name__ == "__main__":
    main()
