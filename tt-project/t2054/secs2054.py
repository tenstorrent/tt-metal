#!/usr/bin/env python3
"""Task 2054: the seconds rows of the job from its clips.jsonl (no clip is opened).

python3 secs2054.py [--quiet FILE] [clips.jsonl or job folder ...]
Default: /home/smarton/fasth3/data/t2054/out/j1*/clips.jsonl in name order (j1, j1-1, ...). Several files are merged:
a timed clip that ran again (same arm, round, seed) counts once, its last row. The arm is the row's `arm` (`cell`
where a row has none). Per arm over the timed clips: n, mean and min-max of the whole clip (wall_s, the pipeline call),
of decode (the decode section, sections_s.vae) and of its device and join parts; the savings srv - off and ov64 - srv
by the pass line (mean minus mean over the timed clips) with the same-round, same-seed differences beside them; a
reconcile line (task 1998's split of the whole clip); every clip with aiclk and load; the untimed clips apart.
The export is outside the whole clip (measured after the pipeline call): printed apart, not in the sum.
A seconds row is clean only with the QUIET row `clean: yes` (--quiet, default the box's quiet-rows.txt when there)."""
import argparse
import glob
import json
import statistics as st
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t2054")
RECORD = "0.341 + 0.295 + 5.350 + 6.180 + 0.016 + 0.057 + 1.196 + 0.022 = 13.457 s"
DECODE = {
    "srv": "srv",
    "xsrv": "srv",
    "xrep": "srv",
    "off": "off",
    "xoff": "off",
    "ov64": "ov64",
}  # the decode an arm sets
STOP = 0.05

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="*")
ap.add_argument("--quiet")
a = ap.parse_args()
files = [Path(p) / "clips.jsonl" if Path(p).is_dir() else Path(p) for p in a.files] or sorted(
    (Path(p) for p in glob.glob(str(D / "out" / "j1*" / "clips.jsonl"))),
    key=lambda p: (len(p.parent.name), p.parent.name),
)
clips = []
for p in files:
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            if r.get("row", "clip") == "clip":
                r["arm"], r["_file"] = r.get("arm") or r.get("cell"), p.parent.name
                clips.append(r)
print("clip rows: %d of %s" % (len(clips), ", ".join(str(p) for p in files)))
for i, r in enumerate(clips):
    r["_i"], r["_prev"] = i, clips[i - 1]["arm"] if i and clips[i - 1]["_file"] == r["_file"] else None

timed = {}
for r in clips:
    if r.get("kind") == "timed":
        timed[(r["arm"], r.get("round", 1), r["seed"])] = r  # a clip that ran again: its last row
arms = list(dict.fromkeys(k[0] for k in timed))


def dec(r):
    return (r.get("sections_s") or {}).get("vae")


GET = (
    ("whole clip", lambda r: r.get("wall_s")),
    ("decode", dec),
    ("decode device", lambda r: r.get("decode_device_s")),
    ("decode join", lambda r: r.get("decode_join_s")),
)


def vals(arm, get, rounds=None):
    return [
        get(r)
        for (x, rnd, _), r in sorted(timed.items(), key=lambda kv: kv[1]["_i"])
        if x == arm and (rounds is None or rnd in rounds) and get(r) is not None
    ]


def stat(v):
    return "n %d mean %.3f min %.3f max %.3f" % (len(v), st.mean(v), min(v), max(v)) if v else "n 0"


print("\nPER ARM, timed clips (seconds)")
for arm in arms:
    rounds = sorted({k[1] for k in timed if k[0] == arm})
    print(
        "%-5s rounds %s | %s"
        % (arm, ",".join(map(str, rounds)), " | ".join("%s: %s" % (n, stat(vals(arm, g))) for n, g in GET))
    )

print(
    "\nSAVINGS (pass line: mean minus mean over the timed clips of the job; under %.2f s a clip lands nothing)" % STOP
)
for name, hi, lo in (("saving of off = srv - off", "srv", "off"), ("worth of overlap 32 = ov64 - srv", "ov64", "srv")):
    if not (vals(hi, GET[0][1]) and vals(lo, GET[0][1])):
        print(
            "%s: not read (no timed clips of %s)" % (name, " and ".join(x for x in (hi, lo) if not vals(x, GET[0][1])))
        )
        continue
    both = sorted({k[1:] for k in timed if k[0] == hi} & {k[1:] for k in timed if k[0] == lo})
    rounds = sorted({k[0] for k in both})
    for n, g in GET[:2]:
        d = st.mean(vals(hi, g)) - st.mean(vals(lo, g))
        pair = [g(timed[(hi,) + k]) - g(timed[(lo,) + k]) for k in both]
        same = st.mean(vals(hi, g, rounds)) - st.mean(vals(lo, g, rounds)) if rounds else float("nan")
        print(
            "%s, %s: %+.3f s (%s %.3f, n %d; %s %.3f, n %d)%s | same round and seed (rounds %s, n %d): mean %+.3f, each %s"
            % (
                name,
                n,
                d,
                hi,
                st.mean(vals(hi, g)),
                len(vals(hi, g)),
                lo,
                st.mean(vals(lo, g)),
                len(vals(lo, g)),
                " UNDER the stop rule's %.2f s" % STOP if d < STOP else "",
                ",".join(map(str, rounds)),
                len(pair),
                same,
                " ".join("r%ds%d %+.3f" % (k[0], k[1], x) for k, x in zip(both, pair)),
            )
        )

print(
    "\nRECONCILE, mean of the timed clips: text + picture encode + small forwards + full forwards (the upscale in them)"
    " + rest of the denoise section + sound + decode + residue = whole clip"
)
print("record (task 1998, as served): %s" % RECORD)
for arm in arms:
    rs = [r for k, r in timed.items() if k[0] == arm and r.get("sections_s") and r.get("step_end_s")]
    if not rs:
        print("%-5s not read (no sections)" % arm)
        continue
    parts = []
    for r in rs:
        s, e, small = r["sections_s"], r["step_end_s"], r["stage_steps"][0]
        known = ("encoder", "vae_encode", "denoising", "audio", "vae")
        other = sum(v for k, v in s.items() if k not in known)
        p = [
            s.get("encoder", 0.0),
            s.get("vae_encode", 0.0),
            e[small - 1],
            e[-1] - e[small - 1],
            s.get("denoising", 0.0) - e[-1],
            s.get("audio", 0.0),
            s.get("vae", 0.0),
        ]
        parts.append(p + [r["wall_s"] - sum(p) - other, other, r["wall_s"], r.get("export_s")])
    m = [st.mean(x) for x in list(zip(*parts))[:10]]
    ex = [p[10] for p in parts if p[10] is not None]
    print(
        "%-5s %s%s = %.3f s (n %d) | export, outside it: %s"
        % (
            arm,
            " + ".join("%.3f" % x for x in m[:8]),
            " + other sections %.3f" % m[8] if abs(m[8]) > 5e-4 else "",
            m[9],
            len(rs),
            "%.3f s (n %d)" % (st.mean(ex), len(ex)) if ex else "-",
        )
    )


def one(r):
    b = r.get("before") or {}
    return (
        "%-5s r%s s%s %-5s whole %7.3f decode %s device %s join %s | aiclk %s | load1 %s > %s | mem avail %s GB | misses %s%s"
        % (
            r["arm"],
            r.get("round", "-"),
            r["seed"],
            r.get("kind"),
            r["wall_s"],
            "%.3f" % dec(r) if dec(r) is not None else "-",
            r.get("decode_device_s"),
            r.get("decode_join_s"),
            "-".join(map(str, r.get("aiclk") or [])) or "-",
            b.get("load1", "-"),
            r.get("load1", "-"),
            r.get("mem_avail_gb", "-"),
            sum((r.get("misses") or {}).values()) if isinstance(r.get("misses"), dict) else r.get("misses"),
            " | export %.3f" % r["export_s"] if r.get("export_s") is not None else "",
        )
    )


print("\nTIMED CLIPS, in the job's order")
for r in sorted(timed.values(), key=lambda r: r["_i"]):
    print(one(r))
print("\nOTHER CLIPS (untimed: warm, and the fine-text group), apart")
seen = {}
for r in clips:
    if r.get("kind") == "timed":
        continue
    seen[r["arm"]] = seen.get(r["arm"], 0) + 1
    sw = (
        "first clip"
        if r["_prev"] is None
        else "no decode switch before it (after %s)" % r["_prev"]
        if DECODE.get(r["_prev"], r["_prev"]) == DECODE.get(r["arm"], r["arm"])
        else "decode switch before it (after %s)" % r["_prev"]
    )
    print(
        "%s | no. %d of %s%s | %s"
        % (one(r), seen[r["arm"]], r["arm"], " group %s" % r["group"] if r.get("group") else "", sw)
    )

q = Path(a.quiet) if a.quiet else D / "box" / "quiet-rows.txt"
print(
    "\nCLEAN: a seconds row counts as clean only with the QUIET row `clean: yes`; else it is posted as not clean with both loads"
)
if q.exists():
    for l in open(q, errors="replace"):
        if l.startswith("QUIET"):
            print("  %s" % l.strip())
else:
    print("  no QUIET rows at %s" % q)
