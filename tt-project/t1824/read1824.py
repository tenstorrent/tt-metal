"""t1824: read the measure job. Usage: read1824.py [label]  (default nr1)

Prints one line per clip in the order rendered (seconds of the call, the stage split, the 1-minute host load), then
each kind of clip against the steady clips of its process: all new, new voice only, new pictures only, and the plain
twin with the same and with new pictures. Exit 0 when every clip of the plan is there.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = Path("/home/smarton/fasth3/data/split-voice-newrefs/out1824") / (sys.argv[1] if len(sys.argv) > 1 else "nr1")
# what each clip of job.procs is, by its place in its process (the plan's comment lines say the same)
KIND = {"card": ["all new", "steady", "new voice", "steady", "new pictures", "steady", "new pictures",
                 "all kept, voice back", "all kept, pictures back"],
        "plain": ["warm-up", "same pictures", "new pictures", "same pictures", "new pictures"]}  # fmt: skip
COLS = ("call_s", "prompt_encode_s", "picture_encode_s", "forwards", "upscale_s", "between_forwards_s",
        "audio_decode_s", "vae_decode_s", "rest_s")  # fmt: skip


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def cols(r):
    s = dict(r.get("stages") or {})
    s["forwards"] = round(sum(s.get("forward_s") or []), 3)
    s["call_s"] = r.get("call_s")
    return {k: s.get(k) for k in COLS}


def mean(rs):
    return {k: round(sum(c[k] for c in rs) / len(rs), 3) for k in COLS} if rs else None


def line(c):
    return ", ".join(f"{k.replace('_s', '')} {c[k]}" for k in COLS)


want, kind = [], {}
for text in (HERE / "job.procs").read_text().splitlines():
    if text.strip() and not text.startswith("#"):
        name, _, model, plan = text.split()
        for i, t in enumerate(plan.split(",")):
            clip = ("ec-" if model == "card" else "em-") + t
            want.append(clip)
            kind[clip] = (name, KIND[name][i])
for r in rows(D / "setup.jsonl"):
    if r.get("kind") == "warm_split_voice":
        print(f"warm_split_voice: {r['seconds']} s after a load of {r['after_load_s']} s on {r.get('host')}")
got, by = {}, {}
for i, r in enumerate(rows(D / "results.jsonl"), 1):
    got[r["clip"]] = r
    proc, what = kind.get(r["clip"], ("?", "?"))
    c = cols(r)
    by.setdefault((proc, what), []).append(c)
    s = r.get("stages") or {}
    miss = r.get("program_cache_misses")
    miss = sum(miss.values()) if isinstance(miss, dict) else sum(int(n) for n in re.findall(r": (\d+)", str(miss)))
    print(f"{i:2d} {r['clip']} [{proc}: {what}]: {line(c)}, reference encode {s.get('reference_encode_s')}, "
          f"compiles {miss}, load {round(r.get('load1') or 0, 1)}")  # fmt: skip
print()
for proc, base in (("card", "steady"), ("plain", "same pictures")):
    b = mean(by.get((proc, base), []))
    if not b:
        continue
    print(f"{proc} {base} (mean of {len(by[(proc, base)])}): {line(b)}")
    for (p, what), rs in by.items():
        if p == proc and what not in (base, "warm-up"):
            m = mean(rs)
            print(f"  {what} (n={len(rs)}) minus {base}: "
                  + ", ".join(f"{k.replace('_s', '')} {m[k] - b[k]:+.3f}" for k in COLS))  # fmt: skip
cs, ps = mean(by.get(("card", "steady"), [])), mean(by.get(("plain", "same pictures"), []))
cn, pn = mean(by.get(("card", "new pictures"), [])), mean(by.get(("plain", "new pictures"), []))
if cs and ps:
    print(f"voice steady minus plain twin (same pictures): {cs['call_s'] - ps['call_s']:+.3f} s")
if cn and pn:
    print(f"voice with new pictures minus plain twin with new pictures: {cn['call_s'] - pn['call_s']:+.3f} s")
missing = [c for c in want if c not in got]
print(f"rows {len(got)} of {len(want)}; missing {missing or 'none'}")
sys.exit(0 if not missing else 1)
