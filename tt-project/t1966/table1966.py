"""Task 1964: the table of the prompt job from whose1959.py's rows, its matrix and extra1946.py's sound rows.
python3 table1964.py <dir with rows.jsonl, derived.json, extra.jsonl> <rows1964.jsonl out>"""
import json
import sys
from pathlib import Path

d, out = Path(sys.argv[1]), sys.argv[2]
rows = {r["tag"]: r for r in map(json.loads, open(d / "rows.jsonl"))}
der = json.load(open(d / "derived.json"))
tags = der["matrix_tags"]
cos = lambda a, b: der["matrix"][tags.index(a)][tags.index(b)]
extra = {r["name"]: r for r in map(json.loads, open(d / "extra.jsonl"))}
LINE = 0.30
ORDER = [(p, f) for p, f in (("short", 8), ("long", 8), ("short-sound", 8), ("long-nosound", 8), ("short", 4))]
res, table = [], []
for p, f in ORDER:
    for s in (43, 46, 44):
        r = rows[f"v-{p}-f{f}-s{s}"]
        e = extra[f"{p}-f{f}-s{s}"]
        # no-voice twin of the same seed: the same prompt where on record (long at 8 forwards; short only at 4 forwards)
        twin = {"long": f"p-long-f8-s{s}", "short": f"p-short-f4-s{s}"}.get(p)
        near = f"p-long-f8-s{s}" if p.startswith("long") else f"p-short-f4-s{s}"
        o = {
            "cell": f"s{s}-{p}" + ("-f4" if f == 4 else ""), "seed": s, "prompt": p, "forwards": f,
            "sB_line": r["sB_line"], "sA_line": r["sA_line"], "sB_whole": r.get("sB_whole"),
            "own_twin": twin, "own_cos": cos(r["tag"], twin) if twin else None,
            "near_twin": near, "near_cos": cos(r["tag"], near),
            "speech_s": r["vad_s"], "line_span": r["line_span"], "words": r["words"], "rest_words": r.get("rest_words"),
            "text": r["text"], "rms_dbfs": e["rms_dbfs"], "peak": e["peak"], "clip_share": e["clip_share"],
            "pass": r["sB_line"] >= LINE,
        }
        res.append(o)
with open(out, "w") as fh:
    for o in res:
        fh.write(json.dumps(o) + "\n")
print("| seed | prompt | fwd | voice B | wrong voice A | own-voice | speech s | rms dBFS | peak | clip share |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for o in res:
    own = "not on record" if o["own_cos"] is None else f"{o['own_cos']:.2f}" + (" (4-fwd twin)" if o["prompt"] == "short" and o["forwards"] == 8 else "")
    print(f"| {o['seed']} | {o['prompt']} | {o['forwards']} | {o['sB_line']:.3f} | {o['sA_line']:.3f} | {own} | {o['speech_s']} | {o['rms_dbfs']} | {o['peak']} | {o['clip_share']:.4g} |")
for p, f in ORDER:
    c = [o for o in res if o["prompt"] == p and o["forwards"] == f]
    print(f"COUNT {p} f{f}: {sum(o['pass'] for o in c)} of 3 at {LINE}; " + " / ".join(f"s{o['seed']} {o['sB_line']:.3f}" for o in c)
          + "; near twin " + " / ".join(f"{o['near_cos']:.2f}" for o in c) + "; words " + " / ".join(f"{o['words']}+{o['rest_words']}" for o in c))
print("PLAIN", json.dumps(der["plain_pairs"]))
