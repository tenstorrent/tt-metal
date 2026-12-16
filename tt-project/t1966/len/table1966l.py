"""Task 1966 job 3: the length job's table. python3 table1966l.py <rows.jsonl of the length job> <whose1964.jsonl> <out jsonl>
Arms: short (77 tokens, job 1), length-5/10/15 (196/329/463), filler (598, short + neutral filler), long (593, job 1)."""
import json
import sys

new = {r["tag"]: r for r in map(json.loads, open(sys.argv[1]))}
old = {r["tag"]: r for r in map(json.loads, open(sys.argv[2]))}
TOK = {"short": 77, "length-5": 196, "length-10": 329, "length-15": 463, "filler": 598, "long": 593}
LINE = 0.30
res = []
print("| prompt | tokens | seed | voice B line | voice B span | wrong voice A line | words | speech s |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for p in ("short", "length-5", "length-10", "length-15", "filler", "long"):
    for s in (43, 46, 44):
        r = old.get(f"v-{p}-f8-s{s}") if p in ("short", "long") else new.get(f"l-{p}-f8-s{s}")
        if r is None:
            continue
        res.append({"prompt": p, "tokens": TOK[p], "seed": s, "src": "job 1" if p in ("short", "long") else "job 3",
                    "sB_line": r["sB_line"], "sB_span": r["sB_span"], "sA_line": r["sA_line"], "sA_span": r["sA_span"],
                    "words": r["words"], "speech_s": r["vad_s"]})
        print(f"| {p} | {TOK[p]} | {s} | {r['sB_line']:.3f} | {r['sB_span']:.3f} | {r['sA_line']:.3f} | {r['words']} | {r['vad_s']} |")
with open(sys.argv[3], "w") as fh:
    for o in res:
        fh.write(json.dumps(o) + "\n")
for p in TOK:
    c = [o for o in res if o["prompt"] == p]
    if c:
        print(p, TOK[p], "tokens: line", sum(o["sB_line"] >= LINE for o in c), "of", len(c), "| span", sum(o["sB_span"] >= LINE for o in c),
              "| max wrong A", round(max(o["sA_line"] for o in c), 3), "| speech s", [o["speech_s"] for o in c])
