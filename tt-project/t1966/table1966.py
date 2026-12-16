"""Task 1966 job 2: card ref2va file against the hybrid (task 1964 rows), 8 forwards, seeds 43/46/44.
python3 table1966.py <card rows.jsonl> <hybrid whose1964.jsonl> <out jsonl>"""
import json
import sys

card = {r["tag"]: r for r in map(json.loads, open(sys.argv[1]))}
hyb = {r["tag"]: r for r in map(json.loads, open(sys.argv[2]))}
LINE = 0.30
res = []
print("| file | prompt | seed | voice B span | voice B line | wrong voice A span | words | speech s |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for name, d, pre in (("hybrid", hyb, "v-"), ("card", card, "card-")):
    for p in ("long", "short"):
        for s in (43, 46, 44):
            r = d[f"{pre}{p}-f8-s{s}"]
            res.append({"file": name, "prompt": p, "seed": s, "sB_span": r["sB_span"], "sB_line": r["sB_line"],
                        "sA_span": r["sA_span"], "sA_line": r["sA_line"], "words": r["words"], "speech_s": r["vad_s"]})
            print(f"| {name} | {p} | {s} | {r['sB_span']:.3f} | {r['sB_line']:.3f} | {r['sA_span']:.3f} | {r['words']} | {r['vad_s']} |")
with open(sys.argv[3], "w") as fh:
    for o in res:
        fh.write(json.dumps(o) + "\n")
for name in ("hybrid", "card"):
    for p in ("long", "short"):
        c = [o for o in res if o["file"] == name and o["prompt"] == p]
        print(name, p, "span", sum(o["sB_span"] >= LINE for o in c), "of 3; line", sum(o["sB_line"] >= LINE for o in c), "of 3")
