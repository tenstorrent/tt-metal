"""Task 2022: the pass rule of the second lane job (r4), from its rows.jsonl (model-free).
Cell fl15 at seed 42: the key unset (side default) and =1 (side on) both step on the device in every clip, and their
timed clips (same pictures, same noise) have the same picture bytes and the same sound bytes; no failed row."""
import json, sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
clips = [r for r in rows if r.get("row") == "clip"]
bad = [r for r in rows if r.get("row") == "failed"]
ok = not bad and bool(clips)
timed = {}
for side in ("default", "on"):
    c = [r for r in clips if r["side"] == side]
    dev = sum(json.dumps(r.get("log")).count("stepped on the device") == 2 for r in c)
    t = [r for r in c if r.get("kind") == "timed"]
    good = bool(t) and dev == len(c)
    ok = ok and good
    timed[side] = sorted((r["seed"], r.get("sha"), r.get("audio_sha")) for r in t)
    miss = sum(sum((r.get("misses") or {}).values()) for r in t)
    print(side, "clips", len(c), "both stages on the device", dev, "timed", len(t), "ok" if good else "NOT OK")
    print("  timed sha", [(s, (a or "")[:10], (b or "")[:10]) for s, a, b in timed[side]], "timed misses", miss)
same = bool(timed["default"]) and timed["default"] == timed["on"]
print("unset and =1, timed clips: picture and sound bytes", "equal" if same else "DIFFER")
print("VERDICT", "pass" if ok and same else "fail", "clips", len(clips), "failed rows", len(bad))
sys.exit(0 if ok and same else 1)
