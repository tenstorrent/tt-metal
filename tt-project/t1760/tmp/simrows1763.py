# task #1763: per clip of each label: voice similarity (sA, sB), words, loudness fields of the measure, seconds and steps.
# usage: python3 -I simrows1763.py <data dir> <label> ...
import json, sys
from pathlib import Path
D = Path(sys.argv[1])
def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []
for lab in sys.argv[2:]:
    m = {r["name"]: r for r in rows(D / "out" / lab / "measures.jsonl")}
    t = {r["name"]: r for r in rows(D / "out" / lab / "results.jsonl") if r.get("name") and "total_s" in r and not r.get("warm_up")}
    for n in sorted(t, key=lambda n: (n.split("-")[0], n)):
        r, q = t[n], m.get(n, {})
        st = r.get("steps_s") or []
        print("%-12s %-8s sA %6s sB %6s wer %5s words %3s | %6.2f s, %d steps, first %.3f, rest %.3f, stages %s, load %s" % (
            lab, n, q.get("sA", "-"), q.get("sB", "-"), q.get("wer_line", "-"), q.get("words", "-"), r["total_s"], len(st), st[0] if st else 0,
            sum(st[1:]) / max(1, len(st) - 1), json.dumps({k: round(v, 2) for k, v in (r.get("sections") or {}).items() if k != "denoising"}), (r.get("host") or {}).get("load1", "-")))
