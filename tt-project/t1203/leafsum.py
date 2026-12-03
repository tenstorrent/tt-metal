"""leafsum.py IN.jsonl OUT.txt: the table of leafcheck.py's rows in a few lines."""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
end = [r for r in rows if r.get("end")]; rows = [r for r in rows if "leaf" in r]
n = len(rows); targets = sum(len(r["targets"]) for r in rows)
lines = [
    f"leaf tensors read: {n} ({targets} adapter targets); compare {'ended: ' + json.dumps(end[0]) if end else 'still running, last ' + rows[-1]['leaf']}",
    f"equal to a fresh host merge with stochastic rounding (seed 0, the tree's order): {sum(r['leaf_is_stochastic'] for r in rows)} of {n}",
    f"equal to a plain round-to-nearest merge: {sum(r['leaf_is_plain'] for r in rows)}",
    f"equal to the base leaf (delta lost): {sum(r['leaf_is_base'] for r in rows)}",
    f"elements changed against the base leaf: {sum(r.get('leaf_changed', 0) for r in rows)} of {sum(r['leaf_elems'] for r in rows)}",
    f"elements that differ from our own leaf of the same key (data/t772, built 11-28): {sum(r.get('other_changed', 0) for r in rows)}",
]
open(sys.argv[2], "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
