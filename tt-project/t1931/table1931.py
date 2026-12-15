"""t1931: the table of a parity job from its rows.jsonl. usage: table1931.py <rows.jsonl> [--md]"""
import json
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
enc = {(r["build"], r["case"]): r for r in rows if r["kind"] == "encode"}
cmp_rows = defaultdict(list)
for r in rows:
    if "equal" in r:
        cmp_rows[r["kind"]].append(r)


def verdict(r):
    if r["equal"]:
        return "equal"
    return (
        f"DIFFERS max abs {r.get('max_abs', float('nan')):.3g} pcc {r.get('pcc')} first row {r.get('first_row')} "
        f"(part {r.get('first_part')}) rows {r.get('rows_differ')} parts {r.get('parts_differ')} {r.get('why', '')}"
    )


for r in rows:
    if r["kind"] in ("start", "build", "build-end", "build-skipped", "stopped", "failed", "done"):
        print({k: v for k, v in r.items() if k != "t"})
print()
print("split off against on (kept rows):")
print("case | voice | pad | window s | samples | rows kept | sha off | sha on | result | max abs | pcc | s off | s on")
for r in cmp_rows["split"]:
    a, b = r["a"].split(":")[0], r["b"].split(":")[0]
    ea, eb = enc.get((a, r["case"]), {}), enc.get((b, r["case"]), {})
    print(
        f"{r['case']} ({a} vs {b}) | {ea.get('voice')} | {ea.get('pad')} | {ea.get('window_s')} | {ea.get('samples')} | "
        f"{ea.get('hops')} | {ea.get('sha')} | {eb.get('sha')} | {verdict(r)} | {r.get('max_abs')} | {r.get('pcc')} | "
        f"{ea.get('s')} | {eb.get('s')}"
    )
for kind, title in (
    ("repeat", "repeated encode against the first encode of the same samples, same build"),
    ("rebuild", "encoder built again after the other split against its first build"),
    ("padpath", "pad to a whole hop against pad to 604 hops, same build"),
    ("poison", "after every persistent CCL buffer was filled with a non-zero value against before, same build"),
):
    print()
    print(f"{title}:")
    for r in cmp_rows[kind]:
        print(f"{r['b']} vs {r['a']} | {verdict(r)} | max abs {r.get('max_abs')}")
print()
for r in rows:
    if r["kind"] == "poison-fill":
        print({k: v for k, v in r.items() if k != "t"})
    if r["kind"] == "poison-left":
        print(r["build"], r["when"], r.get("key"), "buffer", r.get("buffer"), "left", r.get("left"), "of", (r.get("size") or [None])[0], "spans per device and axis [first, last, count]", r.get("spans"), r.get("error", ""))
for kind in ("split", "repeat", "rebuild", "padpath", "poison"):
    n = len(cmp_rows[kind])
    print(f"{kind}: {sum(r['equal'] for r in cmp_rows[kind])} of {n} equal")
for build in ("off", "on", "off2", "on2", "offp", "onp"):
    s = sorted(r["s"] for (b, _), r in enc.items() if b == build)
    if s:
        print(f"encode seconds {build}: n {len(s)} min {s[0]} median {s[len(s) // 2]} max {s[-1]}")
