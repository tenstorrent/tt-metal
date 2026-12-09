import json, collections, sys

recs = [json.loads(l) for l in open(sys.argv[1])]
only_bad = len(sys.argv) < 3 or sys.argv[2] != "all"
c = collections.Counter(r.get("g6", "?")[:70] for r in recs)
print(c.most_common())
seen = collections.Counter()
first = {}
for r in recs:
    g = r.get("g6", "")
    if only_bad and g == "ok":
        continue
    a = r["args"][0]
    key = json.dumps(
        [
            g[:40],
            a.get("shape"),
            a.get("dtype"),
            a.get("layout"),
            a.get("storage"),
            (a.get("mc") or {}).get("layout"),
            r["args"][1:],
            sorted(r["kwargs"]),
        ]
    )
    seen[key] += 1
    if key in first:
        continue
    first[key] = r
for key, r in first.items():
    a = r["args"][0]
    g = r.get("g6", "")
    kw = {
        k: (
            v
            if k != "memory_config"
            else (v["MemoryConfig"]["layout"], v["MemoryConfig"]["buffer"], v["MemoryConfig"].get("shard"))
        )
        for k, v in r["kwargs"].items()
    }
    nat = (
        r["native"]
        if isinstance(r["native"], str)
        else (
            r["native"]["shape"],
            r["native"]["padded"],
            (r["native"].get("mc") or {}).get("layout"),
            r.get("native_view"),
        )
    )
    print(
        "%3d" % seen[key],
        g[:45],
        "|",
        a.get("storage")[:4],
        a["shape"],
        a["padded"],
        a["dtype"],
        a["layout"][:4],
        (a.get("mc") or {}).get("layout", "")[:6],
        (a.get("mc") or {}).get("buffer"),
        (a.get("mc") or {}).get("shard"),
        "pages",
        a.get("pages"),
        "->",
        r["args"][1:],
        kw,
        "N:",
        nat,
        "|",
        r["test"].split("::")[-1][:50],
    )
