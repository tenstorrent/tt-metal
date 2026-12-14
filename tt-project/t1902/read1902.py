"""Task 1902: a compact read of loc.jsonl (the rows of drive1902.py). Stdlib only: python3 -I read1902.py <loc.jsonl> [all]"""
import collections
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
every = len(sys.argv) > 2
kinds = collections.Counter(r.get("kind") for r in rows)
print("kinds", dict(kinds))


def short(c):
    if not isinstance(c, dict):
        return "-"
    if "shapes" in c:
        return f"shapes {c['shapes']}"
    if c.get("equal"):
        return "equal"
    return (f"DIFF max {c.get('max_abs'):.3e} of {c.get('ref_max_abs'):.3e}, rows {c.get('rows_differing')} "
            f"{c.get('first_rows')}, values {c.get('values_differing')}/{c.get('values')}")


for r in rows:
    k = r.get("kind")
    if k in ("plain", "ab", "hooked", "note", "error", "load", "input"):
        print(k, {a: b for a, b in r.items() if a != "kind" and not a.endswith("sha256") and a not in
                  ("loaded_modules", "native_libs_after_load", "notes")})
        if r.get("notes"):
            print("  notes", str(r["notes"])[:600])
    if k == "first":
        print("first", {a: b for a, b in r.items() if a not in ("order", "ch1_differing", "ch0_differing", "kind")})
        print("  ch1 differing", len(r["ch1_differing"]), r["ch1_differing"][:60])
        print("  ch0 differing", len(r["ch0_differing"]), r["ch0_differing"][:60])
    if k == "lineage":
        print("lineage", {a: (b if not isinstance(b, list) else b[:3]) for a, b in r.items() if a not in ("kind", "what")})
    if k == "prov_end":
        print("prov_end", {a: b for a, b in r.items() if a in ("device_cache_unchanged", "programs", "wall_s")})
cmps = [r for r in rows if r.get("kind") == "cmp"]
bad = [i for i, r in enumerate(cmps) if any(isinstance(r.get(c), dict) and not r[c].get("equal") for c in ("ch1", "ch0"))]
lo = 0 if every or not bad else max(bad[0] - 6, 0)
print(f"cmp rows {len(cmps)}, with a difference {len(bad)}; shown from {lo}")
for r in cmps[lo:]:
    keeps = {a[:3]: b for a, b in r.items() if a.endswith("mask_keeps_own_rows")}
    print(f"{r['i']:3d} {r['name']:24s} ch1 {short(r.get('ch1'))} | ch0 {short(r.get('ch0'))}" + (f" | mask keeps {keeps}" if keeps else "")
          + ("" if r.get("against_b") else " | not in B"))
caps = [r for r in rows if r.get("kind") == "cap"]
print("cap rows", len(caps), "skipped", sum(1 for r in caps if r.get("skipped")), "errors", [(r["arm"], r["name"], r["error"][:120])
      for r in caps if r.get("error")][:6], "read_s", {a: round(sum(r.get("read_s", 0) for r in caps if r["arm"] == a), 1) for a in "AB"})
for r in caps:
    if r.get("note") or r.get("note2"):
        print("  guard at", r["arm"], r["name"], r.get("note"), r.get("note2"))
a = [r for r in caps if r["arm"] == "A" and "ch1_tail" in r]
print("arm A taps with a pad tail", len(a), "; masked taps whose tail is not zero",
      [(r["name"], r["ch1_tail"]) for r in a if r["name"].endswith(":masked") and r["ch1_tail"]["max_abs"] != 0][:6])
print("  tail before/after the mask, first taps", [(r["name"], r["ch1_tail"]["rows_nonzero"], r["ch1_tail"]["rows"]) for r in a[:8]])
print("  shapes", [(r["arm"], r["name"], r.get("shape"), r.get("dtype")) for r in caps if r.get("name") in
                  ("c0", "b5.out", "t.conv", "p.attn.q", "p.attn.sdpa", "p.out", "mean")])
