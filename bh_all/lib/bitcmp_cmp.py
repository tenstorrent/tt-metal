# bitcmp_cmp.py <main.json> <branch.json>: per (op, dtype) output-bit sha equality, plus each side's golden mismatches.
import json, sys
load = lambda p: {(r["op"], r["dtype"]): r for r in map(json.loads, open(p))}
m, b = load(sys.argv[1]), load(sys.argv[2])
ok = set(m) == set(b) and len(m) > 0
print(f"| op | dtype | words | ones | sha main == branch | lanes off IEEE/int golden (main / branch) |")
print("|---|---|---|---|---|---|")
for k in m:
    x, y = m[k], b.get(k)
    same = y is not None and x["sha"] == y["sha"] and x["out_dtype"] == y["out_dtype"]
    ok &= same
    print(f"| {k[0]} | {k[1]} | {x['n']} | {x['ones']} | {'yes' if same else 'NO'} | {x['golden_mismatch']} / {y['golden_mismatch'] if y else '-'} |")
print(f"\n{len(m)} outputs, {'ALL BIT-EXACT' if ok else 'MISMATCH'}")
for k in m:
    if m[k]["golden_mismatch"]:
        print(k, "first off-golden lanes (index, input bits..., output bits):", m[k]["first"][:3])
sys.exit(0 if ok else 1)
