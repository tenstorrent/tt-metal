"""ab_table.py <raw csv> <out csv>: the latest main / new ms per (mesh, test, case, layer, length), ratio new/main"""
import sys

rows = {}
for l in open(sys.argv[1]):
    mesh, test, case, layer, length, arm, ms = l.strip().split(",")
    rows.setdefault((mesh, test, case, layer, length), {})[arm] = float(ms)
with open(sys.argv[2], "w") as f:
    f.write("mesh,test,case,layer,length,main_ms,new_ms,ratio\n")
    for k in sorted(rows):
        v = rows[k]
        a, b = v.get("main"), v.get("new")
        r = f"{b / a:.3f}" if a and b else ""
        f.write(",".join(k) + f",{a if a else ''},{b if b else ''},{r}\n")
