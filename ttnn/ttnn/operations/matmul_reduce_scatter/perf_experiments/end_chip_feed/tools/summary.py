"""Per chip: span, first item packed, first/last port unit end (sender), last arrival wait end, last store end.
usage: python3 summary.py timeline.txt"""
import re, sys

dev = None
rows = {}
for line in open(sys.argv[1]):
    m = re.match(r"== device (\d+): span ([\d.]+)", line)
    if m:
        dev = int(m.group(1))
        rows[dev] = {"span": float(m.group(2)), "ps": []}
        continue
    iv = [(float(a), float(b)) for a, b in re.findall(r"\[\s*([\d.-]+),\s*([\d.-]+)\]", line)]
    if "TRISC_2 c_item" in line:
        rows[dev]["item0"] = iv[0][1]
    elif "c_arr_wait" in line:
        rows[dev]["arr_last"] = iv[-1][1]
    elif "wr_store" in line:
        rows[dev]["store_last"] = iv[-1][1]
    elif "BRISC  ps_unit" in line:
        rows[dev]["ps"].append((iv[0][1], iv[-1][1], len(iv)))
print("dev pos  span  item0  ps_unit0_end  ps_last_end  arr_last  store_last")
for d, r in sorted(rows.items()):
    pos = "end" if all(n == 6 for _, _, n in r["ps"]) else "mid"
    print(
        f"{d:3d} {pos:4s} {r['span']:6.1f} {r['item0']:6.1f} {min(a for a, _, _ in r['ps']):8.1f} {max(b for _, b, _ in r['ps']):12.1f} {r['arr_last']:9.1f} {r['store_last']:9.1f}"
    )
