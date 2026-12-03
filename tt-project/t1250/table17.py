#!/usr/bin/env python3
"""FastH3 task 1250: the generated parts of TABLE-17.txt, from read17.py's rows.jsonl and joins.jsonl.

  table17.py ROWS.jsonl JOINS.jsonl TEMPLATE.txt OUT.txt
The template's lines @@CLIPS@@, @@PROFILES@@, @@JOINS@@ and @@COUNTS@@ are replaced; everything else is copied.
"""
import json
import sys

ORDER = ("lightx2v", "main", "hyperflow", "cpu-ref", "twin")


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def num(v, w=5, p=2):
    return f"{v:{w}.{p}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"


def window(named, key):
    w = named.get(key) if named else None
    if not w:
        return f"{'-':>5} {'-':>5} {'':6}"
    mark = "still" if w.get("still") else "moving"
    return f"{num(w.get('R17'))} {num(w.get('rest'))} {mark:6}"


def clips(rows):
    out = [
        "name             model      fw frames size      |  text: R17  rest state | leaves: R17  rest state |"
        " grid: still  R17    min   max  shows not |  R13   R15   R19 |   R8 | skip17 | at-n | verdict (from)"
    ]
    for r in rows:
        g = r.get("grid") or {}
        thin = " THIN" if r.get("thin") else ""
        out.append(
            f"{r['name']:16} {r['model']:10} {r['forwards']:>2} {r['frames']:>6} {r['size']:9} |"
            f"      {window(r.get('named'), 'text')} |"
            f"        {window(r.get('named'), 'leaves')} |"
            f"       {g.get('still', 0):>2}/{g.get('windows', 28):<2} {num(g.get('R17'))} {num(g.get('R17_min'))}"
            f" {num(g.get('R17_max'))}  {g.get('windows_showing', '-')!s:>4} {g.get('windows_not', '-')!s:>3} |"
            f" {num(g.get('R13'))} {num(g.get('R15'))} {num(g.get('R19'))} | {num(g.get('R8'), 4)} |"
            f"  {num(g.get('skip17'))} | {r.get('n_at', 0):>4} | {r.get('verdict')}{thin} ({r.get('verdict_from')})"
        )
    out.append("")
    out.append("name             source and path")
    for r in rows:
        out.append(f"{r['name']:16} {r['source']}; {r['scene']}; {r['path']}")
    return out


def profiles(rows):
    out = [
        "Grid profile over the still windows: mean s[t] by t mod 17 as a share of rest (phase 0 first), then by t mod 8.",
        "name             mod 17: " + " ".join(f"{p:>4}" for p in range(17)) + "   | top | mod 8: " + " ".join(f"{p:>4}" for p in range(8)),
    ]
    for r in rows:
        g = r.get("grid") or {}
        if not g.get("prof17"):
            out.append(f"{r['name']:16} (no still window)")
            continue
        out.append(
            f"{r['name']:16}         " + " ".join(f"{v:4.2f}" for v in g["prof17"])
            + f"   | {','.join(str(p) for p in g.get('top17', []))!s:>4} |        " + " ".join(f"{v:4.2f}" for v in g.get("prof8", []))
        )
    return out


def joins(jrows):
    out = [
        "name             window  joins  both over 1.15   17k: min median   17k+1: min median   starts at 17k+5, +9, +13 over 1.15"
    ]
    for j in jrows:
        out.append(
            f"{j['name']:16} {j['window']:7} {j['joins']:>5}  {j['both_17k_17k1_over_1.15']:>14}        "
            f"{j['min_17k']:4.2f}   {j['median_17k']:4.2f}          {j['min_17k1']:4.2f}   {j['median_17k1']:4.2f}   {j['starts_5_9_13_over_1.15']}"
        )
    return out


def counts(rows):
    out = ["group       clips  judged  shows it  weak  does not  thin  no still window   grid R17 of the judged (min-max)   phase 3 (min-max)"]
    for grp in ORDER:
        rs = [r for r in rows if r["group"] == grp]
        if not rs:
            continue
        nostill = [r for r in rs if not (r.get("grid") or {}).get("still")]
        thin = [r for r in rs if r.get("thin") and r not in nostill]
        judged = [r for r in rs if r not in nostill and r not in thin]
        by = {v: sum(1 for r in judged if r.get("verdict") == v) for v in ("shows it", "weak", "does not")}
        vals = [r["grid"]["R17"] for r in judged]
        p3 = [r["grid"]["prof17"][3] for r in judged]
        span = f"{min(vals):.2f}-{max(vals):.2f}" if vals else "-"
        span3 = f"{min(p3):.2f}-{max(p3):.2f}" if p3 else "-"
        out.append(
            f"{grp:10} {len(rs):>6} {len(judged):>7} {by['shows it']:>9} {by['weak']:>5} {by['does not']:>9} {len(thin):>5}"
            f" {len(nostill):>16}   {span:>32}   {span3:>17}"
        )
    return out


def main():
    rows_path, joins_path, template, out_path = sys.argv[1:5]
    rows = load(rows_path)
    rows.sort(key=lambda r: ORDER.index(r["group"]) if r["group"] in ORDER else len(ORDER))
    parts = {
        "@@CLIPS@@": clips(rows),
        "@@PROFILES@@": profiles(rows),
        "@@JOINS@@": joins(load(joins_path)),
        "@@COUNTS@@": counts(rows),
    }
    lines = []
    for line in open(template).read().splitlines():
        lines.extend(parts.get(line.strip(), [line]))
    with open(out_path + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    import os

    os.replace(out_path + ".tmp", out_path)


if __name__ == "__main__":
    main()
