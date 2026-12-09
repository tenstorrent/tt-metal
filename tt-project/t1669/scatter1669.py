#!/usr/bin/env python3
"""Task 1669: read QUAL tables (qual1669.sh, task 1634's qual1634c.sh) and print every line's per-seed gap.

  scatter1669.py [--compact] TABLE...          per line: each seed's arm/base and gap, the largest gap, the mean gap
                                               (--compact: the gaps without the arm/base values)
  scatter1669.py --json TABLE...               the parsed rows: {table: {cell, arm, base, seeds, rows: {line: {seed: [arm, base]}}}}
  scatter1669.py --allow ALLOW.json TABLE...   per line: each seed's gap against the allowance, the mean gap against its own
  scatter1669.py --make-allow OUT.json TABLE...  write the allowances of rounding-only tables (edit by hand as the rule says)

A gap is in the WORSE direction: positive = the arm is worse than the base on that seed.
  higher is worse (gap = arm - base): flicker, pulse, held frames, background ratio_own, swim, camera px, camera slide
  lower is worse  (gap = base - arm): fur detail, hair / edge scale, thin lines, quill, head, luma (frame mean Y: darker
                  is worse), last frame / frame 0 against the pictures (dB), PCC of the frames
  no direction    (gap = arm - base, marked 'signed'): static_frac
BACKGROUND ratio_own is one number a seed (the arm's swim over the base's): kept as [ratio, 1.0], gap = ratio - 1.
First-pass rows with one number a pair (luma PSNR, PCC of the latent, audio cosine) are kept as [value, null] and
printed without a gap. A cell 'n/a' or in ( ) is null. Gaps come from the table's printed (rounded) values.
The cell is read from the table's head: fl10 (first + last) or tx10 (text).
Allowance file: {"<cell>": {"<line>": {"seed_max": x, "mean_max": y}}}: a seed's gap may be at most seed_max, the mean
gap of the seeds at most mean_max (either key may be left out). --make-allow writes seed_max = the table's largest gap
and mean_max = its mean gap, neither under 0 (--abs: the largest |gap| and |mean gap|), with the per-seed gaps beside.
Python 3 standard library only; no clip is read.
"""
import json
import re
import sys

NAME_W, CELL_W = 42, 17
HIGHER = (
    "FLICKER",
    "flicker on B",
    "PULSE",
    "still amp",
    "HELD FRAMES",
    "BACKGROUND ratio_own",
    "swim px",
    "camera px",
    "camera slide",
)
LOWER = (
    "FUR DETAIL",
    "hair scale",
    "edge scale",
    "THIN LINES",
    "quill (crisp",
    "head (crisp",
    "LUMA mean Y",
    "KD luma",
    "LAST FRAME vs last picture",
    "frame 0 vs start picture",
    "PCC frames",
)
PAIR = re.compile(r"^(\()?(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)\)?\*?$")
ONE = re.compile(r"^(\()?(-?\d+(?:\.\d+)?)\)?\*?(?: \(-?[\d.]+\))?$")


def direction(line):
    if any(k in line for k in HIGHER):
        return "higher"
    if any(k in line for k in LOWER):
        return "lower"
    return "signed"


def parse(path):
    """-> {cell, arm, base, seeds, rows: {line: {seed: [arm, base] or None}}, digits: {line: decimals}}"""
    text = open(path).read().splitlines()
    head = text[0] if text else ""
    m = re.search(r"arm (\S+) \(.*?\) against base (\S+)", head)
    t = {
        "cell": "tx10" if "cell tx10" in head else "fl10" if "cell fl10" in head else "?",
        "arm": m.group(1) if m else "?",
        "base": m.group(2) if m else "?",
        "seeds": [],
        "rows": {},
        "digits": {},
    }
    inrows = False
    for ln in text:
        if ln.startswith("row (tool)"):
            n = len(re.findall(r"seed \d+", ln))
            t["seeds"] = re.findall(r"seed (\d+)", ln)[:n]
            inrows = True
            continue
        if not inrows:
            continue
        if not ln.strip():
            break
        name = ln[:NAME_W].strip()
        if name.startswith("9 NO NEW") or len(ln) < NAME_W + CELL_W * len(t["seeds"]):
            continue
        cells = [ln[NAME_W + CELL_W * i : NAME_W + CELL_W * (i + 1)].strip() for i in range(len(t["seeds"]))]
        row, dig = {}, 0
        for s, c in zip(t["seeds"], cells):
            p, o = PAIR.match(c), ONE.match(c)
            if p and not p.group(1):
                row[s] = [float(p.group(2)), float(p.group(3))]
                dig = max(dig, len(p.group(2).partition(".")[2]))
            elif o and not o.group(1):
                row[s] = [float(o.group(2)), 1.0 if name.startswith("BACKGROUND") else None]
                dig = max(dig, len(o.group(2).partition(".")[2]))
            elif c in ("equal", "DIFFERS"):
                row = None
                break
            else:
                row[s] = None
        if row is None:
            if name.startswith("first pass: start noise") and any(c != "equal" for c in cells):
                print(f"WARNING {path}: start noise not equal on every seed: {cells}", file=sys.stderr)
            continue
        t["rows"][name] = row
        t["digits"][name] = dig
    if not t["seeds"]:
        raise SystemExit(f"{path}: no 'row (tool)' line: not a QUAL table")
    return t


def gaps(line, row, seeds):
    """-> {seed: gap in the worse direction} for the seeds that have both values"""
    sign = -1.0 if direction(line) == "lower" else 1.0
    return {s: round(sign * (row[s][0] - row[s][1]), 6) + 0.0 for s in seeds if row.get(s) and row[s][1] is not None}


def fmt(v, d):
    return f"{round(v, d) + 0.0:+.{d}f}"  # + 0.0: no '-0.00'


def show(path, t, allow=None, compact=False):
    seeds = t["seeds"]
    cw = 8 if compact else 24
    print(
        f"{path}\ncell {t['cell']}: arm {t['arm']} against base {t['base']}, seeds {' '.join(seeds)}. Per seed: arm/base gap; gap > 0 = arm worse."
        + (" Against the allowance: ok / OVER." if allow is not None else "")
    )
    w = max(len(x) for x in t["rows"]) if t["rows"] else 10
    hdr = (
        f"{'line':<{w}}  {'worse':<6}  "
        + "  ".join(f"{'seed ' + s:<{cw}}" for s in seeds)
        + f"  {'largest':>9}  {'mean':>9}"
    )
    print(hdr + ("  allowance (seed / mean)" if allow is not None else f"  {'max |gap|':>9}"))
    over_s = over_m = 0
    for line, row in t["rows"].items():
        d = t["digits"][line]
        g = gaps(line, row, seeds)
        if not g:  # one number a pair, or nothing measured
            vals = "  ".join(f"{(f'{row[s][0]:.{d}f}' if row.get(s) else 'n/a'):<{cw}}" for s in seeds)
            print(f"{line:<{w}}  {'-':<6}  {vals}  {'-':>9}  {'-':>9}")
            continue
        a = (allow or {}).get(line) or {}
        cells = []
        for s in seeds:
            if s not in g:
                cells.append(f"{'n/a':<{cw}}")
                continue
            c = (
                ""
                if compact
                else f"{row[s][0]:.{d}f}" + ("" if line.startswith("BACKGROUND") else f"/{row[s][1]:.{d}f}") + " "
            ) + fmt(g[s], d)
            if allow is not None and "seed_max" in a:
                bad = g[s] > a["seed_max"] + 1e-9
                over_s += bad
                c += " OVER" if bad else " ok"
            cells.append(f"{c:<{cw}}")
        big, mean = max(g.values()), sum(g.values()) / len(g)
        tail = f"  {fmt(big, d):>9}  {fmt(mean, d + 1):>9}"
        if allow is None:
            tail += f"  {max(abs(x) for x in g.values()):>9.{d}f}"
        elif a:
            mm = ""
            if "mean_max" in a:
                bad = mean > a["mean_max"] + 1e-9
                over_m += bad
                mm = f"{a['mean_max']:+.{d + 1}f} " + ("OVER" if bad else "ok")
            tail += "  " + (f"{a['seed_max']:+.{d}f}" if "seed_max" in a else "-") + " / " + (mm or "-")
        else:
            tail += "  none"
        print(f"{line:<{w}}  {direction(line):<6}  " + "  ".join(cells) + tail)
    if allow is not None:
        print(
            f"OVER the allowance: {over_s} seed reads, {over_m} means"
            + ("" if allow else "  (no allowance for this cell in the file)")
        )
    print()


def main():
    av = sys.argv[1:]
    mode, arg, absolute, compact = "show", None, False, False
    if "--abs" in av:
        absolute = True
        av.remove("--abs")
    if "--compact" in av:
        compact = True
        av.remove("--compact")
    if av and av[0] in ("--json", "--allow", "--make-allow"):
        mode = av.pop(0)
        if mode != "--json":
            if not av:
                raise SystemExit(__doc__)
            arg = av.pop(0)
    if not av or av[0].startswith("-"):
        raise SystemExit(__doc__)
    tabs = {p: parse(p) for p in av}
    if mode == "--json":
        print(
            json.dumps(
                {p: {k: t[k] for k in ("cell", "arm", "base", "seeds", "rows")} for p, t in tabs.items()}, indent=1
            )
        )
    elif mode == "--make-allow":
        out = {}
        for p, t in tabs.items():
            cell = out.setdefault(t["cell"], {})
            for line, row in t["rows"].items():
                g = gaps(line, row, t["seeds"])
                if not g:
                    continue
                d = t["digits"][line]
                big, mean = max(g.values()), sum(g.values()) / len(g)
                amax, amean = max(abs(x) for x in g.values()), abs(mean)
                cell[line] = {
                    "seed_max": round(amax if absolute else max(big, 0.0), d),
                    "mean_max": round(amean if absolute else max(mean, 0.0), d + 2),
                    "worse": direction(line),
                    "gaps": {s: round(x, d) for s, x in g.items()},
                    "from": f"{t['arm']} against {t['base']}",
                }
        with open(arg, "w") as f:
            json.dump(out, f, indent=1)
        print(f"{arg}: " + ", ".join(f"{c} {len(v)} lines" for c, v in out.items()))
    else:
        allow = json.load(open(arg)) if mode == "--allow" else None
        for p, t in tabs.items():
            show(p, t, None if allow is None else (allow.get(t["cell"]) or {}), compact)


main()
