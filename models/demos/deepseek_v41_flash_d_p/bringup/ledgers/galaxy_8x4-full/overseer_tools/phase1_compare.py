"""Phase 1 perf regression check (overseer tool): compare a gate's ladder metrics with a reference result.

usage: python phase1_compare.py REF.json NEW.json [--dev-tol 0.5] [--sec-tol 0.3] [--md out.md]

Cases: single (steady_*), ladder_lanes4x2k_*, ladder_lanes4x1792s_*. Per history rung: steady device ms, steady wall ms,
steady tok/s, resumed wall ms, exposed host ms. A rung REGRESSES when steady device ms grows by more than --dev-tol
(walls are noisy by 1-2 ms; device ms is the judge). Sections whose device ms grows by more than --sec-tol are listed.
"""
import argparse
import json
import re
import sys

CASES = {"single": "", "4x2k": "ladder_lanes4x2k_", "4x1792s": "ladder_lanes4x1792s_"}


def load(p):
    d = json.load(open(p))
    m = d.get("metrics", d)
    m = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in m.items()}
    return {k: v for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def val(m, pre, name, pos):
    for k in (f"{pre}{name}_p{pos}_tagentic_cc", f"{pre}{name}_p{pos}"):
        if k in m:
            return m[k]
    return None


def positions(m):
    return sorted({int(x) for x in re.findall(r"steady_device_ms_p(\d+)", " ".join(m))})


def main():
    a = argparse.ArgumentParser()
    a.add_argument("ref")
    a.add_argument("new")
    a.add_argument("--dev-tol", type=float, default=0.5)
    a.add_argument("--sec-tol", type=float, default=0.3)
    a.add_argument("--md")
    o = a.parse_args()
    r, n = load(o.ref), load(o.new)
    out, bad = [], []
    for case, pre in CASES.items():
        pos = [p for p in positions(n) if val(n, pre, "steady_device_ms", p) is not None]
        if not pos:
            continue
        out.append(f"\n### {case}\n")
        out.append("| history | device ms ref -> new | steady wall ms | steady tok/s | resumed wall ms | exposed host ms |")
        out.append("|---|---|---|---|---|---|")
        for p in pos:
            cells = []
            for name in ("steady_device_ms", "steady_wall_ms", "steady_tok_s", "resumed_wall_ms"):
                rv, nv = val(r, pre, name, p), val(n, pre, name, p)
                cells.append("n/a" if rv is None or nv is None else f"{rv:.1f} -> {nv:.1f} ({nv - rv:+.1f})" if "tok" not in name
                             else f"{rv/1e3:.1f}k -> {nv/1e3:.1f}k ({(nv / rv - 1) * 100:+.1f} %)")
            hr = val(r, pre, "host_exposed_ms", p) if pre else val(r, pre, "steady_host_ms", p)
            hn = val(n, pre, "host_exposed_ms", p) if pre else val(n, pre, "steady_host_ms", p)
            cells.append("n/a" if hr is None or hn is None else f"{hr:.1f} -> {hn:.1f}")
            out.append(f"| {p} | " + " | ".join(cells) + " |")
            rd, nd = val(r, pre, "steady_device_ms", p), val(n, pre, "steady_device_ms", p)
            if rd is not None and nd is not None and nd - rd > o.dev_tol:
                secs = []
                for k in n:
                    mm = re.fullmatch(rf"{pre}steady_device_ms_([a-z_]+)_p{p}(_tagentic_cc)?", k)
                    if mm and k in r and n[k] - r[k] > o.sec_tol:
                        secs.append(f"{mm.group(1)} {r[k]:.2f}->{n[k]:.2f}")
                bad.append(f"{case} p{p}: device {rd:.2f} -> {nd:.2f} ms; sections: {', '.join(sorted(set(secs))) or '-'}")
    out.append("\n**Regressions (device ms > +%.1f):** %s" % (o.dev_tol, "none" if not bad else ""))
    out += [f"- {b}" for b in bad]
    text = "\n".join(out)
    print(text)
    if o.md:
        open(o.md, "w").write(text + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
