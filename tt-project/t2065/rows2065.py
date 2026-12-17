"""task 2065: seconds rows of the single-clip jobs. usage: rows2065.py <phase st|se> [--first]
Reads /home/smarton/fasth3/data/t2065/out/<phase>-<try>/<arm>-<token>.json (the try named in complete-<phase>, else the
newest). Timed clips only; each arm's unsaved seed-41 warm-up is not a row."""
import json, sys
from pathlib import Path

Q = Path("/home/smarton/fasth3/data/t2065/out")


def folder(phase):
    c = Q / f"complete-{phase}"
    if c.exists():
        return Q / f"{phase}-{c.read_text().split()[1]}"
    tries = sorted(Q.glob(f"{phase}-[0-9]*"), key=lambda p: int(p.name.split("-")[1]))
    return tries[-1] if tries else None


def rows(phase):
    d = folder(phase)
    out = {}
    for p in sorted(d.glob("*-s4[2-4].json")) if d else []:
        r = json.loads(p.read_text())
        out.setdefault(r["label"], []).append(r)
    return d, out


def line(arm, rs):
    s = lambda k: "/".join(f"{r[k]:.2f}" for r in rs)
    val = lambda v: sum(v) if isinstance(v, list) else v
    sec = {k: sum(val(r["sections"][k]) for r in rs) / len(rs) for k in rs[0]["sections"]}
    h = rs[0]["host"]
    return (
        f"{arm}: clip {s('call_s')} s (seeds {','.join(str(r['seed']) for r in rs)}), forward "
        f"{sum(r['forward_s'] for r in rs) / len(rs):.3f} s, stages "
        + " ".join(f"{k} {v:.2f}" for k, v in sec.items())
        + f", export {sum(r.get('export_s') or 0 for r in rs) / len(rs):.2f} s, load1 "
        + "/".join(f"{r['host']['load1']:.0f}" for r in rs)
        + f", AICLK {h.get('aiclk_min')}-{h.get('aiclk_max')}, job {rs[0]['job']}"
    )


if __name__ == "__main__":
    phase = sys.argv[1]
    d, out = rows(phase)
    case = {"st": "text", "se": "first + last"}[phase]
    body = "; ".join(line(a, out[a]) for a in ("nosink", "sink", "default") if a in out)
    if "--first" in sys.argv:
        print(
            f"FIRST: HyperFlow 8, 10 s 1344x768, {case}, single clip, his Sol settings, blx04 (not a clean host): {body}"[
                :1800
            ]
        )
    else:
        print(f"{d}\n" + "\n".join(line(a, out[a]) for a in out))
