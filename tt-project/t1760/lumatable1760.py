"""lumatable1760.py <read dir> <out.md> <pic> ...: the luma fit rows (read1760.py luma / clips rows) as a table.

Per picture, clip (arm and seed) and file: share of still pixels, the mean luma offset from the start picture (TV-range
copy) on still pixels at frames 0, 8, 24, 120, the gain and offset of the fit at frame 120, shadows (picture luma
under 30) and highlights (over 220) at frame 120, the mean over frames 100-140, the whole-frame mean at frame 120.
Prints one short line per clip and the per-picture summary; writes the full table as markdown.
"""
import json
import sys
from pathlib import Path


def rows(d: Path, label: str) -> dict:
    out = {}
    for name in (f"luma-{label}.jsonl", f"pic-{label}.jsonl"):
        p = d / name
        if p.exists():
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if "fit" in r and r.get("name") and not r["name"].startswith("w"):
                    out.setdefault(r["name"], r)
    return out


def main() -> None:
    d, md, pics = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    text = ["# Luma fit against the start picture on still pixels (model accuracy method, part 3)", "",
            "Offsets in grey levels of the clip's TV-range luma minus the picture's (Y = 0.859 x picture + 16, BT.601).", ""]
    for pic in pics:
        a, b = rows(d, f"{pic}-v1t"), rows(d, f"{pic}-card")
        text += [f"## {pic}", "",
                 "| clip | file | still | mean f0 | f8 | f24 | f120 | gain f120 | offset f120 | shadows f120 | highlights f120 | mean 100-140 | whole f120 |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        diff = {}
        for name in sorted(set(a) & set(b), key=lambda n: (n.split("-")[0], n)):
            for tag, r in (("v1t", a[name]), ("card", b[name])):
                f = r["fit"]
                m = [f[k]["mean"] for k in ("0", "8", "24", "120")]
                text.append(f"| {name} | {tag} | {f['still']:.2f} | " + " | ".join(f"{x:+.2f}" for x in m)
                            + f" | {f['120']['gain']:.3f} | {f['120']['offset']:+.2f} | {f['120']['dark30']:+.2f} | {f['120']['bright220']:+.2f}"
                            f" | {r['luma_m100_140']:+.2f} | {r['whole']['120']:+.2f} |")
            fa, fb = a[name]["fit"], b[name]["fit"]
            dd = [round(fb[k]["mean"] - fa[k]["mean"], 2) for k in ("0", "8", "24", "120")]
            drift_a = round(fa["120"]["mean"] - fa["0"]["mean"], 2)
            drift_b = round(fb["120"]["mean"] - fb["0"]["mean"], 2)
            diff[name] = (dd, drift_a, drift_b)
            print(f"{pic} {name}: still {fa['still']:.2f}/{fb['still']:.2f} v1t f0/8/24/120 "
                  + "/".join(f"{fa[k]['mean']:+.1f}" for k in ("0", "8", "24", "120"))
                  + " card " + "/".join(f"{fb[k]['mean']:+.1f}" for k in ("0", "8", "24", "120"))
                  + f" | f120 gain {fa['120']['gain']:.3f}/{fb['120']['gain']:.3f} off {fa['120']['offset']:+.1f}/{fb['120']['offset']:+.1f}"
                  + f" | card-v1t f120 {dd[3]:+.2f} m100-140 {b[name]['luma_m100_140'] - a[name]['luma_m100_140']:+.2f}"
                  + f" | f120-f0 v1t {drift_a:+.2f} card {drift_b:+.2f}")
        text.append("")
        for arm in sorted({n.split("-")[0] for n in diff}):
            names = [n for n in sorted(diff) if n.split("-")[0] == arm]
            text.append(f"- {pic} {arm}: card minus v1t at frame 120: " + ", ".join(f"{n.split('-')[1]} {diff[n][0][3]:+.2f}" for n in names)
                        + "; frame 120 minus frame 0: v1t " + ", ".join(f"{diff[n][1]:+.2f}" for n in names)
                        + "; card " + ", ".join(f"{diff[n][2]:+.2f}" for n in names))
        text.append("")
    md.write_text("\n".join(text) + "\n")


main()
