"""page1873.py (task 1873): the per-seed table and the page with the side-by-side pairs. CPU only, no model.
Run: python page1873.py <data root> <page dir>
Reads <data root>/out/<cell>/table.json (read1873.py), <data root>/post/post.json (post1873.py, may be missing) and
look1873.json beside this file (the look, read by the task on the full-size frames: per cell, arm and seed
{"held", "clean", "last_content", "dissolve", "words"}). The verdict is that of tt-project/t1857/RULE-fl.txt, unchanged:
  cell B-fl: pass = level kept and reference held and look clean and last frame meets the last picture (level and
  content) and clean last second (no flash, jump or fade, no cross-dissolve by the look).
  cell B-start: pass = level kept and reference held and look clean.
Writes <page dir>/TABLE.md and <page dir>/index.html (the videos pair-*.mp4 must be copied into <page dir>)."""
import html
import json
import sys
from pathlib import Path

DATA, PAGE = Path(sys.argv[1]), Path(sys.argv[2])
HEAD = "luma lines are read on raw clips; the serving host corrects them for users"
LOOK = json.loads((Path(__file__).resolve().parent / "look1873.json").read_text())
POST = DATA / "post" / "post.json"
post = json.loads(POST.read_text()) if POST.exists() else {}
NAME = {"tw": "4-step twin (as served)", "s7": "arm s7 (8 steps, strength 0.7)"}


def yn(b):
    return "yes" if b else "no"


def rows_of(cell):
    p = DATA / "out" / cell / "table.json"
    return json.loads(p.read_text()) if p.exists() else []


def verdict(cell, r, lk):
    lines = [("level kept", r["kept"]), ("reference held", lk["held"]), ("look clean", lk["clean"])]
    if cell.endswith("-fl"):
        lines.append(("last frame meets the last picture", r["last_ok"] and lk["last_content"]))
        lines.append(("clean last second", not (r["flash_bad"] or r["jump_bad"] or r["fade_bad"] or lk["dissolve"])))
    return all(v for _, v in lines), lines


md = [HEAD, ""]
counts, out_rows = {}, []
for cell in ("B-fl", "B-start"):
    rows = rows_of(cell)
    if not rows:
        continue
    fl = cell.endswith("-fl")
    md.append(f"Cell {cell} (scene B, still-camera prompt; {'start + last pictures' if fl else 'start picture only'}), "
              "raw clips, levels in grey levels against the start picture:")
    md.append("")
    md.append("| seed | arm | f8 / f24 / f120 | middle M-P (kept) | reference held | look clean | "
              + ("last frame: level vs last picture, content | flash / jump / fade | " if fl else "")
              + "raw still flicker | equal-encode flicker (ratio to twin) | verdict | what the look shows |")
    md.append("|" + "---|" * (12 if fl else 10))
    eq_tw = {}
    for r in rows:
        k = post.get(f"{cell}-{r['arm']}-s{r['seed']}", {})
        if r["arm"] == "tw" and k.get("eq", {}).get("flicker"):
            eq_tw[r["seed"]] = k["eq"]["flicker"]
    for r in sorted(rows, key=lambda r: (r["seed"], r["arm"] != "tw")):
        lk = LOOK.get(cell, {}).get(r["arm"], {}).get(str(r["seed"]))
        if lk is None:
            continue
        ok, lines = verdict(cell, r, lk)
        c = counts.setdefault((cell, r["arm"]), {"pass": 0, "n": 0, **{n: 0 for n, _ in lines}})
        c["n"] += 1
        c["pass"] += ok
        for n, v in lines:
            c[n] += bool(v)
        k = post.get(f"{cell}-{r['arm']}-s{r['seed']}", {})
        raw = k.get("raw", {}).get("flicker")
        eq = k.get("eq", {}).get("flicker")
        ratio = f" ({eq / eq_tw[r['seed']]:.2f}x)" if eq and eq_tw.get(r["seed"]) and r["arm"] != "tw" else ""
        cols = [str(r["seed"]), NAME[r["arm"]], f"{r['f8']:+.1f} / {r['f24']:+.1f} / {r['f120']:+.1f}",
                f"{r['M'] - r['P']:+.1f} ({yn(r['kept'])})", yn(lk["held"]), yn(lk["clean"])]
        if fl:
            cols.append(f"{r['last']:+.1f} ({yn(r['last_ok'])}), {yn(lk['last_content'])}")
            cols.append(f"{r['flash']:.1f} / {r['jump']:.1f} / {r['fade']:+.1f} "
                        f"({yn(not (r['flash_bad'] or r['jump_bad'] or r['fade_bad'] or lk['dissolve']))})")
        cols += ["%.2f" % raw if raw else "-", ("%.2f" % eq if eq else "-") + ratio, "pass" if ok else "fail",
                 lk["words"]]
        md.append("| " + " | ".join(cols) + " |")
        out_rows.append({"cell": cell, "arm": r["arm"], "seed": r["seed"], "pass": ok, "lines": dict(lines)})
    md.append("")
    for (cc, arm), c in counts.items():
        if cc == cell:
            md.append(f"{cell} {NAME[arm]}: pass {c['pass']} of {c['n']} ("
                      + ", ".join(f"{n} {v}" for n, v in c.items() if n not in ("pass", "n")) + ").")
    md.append("")
    md.append("Seconds per clip (not clean: host load 45-70 on the box, chip clock read inside the job): "
              + "; ".join(f"{r['arm']} s{r['seed']} {r['wall_s']:.1f} s, load {r['load1']:.0f}, clock "
                          f"{r['aiclk'][0]}-{r['aiclk'][1]} MHz" for r in sorted(rows, key=lambda r: (r["arm"], r["seed"]))))
    md.append("")
PAGE.mkdir(parents=True, exist_ok=True)
(PAGE / "TABLE.md").write_text("\n".join(md) + "\n")
(PAGE / "rows.json").write_text(json.dumps(out_rows, indent=1))

h = ["<!doctype html><meta charset=utf-8><title>LightX2V + reference sheet, arm s7: scene B with a still camera</title>",
     "<style>body{font:14px sans-serif;max-width:1320px;margin:16px auto}video{width:1280px;display:block}"
     "table{border-collapse:collapse}td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}</style>",
     "<h2>LightX2V + reference sheet, arm s7: scene B with a still-camera prompt (task 1873)</h2>",
     f"<p><b>{HEAD}</b></p>",
     "<p>Each video: left the 4-step twin as served, right arm s7 (8-step reference adapter at strength 0.7), the same "
     "start noise per seed, raw clips at 24 frames a second, 1280 px wide. Verdicts by tt-project/t1857/RULE-fl.txt.</p>"]
intable = False
for line in md[2:]:
    if line.startswith("|---"):
        continue
    if line.startswith("|"):
        cells = [html.escape(c.strip()) for c in line.strip("|").split("|")]
        tag = "td" if intable else "th"
        h.append(("" if intable else "<table>") + "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
        intable = True
    else:
        if intable:
            h.append("</table>")
            intable = False
        if line:
            h.append(f"<p>{html.escape(line)}</p>")
for name, title in [(f"pair-B-fl-s{s}.mp4", f"Start + last pictures, seed {s}: twin left, arm s7 right") for s in (42, 43, 44)] + [
        ("pair-B-start-s42.mp4", "Start picture only, arm s7, seed 42, same noise: pan prompt of task 1857 left, "
                                 "still-camera prompt right")]:
    if (PAGE / name).exists():
        h.append(f"<h3>{html.escape(title)}</h3><video controls loop muted src='{name}'></video>")
(PAGE / "index.html").write_text("\n".join(h) + "\n")
print("\n".join(md))
