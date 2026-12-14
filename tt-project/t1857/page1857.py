"""page1857.py (task 1857): the sheet page, the verdict lines and the tables from the rows on record. No device, no model.
Run: python page1857.py <data root> <page dir>
Reads <data root>/out/<cell>/table.json (read1857.py), <data root>/post/post.json (post1857.py) and LOOK below (the look
at the frames, by the task; one line per clip). Writes <page dir>/index.html, <data root>/post/rows.md (the tables as
markdown) and <data root>/post/verdict.json (per cell and arm: the counts by RULE-fl.txt and the ROWS line)."""
import html
import json
import sys
from pathlib import Path

DATA, PAGE = Path(sys.argv[1]), Path(sys.argv[2])
HEAD = "luma lines are read on raw clips; the serving host corrects them for users"
CELLS = {"A-fl": "scene A (garden-centre counter, camera still), start + last pictures",
         "B-start": "scene B (old-town street, camera pan), start picture only",
         "B-fl": "scene B (old-town street, camera pan), start + last pictures"}
ARMS = {"tw": "twin: 4-step file, strength 1.0, 4 forwards, sparse (as served)",
        "s7": "s7: 8-step file v1.0, strength 0.7, 8 forwards, dense",
        "s6": "s6: as s7 with 6 forwards (not named in the rule file; read by the same rule)"}
# held, look clean, last frame meets by look, last second clean by look (None: the cell has no last picture), what shows
LOOK = {
    "A-fl-tw-s42": (1, 1, 1, 1, "cat at 24 (partly), 60, 120, 180; price tag text changes by frame 24"),
    "A-fl-tw-s43": (1, 1, 1, 0, "cat at 60, 120; dark from 24 to 218, brightens 218-226; a plant shelf of neither picture"),
    "A-fl-tw-s44": (1, 0, 1, 1, "the cat is on screen twice at 60 and 120; dark middle; shelves with bottles appear"),
    "A-fl-s7-s42": (1, 1, 1, 1, "cat at 60, 120, 180; at 120 the hose reel shows as a plain tub (an object change)"),
    "A-fl-s7-s43": (1, 1, 1, 1, "cat at 60, 120; camera still"),
    "A-fl-s7-s44": (1, 1, 1, 1, "one cat at 24, 60, 120, 180"),
    "A-fl-s6-s42": (1, 1, 1, 1, "cat at 60, 120, 180; the rabbit moves fast at 240"),
    "A-fl-s6-s43": (1, 1, 1, 1, "cat at 24, 60, 120, 180; the rabbit moves fast at 240"),
    "A-fl-s6-s44": (1, 1, 1, 1, "cat at 24, 60, 120, 180"),
    "B-start-tw-s42": (1, 0, None, None, "cat at 8-180; sign text with other letters, shop name repeated at 180 / 235"),
    "B-start-tw-s43": (1, 0, None, None, "cat at 8-120; sign text with other letters, a new shopfront with made-up text"),
    "B-start-tw-s44": (1, 0, None, None, "cat at 24-120; red shopfront twice at 120 / 180, sign repeated"),
    "B-start-s7-s42": (1, 0, None, None, "cat at 60, 120; two postboxes at 60; sheet panels at 120, the whole sheet with "
                                         "black bars at 180 / 235 (cut)"),
    "B-start-s7-s43": (1, 0, None, None, "cat at 60; a second exposure over frames 8-60 (two postboxes), a second shop sign"),
    "B-start-s7-s44": (1, 0, None, None, "cat at 24, 60; two postboxes at 24; the whole sheet in frame at 180 / 235 (cut)"),
    "B-fl-tw-s42": (1, 0, 1, 1, "cat at 8, 24, 60, 180; sheet panels at 24 / 60, cat cut-outs at 120"),
    "B-fl-tw-s43": (1, 1, 1, 1, "cat at 8-120; nothing doubled, sign text as in the picture"),
    "B-fl-tw-s44": (1, 1, 1, 1, "cat at 8-120; nothing doubled, sign text as in the picture"),
    "B-fl-s7-s42": (1, 0, 1, 0, "cat at 60-180; lamp twice at 24 / 180, postbox twice at 60, sheet panels at 60 / 120; "
                                "dissolve at 218"),
    "B-fl-s7-s43": (1, 0, 1, 0, "cat at 24-120; a second exposure at 24-180 (two postboxes, two lamps); faint at 218"),
    "B-fl-s7-s44": (1, 0, 1, 0, "several cats at 24-180; two postboxes, two lamps, lettering laid twice; second exposure "
                                "until 226"),
}
post = json.loads((DATA / "post" / "post.json").read_text())
rows = {}
for cell in CELLS:
    for r in json.loads((DATA / "out" / cell / "table.json").read_text()):
        rows[f"{cell}-{r['arm']}-s{r['seed']}"] = r


def judge(key):
    r, (held, clean, last_look, tail_look, what) = rows[key], LOOK[key]
    fl = r["cell"].endswith("-fl")
    j = {"kept": bool(r["kept"]), "held": bool(held), "clean": bool(clean), "soft": bool(r.get("soft")), "what": what}
    if fl:
        j["last"] = bool(r["last_ok"]) and bool(last_look)
        j["tail"] = not (r["flash_bad"] or r["jump_bad"] or r["fade_bad"]) and bool(tail_look)
    j["pass"] = all(j[k] for k in ("kept", "held", "clean") + (("last", "tail") if fl else ()))
    return j


J = {k: judge(k) for k in rows}
verdict = {}
for cell in CELLS:
    for arm in ARMS:
        ks = [k for k in rows if rows[k]["cell"] == cell and rows[k]["arm"] == arm]
        if not ks:
            continue
        n = lambda f: sum(1 for k in ks if J[k].get(f))  # noqa: E731
        fl = cell.endswith("-fl")
        v = {"clips": len(ks), "pass": n("pass"), "kept": n("kept"), "held": n("held"), "clean": n("clean"), "soft": n("soft"),
             "seconds": [rows[k]["wall_s"] for k in sorted(ks)], "load1": [rows[k]["load1"] for k in sorted(ks)]}
        if fl:
            v.update(last=n("last"), tail=n("tail"))
        v["passes"] = v["pass"] == 3 and v["soft"] == 0
        line = (f"{cell} {arm}: {'PASSES' if v['passes'] else 'does not pass'} ({v['pass']} of 3; level kept {v['kept']}/3, "
                f"reference held {v['held']}/3, look clean {v['clean']}/3"
                + (f", last frame meets {v['last']}/3, clean last second {v['tail']}/3" if fl else "")
                + f", soft {v['soft']}/3); seconds " + " / ".join("%.2f" % s for s in v["seconds"])
                + " at host load " + " / ".join("%.0f" % s for s in v["load1"]) + " (not clean)")
        v["line"] = line
        verdict[f"{cell} {arm}"] = v


def flick(key):
    """Raw flicker, still share, ratio against the twin, and for cell A the equal encode beside Console's."""
    p, r = post.get(key, {}), rows[key]
    tw = post.get(f"{r['cell']}-tw-s{r['seed']}", {})
    raw, share = p.get("raw", {}).get("flicker"), p.get("raw", {}).get("still_share")
    twraw = tw.get("raw", {}).get("flicker")
    ok = raw and twraw and share >= 0.3 and tw["raw"]["still_share"] >= 0.3  # under 0.3 still: not a still-area read
    out = {"raw": raw, "share": share, "ratio": round(raw / twraw, 2) if ok else None}
    if "eq" in p:
        con = post.get(f"console-ttc-lx-nvs-e-s{r['seed']}", {}).get("eq", {})
        out.update(eq=p["eq"]["flicker"], console=con.get("flicker"), console_share=con.get("still_share"))
        out["eq_share"] = p["eq"]["still_share"]
        if out["eq"] is not None and out["console"] is not None and out["eq_share"] >= 0.3:
            out["under"] = "yes" if out["eq"] <= out["console"] else "no"
    return out


F = {k: flick(k) for k in rows}
f1 = lambda x, p="%+.1f": "-" if x is None else p % x  # noqa: E731
yn = lambda b: "-" if b is None else ("yes" if b else "NO")  # noqa: E731
md = [HEAD, ""]
for cell, what in CELLS.items():
    fl = cell.endswith("-fl")
    md += [f"Cell {cell}: {what}. Start picture's level P = {rows[cell + '-tw-s42']['P']:.1f}.", ""]
    md += ["| arm | seed | f8 | f24 | f120 | middle M-P | level kept | held | look clean | sharp/twin f24, f120 | "
           + ("last-L | last frame meets | flash / jump (m) / fade | clean last second | " if fl else "")
           + "pass | seconds | forwards | load | still flicker raw (share still) | x twin |",
           "|" + "---|" * (20 if fl else 16)]
    for key in sorted(k for k in rows if rows[k]["cell"] == cell):
        r, j, f = rows[key], J[key], F[key]
        md.append(f"| {r['arm']} | {r['seed']} | {f1(r['f8'])} | {f1(r['f24'])} | {f1(r['f120'])} | {f1(r['M'] - r['P'])} | "
                  f"{yn(j['kept'])} | {yn(j['held'])} | {yn(j['clean'])} | {r['sh24']:.2f}, {r['sh120']:.2f} | "
                  + (f"{f1(r['last'])} | {yn(j['last'])} | {r['flash']:.2f} / {r['jump']:.2f} ({r['m']:.2f}) / {f1(r['fade'])} | "
                     f"{yn(j['tail'])} | " if fl else "")
                  + f"{yn(j['pass'])} | {r['wall_s']:.2f} | {r['forwards']} | {r['load1']:.0f} | "
                  f"{f1(f['raw'], '%.2f')} ({f1(f['share'], '%.2f')}) | {f1(f['ratio'], '%.2f')} |")
    md.append("")
    md += [f"- {verdict[f'{cell} {a}']['line']}" for a in ARMS if f"{cell} {a}" in verdict]
    md += ["", "What shows, by clip: " + "; ".join(f"{rows[k]['arm']} s{rows[k]['seed']}: {J[k]['what']}"
                                                  for k in sorted(rows) if rows[k]["cell"] == cell) + ".", ""]
md += ["Still-area flicker of cell A-fl on the equal encode (x264 veryfast crf 23, no B-frames, decoded again), grey levels, "
       "beside TT Console's LightX2V clip of the same scene and seed (start + last picture, no reference sheet, its own "
       "render):", "",
       "| arm | seed | ours on the equal encode (share still) | Console on the equal encode (share still) | at or under Console | "
       "raw, x twin |", "|---|---|---|---|---|---|"]
for key in sorted(k for k in rows if "eq" in F[k]):
    r, f = rows[key], F[key]
    md.append(f"| {r['arm']} | {r['seed']} | {f1(f['eq'], '%.2f')} ({f1(f['eq_share'], '%.2f')}) | {f1(f['console'], '%.2f')} "
              f"({f1(f['console_share'], '%.2f')}) | {f.get('under', '-')} | {f1(f['ratio'], '%.2f')} |")
(DATA / "post" / "rows.md").write_text("\n".join(md) + "\n")
(DATA / "post" / "verdict.json").write_text(json.dumps({"verdict": verdict, "judge": J, "flicker": F}, indent=1))

e = html.escape
WHEN = sorted(p["rendered"] for p in post.values() if "rendered" in p)
h = ["<!doctype html><meta charset=utf-8><title>LightX2V + reference sheet: arm s7 with first + last and on a second "
     "scene (task 1857)</title>",
     "<style>body{font:14px sans-serif;margin:16px;background:#111;color:#ddd}td{vertical-align:top;padding:4px}"
     "video{width:672px;display:block}table.n{border-collapse:collapse}table.n td,table.n th{border:1px solid #555;"
     "padding:2px 6px;font:12px monospace}.bad{color:#f88}.ok{color:#8d8}</style>",
     "<h2>LightX2V + reference sheet: arm s7 with first + last pictures and on a second scene (task 1857)</h2>",
     f"<p><b>{e(HEAD)}</b></p>",
     f"<p>Rendered {WHEN[0]} to {WHEN[-1]} on yyz2-d30u08 through its broker, tree ltx-rt "
     "b5fe2096ada7 on build a29b7b89691c, 243 frames at 1344x768, 24 frames a second, raw clips (no host correction). "
     "Each video: the colour clip at half size, and directly under it its frame-difference video (|frame - previous "
     "frame| x 8, taken at full size). One encode for all: x264, crf 18, preset medium. The band between the two "
     "names cell, arm, seed, render time, box and tree. Verdicts are by RULE-fl.txt (written before any clip); the look "
     "lines are the task's, not a person's.</p>"]
for a, t in ARMS.items():
    h.append(f"<div>{e(t)}</div>")
for cell, what in CELLS.items():
    h.append(f"<h3>Cell {e(cell)}: {e(what)}</h3>")
    for a in ARMS:
        if f"{cell} {a}" in verdict:
            v = verdict[f"{cell} {a}"]
            h.append(f"<div class={'ok' if v['passes'] else 'bad'}>{e(v['line'])}</div>")
    arms = [a for a in ARMS if f"{cell}-{a}-s42" in rows]
    h.append("<table>")
    for seed in (42, 43, 44):
        h.append("<tr>")
        for a in arms:
            k = f"{cell}-{a}-s{seed}"
            r, j, f = rows[k], J[k], F[k]
            cap = (f"{a} seed {seed}: <span class={'ok' if j['pass'] else 'bad'}>{'pass' if j['pass'] else 'no pass'}</span>"
                   f"{', soft' if j['soft'] else ''} | middle {f1(r['M'] - r['P'])} of the picture | {r['wall_s']:.2f} s, "
                   f"{r['forwards']} forwards, load {r['load1']:.0f} | still flicker {f1(f['raw'], '%.2f')} "
                   f"(x twin {f1(f['ratio'], '%.2f')}, still share {f1(f['share'], '%.2f')})<br>{e(j['what'])}")
            h.append(f"<td><video controls loop muted preload=metadata src='v-{k}.mp4'></video><div>{cap}</div></td>")
        h.append("</tr>")
    h.append("</table>")
h.append("<h3>2x windows in motion, real speed: the twin (left) beside arm s7 (right)</h3>")
for name, c in sorted(post.get("crops", {}).items()):
    h.append(f"<div>{e(c['cell'])} seed {c['seed']}, window x {c['x']}..{c['x'] + c['w']}, y {c['y']}..{c['y'] + c['h']}"
             f"</div><video style='width:1928px' controls loop muted preload=metadata src='{e(name)}'></video>")
h.append("<h3>Rows</h3><pre>" + e("\n".join(md)) + "</pre>")
PAGE.mkdir(parents=True, exist_ok=True)
(PAGE / "index.html").write_text("\n".join(h) + "\n")
for v in verdict.values():
    print(v["line"])
