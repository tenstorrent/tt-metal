"""t828: the final table: per cell and Sol arm, eyes, VBench against dense, audio after sulphur's served export.

Reads only: eyes.json, the VBench logs (cells828.vb_read) and task 853's export853.json (audio is not measured again
here). Writes nothing: page828.py shows block(); `python -I final828.py` prints the same as text for the hand-off.

VBench rule: a dimension counts as lower when Sol is below the dense clip of the same seed by more than the two dense
seeds differ from each other in that model and job type (the larger of the 6 s and the 10 s difference). Image jobs
share their first and last frame, so their dense seeds differ far less than those of text jobs.
"""

from __future__ import annotations

import html
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cells828 import DIMS, JOB, LENGTH, MAIN, MODELS, PUB, SECOND, cells, vb_read  # noqa: E402

EXPORT = Path("/home/smarton/fasth3/data/t853/export853.json")
PAGES853 = ("/home/smarton/fasth3/private/audio-export-sheet/index.html", "/home/smarton/fasth3/private/sol-audio-level/index.html")
SHORT = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging", "motion_smoothness": "motion"}
LEVEL = "level with dense after export"
ORDER = ("eros", "hyperflow")  # the sheet's order


def tolerances(cs):
    """{(model, job type, dimension): the largest dense seed-to-seed difference of that model and job type}."""
    by = {}
    for c in cs:
        by.setdefault((c["model"], c["task"], c["frames"]), []).append(vb_read(c, "dense"))
    tol = {}
    for (model, task, _), v in by.items():
        for d in DIMS:
            if len(v) == 2 and all(d in x for x in v):
                tol[model, task, d] = max(tol.get((model, task, d), 0.0), abs(v[0][d] - v[1][d]))
    return tol


def eyes_short(cid, eyes):
    if cid in eyes.get("user", []):
        return "pass (yours)"
    if cid in eyes.get("fail", {}):
        return "FAIL: " + eyes["fail"][cid].split(":")[0]
    if cid in eyes.get("borderline", {}):
        return "borderline: " + eyes["borderline"][cid].split(";")[0]
    return "pass, with a remark" if cid in eyes.get("remark", {}) else "pass"


def rows():
    cs = cells()
    eyes = json.loads((HERE / "eyes.json").read_text())
    exp = {r["id"]: r for r in json.loads(EXPORT.read_text())["rows"]} if EXPORT.exists() else {}
    tol = tolerances(cs)
    out = []
    for c in cs:
        vd = vb_read(c, "dense")
        for a in c["arms"]:
            cid, vs = f"{c['id']}_{a['arm']}", vb_read(c, a["arm"])
            delta = {d: vs[d] - vd[d] for d in DIMS if d in vd and d in vs}
            key = (c["model"], c["task"])
            out.append(dict(
                cid=cid, model=c["model"], task=c["task"], arm=a["arm"], main=a["arm"] == MAIN[c["model"]],
                cell=f"{LENGTH[c['frames']]} {JOB[c['task']]} seed {c['seed']}", eyes=eyes_short(cid, eyes), delta=delta, dense=vd,
                scored=len(delta) == len(DIMS), low=[d for d in delta if key + (d,) in tol and delta[d] < -tol[key + (d,)]], audio=exp.get(cid),
            ))
    return out, tol


def vb_text(r):
    if not r["scored"]:
        return "not all scored yet"
    if r["low"]:
        return "lower: " + ", ".join(f"{SHORT[d]} {r['delta'][d]:+.4f} ({100 * r['delta'][d] / r['dense'][d]:+.1f}%)" for d in r["low"])
    worst = min(r["delta"], key=r["delta"].get)
    return "same" + (f" (largest drop: {SHORT[worst]} {r['delta'][worst]:+.4f})" if r["delta"][worst] < 0 else " (no dimension lower)")


def aud_text(r):
    a = r["audio"]
    return f"{a['verdict']} (raw {a['raw_d']:+.1f} LU, after export {a['exp_d']:+.1f} LU)" if a else "not in task 853's data"


def holds(rs):
    """Does every other cell hold up like the two the user looked at? One line per model for its main arm, then one for the second arms."""
    out = []
    for main in (True, False):
        for model in ORDER:
            sel = [r for r in rs if r["model"] == model and r["main"] == main]
            if not sel:
                continue
            eye = [f"{r['cell']} ({r['eyes']})" for r in sel if not r["eyes"].startswith("pass")]
            vbl = [f"{r['cell']} ({vb_text(r).removeprefix('lower: ')})" for r in sel if r["low"] or not r["scored"]]
            aud = [r for r in sel if not r["audio"] or r["audio"]["verdict"] != LEVEL]
            kinds = Counter(r["audio"]["verdict"] if r["audio"] else "not measured" for r in aud)
            not_level = ("not level: " + "; ".join(f"{r['cell']} ({r['audio']['verdict'] if r['audio'] else 'not measured'})" for r in aud) if len(aud) < len(sel)
                         else ", ".join(f"{k} in {n}" for k, n in kinds.most_common()))
            video = len(sel) - len({r["cid"] for r in sel if not r["eyes"].startswith("pass") or r["low"] or not r["scored"]})
            line = (f"{MODELS[model]}, {sel[0]['arm']}{'' if main else ' (second arm)'}: video holds up in {video} of {len(sel)} cells"
                    + (f"; eyes differ in: {'; '.join(eye)}" if eye else "; eyes pass in all")
                    + (f"; VBench lower than dense in: {'; '.join(vbl)}" if vbl else "; VBench within the dense seed spread in all")
                    + f". Audio after export is level with dense in {len(sel) - len(aud)} of {len(sel)} cells"
                    + (f"; {not_level}" if aud else "") + ".")
            out.append(line)
    main_rows = [r for r in rs if r["main"]]
    same = all(r["eyes"].startswith("pass") and r["scored"] and not r["low"] and r["audio"] and r["audio"]["verdict"] == LEVEL for r in main_rows)
    return ("yes" if same else "no"), out


def means(rs):
    """[(model, arm, n, {dimension: (mean of Sol - dense, cells where Sol is lower)})] over the scored cells of each arm."""
    out = []
    for model in ORDER:
        for arm in (MAIN[model], SECOND[model]):
            sel = [r for r in rs if r["model"] == model and r["arm"] == arm and r["scored"]]
            if sel:
                out.append((model, arm, len(sel), {d: (statistics.mean(r["delta"][d] for r in sel), sum(1 for r in sel if r["delta"][d] < 0)) for d in DIMS}))
    return out


def tol_text(tol):
    return "; ".join(f"{MODELS[m]} {JOB[t]} jobs: " + ", ".join(f"{SHORT[d]} {tol[m, t, d]:.4f}" for d in DIMS if (m, t, d) in tol)
                     for m in ORDER for t in JOB if (m, t, DIMS[0]) in tol)


def block():
    """The summary section of the page."""
    rs, tol = rows()
    esc = html.escape
    answer, lines = holds(rs)
    h = ["<h2>Summary: every cell by eyes, VBench and audio after export</h2><div class='box'>",
         f"<b>Holds up the same way as the two cells you looked at: {answer}.</b><ul>" + "".join(f"<li>{esc(x)}</li>" for x in lines) + "</ul>",
         "<span class='small'>Audio is task 853's measurement after sulphur's served export (the export levels each clip's audio; your message 1202), not this page's raw audio: "
         + " and ".join(f"<a href='file://{p}'>{p}</a>" for p in PAGES853)
         + ". \"Level\" is task 853's rule: within 1 LU of dense after export, with loudness range and crest not below dense by more than the dense seeds differ. "
         "Raw LU is the loudness difference Sol − dense before the export; a quieter raw track alone is not held against an arm. Task 853 found no speech in any clip, so no speech or sync measure applies.</span></div>"]
    h.append("<table><tr><th>Model</th><th>Cell</th><th>Sol arm</th><th>Eyes</th><th>VBench against dense</th><th>Audio raw<br>Sol − dense, LU</th>"
             "<th>Audio after export<br>Sol − dense, LU</th><th>Audio verdict after export (task 853)</th></tr>")
    for r in rs:
        a = r["audio"]
        mark = lambda s, bad: f"<b class='mark'>{esc(s)}</b>" if bad else esc(s)  # noqa: E731
        h.append(f"<tr><td>{MODELS[r['model']]}</td><td><a href='#{esc(r['cid'])}'>{esc(r['cell'])}</a></td><td>{'<b>' + r['arm'] + '</b>' if r['main'] else r['arm'] + ' (second arm)'}</td>"
                 f"<td>{mark(r['eyes'], not r['eyes'].startswith('pass'))}</td><td>{mark(vb_text(r), bool(r['low']))}</td>"
                 + (f"<td class='n'>{a['raw_d']:+.1f}</td><td class='n'>{a['exp_d']:+.1f}</td><td>{mark(a['verdict'], a['verdict'] != LEVEL)}</td>" if a else "<td colspan='3'>not in task 853's data</td>")
                 + "</tr>")
    h.append("</table>")
    h.append("<div class='small'><b>VBench against dense:</b> \"lower\" names each dimension where Sol is below the dense clip of the same seed by more than the two dense seeds "
             "differ from each other in that model and job type (the larger of the 6 s and the 10 s difference): " + esc(tol_text(tol))
             + ". Image jobs share their first and last frame, so their dense seeds differ far less than those of text jobs. Mean of Sol − dense over the cells of each arm (cells where Sol is lower): "
             + "; ".join(f"<b>{MODELS[m]} {arm}</b> (n={n}): " + ", ".join(f"{SHORT[d]} {v[d][0]:+.4f} ({v[d][1]} of {n})" for d in DIMS) for m, arm, n, v in means(rs))
             + ". All scores are in the VBench table below.</div>")
    return "\n".join(h)


def text():
    """The same as plain text, for the hand-off."""
    rs, tol = rows()
    answer, lines = holds(rs)
    out = [f"Sheet: {PUB}/index.html", f"Audio after export (task 853): {PAGES853[0]} and {PAGES853[1]}", "",
           f"Holds up the same way as the two cells you looked at: {answer}."] + [f"- {x}" for x in lines]
    for main in (True, False):
        for model in ORDER:
            sel = [r for r in rs if r["model"] == model and r["main"] == main]
            if sel:
                out += ["", f"{MODELS[model]}, {'main' if main else 'second'} arm {sel[0]['arm']}: eyes | VBench against dense | audio after export"]
                out += [f"- {r['cell']}: {r['eyes']} | {vb_text(r)} | {aud_text(r)}" for r in sel]
    out += ["", "VBench, mean of Sol − dense per arm (cells where Sol is lower):"]
    out += [f"- {MODELS[m]} {arm} (n={n}): " + ", ".join(f"{SHORT[d]} {v[d][0]:+.4f} ({v[d][1]} of {n})" for d in DIMS) for m, arm, n, v in means(rs)]
    out += ["- \"lower\" in the table = below dense by more than the two dense seeds differ in that model and job type: " + tol_text(tol)]
    return "\n".join(out)


if __name__ == "__main__":
    print(text())
