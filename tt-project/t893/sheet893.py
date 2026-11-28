"""t893: write the look sheet, 8 forwards beside 4 forwards, same seeds and frames.

Reads what the other scripts wrote under /home/smarton/fasth3/data/t893 (vbsum893.json, audio893.json, psnr893.json,
time893.json) and the look findings in look893.json beside this file ({"result": text, "lengths": {"6 s": text,
"10 s": text}, "cells": {cell id: text}, "notes": text}); a part that is not there yet shows as pending.
Images (png/) are frames893.py's, clips (mp4/) are audio893.py's: the clip's own picture with the audio as served.
Writes /home/smarton/fasth3/private/steps4-sheet/index.html.
Usage: sheet893.py
"""
import datetime
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells893 as C  # noqa: E402

VERDICT = (
    "verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side "
    "look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, "
    "speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass "
    "miss is reported, never a drop. Here the reference ('dense' in this line) is the 8-forward clip of the same seed."
)
CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 8px;border-top:2px solid #999;padding-top:14px}
h3{font-size:15px;margin:26px 0 6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}.box{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px;white-space:pre-wrap}
.look{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px;white-space:pre-wrap}
.small{font-size:12.5px;color:#555}img.t{max-width:1350px;width:100%;border:1px solid #999}
.vr{display:flex;gap:6px;max-width:1350px;margin:8px 0}.v{flex:1}video{width:100%;border:1px solid #999}
.bad{background:#fde3e3}.pend{color:#999}
"""
DIM = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging",
       "motion_smoothness": "motion", "dynamic_degree": "dynamic degree"}
E = html.escape


def load(name):
    p = C.R / name
    return json.loads(p.read_text()) if p.exists() else {}


def table(head, rows):
    out = ["<table><tr>" + "".join(f"<th>{E(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(c if c.startswith("<td") else f"<td>{E(c)}</td>" for c in r) + "</tr>")
    return "\n".join(out + ["</table>"])


def mean(v):
    return sum(v) / len(v)


def main():
    vb, au, ps, tm = load("vbsum893.json"), load("audio893.json"), load("psnr893.json"), load("time893.json")
    look = json.loads((HERE / "look893.json").read_text()) if (HERE / "look893.json").exists() else {}
    cells = C.cells()
    now = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=8)
    stamp = now.strftime("%H:%M PST %b %d")
    body = [
        "<h1>10Eros-Max at 4 forwards beside 8 forwards, 6 s and 10 s, 5 seeds</h1>",
        f"<div class='small'>FastH3 task 893 · page written {E(stamp)} · blx04, Blackhole Galaxy 4x8 · 10Eros-Max v1.0 as "
        "sulphur serves it (/home/sulphur/models/v1/v1t.safetensors) · 1344x768 · prompt: a fox walking toward the camera "
        "on snow · text job, and image job with a first and a last frame · dense attention (as served) and Sol attention "
        "(H3_SOL_ATTN=1) · code: origin/ltx-rt at 98bac7b10f3e · the reference is the 8-forward clip of the same seed</div>",
        f"<div class='box'>{E(VERDICT)}\nreconcile: per-step x steps + stages = whole clip, residue named</div>",
        f"<div class='box'><b>Result.</b> {E(look.get('result', 'pending'))}</div>",
    ]
    if look.get("notes"):
        body.append(f"<div class='box'>{E(look['notes'])}</div>")
    body.append("<div class='small'>Each strip: 4 moments of the clip (10, 40, 70 and 95%), 8 forwards on top, 4 forwards "
                "below, half size. Under it two frames at full size (8 forwards left, 4 right) and the two clips, each with "
                "its audio as sulphur's export serves it.</div>")
    for length in ("6 s", "10 s"):
        mine = [c for c in cells if c["length"] == length]
        body.append(f"<h2>{E(length)} clips ({mine[0]['frames']} frames)</h2>")
        body.append(f"<div class='look'><b>Verdict, {E(length)}.</b> {E(look.get('lengths', {}).get(length, 'pending'))}</div>")
        # clip times
        rows = []
        for c in mine:
            for f in ("8", "4"):
                r = tm.get(c["id"], {}).get(f)
                if not r:
                    rows.append([f"{c['job']}, {c['attention']}", f, "<td class='pend'>pending</td>", "", "", "", ""])
                    continue
                parts = dict(r["parts"])
                fw = parts.pop("forwards", 0.0)
                rest = "; ".join(f"{k} {v:.2f}" for k, v in parts.items() if abs(v) >= 0.005)
                rows.append([f"{c['job']}, {c['attention']}", f, f"{r['clip']:.2f} ({r['clip_min']:.2f}-{r['clip_max']:.2f}, n={r['clips']})",
                             f"{r['forward_ms']:.0f}", f"{fw:.2f}", rest, f"{r['residue']:+.3f}"])
            a, b = tm.get(c["id"], {}).get("8"), tm.get(c["id"], {}).get("4")
            if a and b:
                rows.append([f"{c['job']}, {c['attention']}", "saved", f"{a['clip'] - b['clip']:.2f}", "", "", "", ""])
        body.append("<b>Clip times</b> (steady clips: not an arm's first clip of a process)")
        body.append(table(["job, attention", "forwards", "clip s (min-max)", "ms a forward", "forwards s", "the other parts, s", "residue s"], rows))
        # VBench
        rows = []
        for c in mine:
            row = [f"{c['job']}, {c['attention']}"]
            for d in C.DIMS:
                r = vb.get(c["id"], {}).get(d)
                if not r:
                    row.append("<td class='pend'>pending</td>")
                    continue
                text = (f"{r['f8']:.4f} → {r['f4']:.4f} ({r['gap']:+.4f}); worst seed {r['worst_seed']} {r['worst']:+.4f}; "
                        f"spread {r['sd8']:.4f}; n={r['n']}")
                row.append(f"<td class='bad'>{E(text)} WORSE</td>" if r["worse"] else text)
            rows.append(row)
        body.append("<b>VBench</b>, mean over seeds at 8 forwards → at 4 forwards (gap); the worst seed's gap; the spread of the "
                    "8-forward clips over seeds. Red: the mean gap is below minus that spread (and below -0.01).")
        body.append(table(["job, attention"] + [DIM[d] for d in C.DIMS], rows))
        # audio
        rows = []
        clips = au.get("clips", {})
        for c in mine:
            for f in (8, 4):
                rs = [clips[C.key(c, f, s)] for s in C.SEEDS if C.key(c, f, s) in clips]
                if not rs:
                    rows.append([f"{c['job']}, {c['attention']}", str(f), "<td class='pend'>pending</td>", "", "", "", "", "", ""])
                    continue
                e = [r["exp"] for r in rs]
                raw = [r["raw"] for r in rs]
                rows.append([
                    f"{c['job']}, {c['attention']}", str(f), f"{mean([x['lufs'] for x in raw]):.1f} (min {min(x['lufs'] for x in raw):.1f})",
                    f"{mean([x['lufs'] for x in e]):.1f} (min {min(x['lufs'] for x in e):.1f})",
                    f"{sum(bool(x.get('lift_at_bound')) for x in e)}/{len(e)}", f"{max(x['peak'] for x in e):.1f}",
                    f"{max(x['clipped'] for x in e):.4f}", f"{mean([x['floor'] for x in e]):.1f}", f"{mean([x['top'] - x['floor'] for x in e]):.1f}",
                    f"{mean([x['voiced'] for x in e]):.0f}",
                ])
            pairs = [au.get("pairs", {}).get(f"{c['id']}_s{s}") for s in C.SEEDS]
            pairs = [p for p in pairs if p is not None]
            if pairs:
                rows.append([f"{c['job']}, {c['attention']}", "first pass", f"raw waveform cosine 4 against 8: mean {mean(pairs):.2f}, min {min(pairs):.2f}",
                             "", "", "", "", "", "", ""])
        body.append("<b>Audio</b>, each arm by its own quality, measured on the track as sulphur's export serves it (lift toward "
                    "-15 dB by at most +15 dB, peaks limited to -2 dBFS, AAC 192k). The prompt has no speech, so speech and sync "
                    "do not apply; the voiced share is an upper bound for voice-like sound.")
        body.append(table(["job, attention", "forwards", "raw LUFS", "served LUFS", "lift at its +15 dB bound", "true peak max, dBTP",
                           "clipped max, %", "noise floor, dBFS", "top minus floor, dB", "voiced, %"], rows))
        # first pass
        rows = []
        for c in mine:
            rs = [ps[f"{c['id']}_s{s}"] for s in C.SEEDS if f"{c['id']}_s{s}" in ps]
            rows.append([f"{c['job']}, {c['attention']}"] + ([f"{mean([r['psnr'] for r in rs]):.2f} (min {min(r['psnr'] for r in rs):.2f})",
                        f"{mean([r['pcc'] for r in rs]):.3f} (min {min(r['pcc'] for r in rs):.3f})", str(len(rs))] if rs else ["<td class='pend'>pending</td>", "", ""]))
        body.append("<b>First pass</b>, 4 forwards against 8 forwards of the same seed. Two step counts give two different videos, "
                    "so these are low by nature: reported, never a verdict.")
        body.append(table(["job, attention", "PSNR dB", "PCC", "seeds"], rows))
        for c in mine:
            body.append(f"<h3>{E(c['title'])} <span class='small'>({E(c['source'])})</span></h3>")
            body.append(f"<div class='look'><b>Look.</b> {E(look.get('cells', {}).get(c['id'], 'pending'))}</div>")
            for s in C.SEEDS:
                key = f"{c['id']}_s{s}"
                if not (C.SHEET / "png" / f"{key}_strip.jpg").exists():
                    body.append(f"<div class='small pend'>seed {s}: pending</div>")
                    continue
                p = ps.get(key)
                first = f" · first pass PSNR {p['psnr']:.1f} dB, PCC {p['pcc']:.3f}" if p else ""
                body.append(f"<div class='small'>seed {s}: 8 forwards on top, 4 forwards below{first} · full size: "
                            f"<a href='png/{key}_full0.jpg'>frame at 40%</a>, <a href='png/{key}_full1.jpg'>frame at 95%</a></div>"
                            f"<img class='t' loading='lazy' src='png/{key}_strip.jpg'>")
                body.append("<div class='vr'>")
                for f in (8, 4):
                    k = C.key(c, f, s)
                    if (C.SHEET / "mp4" / f"{k}.mp4").exists():
                        body.append(f"<div class='v'><video controls preload='none' src='mp4/{k}.mp4'></video>"
                                    f"<div class='small'>seed {s}, {f} forwards</div></div>")
                body.append("</div>")
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>10Eros-Max: 4 forwards beside 8</title><style>"
            + CSS + "</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")
    C.SHEET.mkdir(parents=True, exist_ok=True)
    tmp = C.SHEET / "index.html.tmp"
    tmp.write_text(page)
    tmp.rename(C.SHEET / "index.html")
    print("sheet", C.SHEET / "index.html", "png", len(list((C.SHEET / "png").glob("*.jpg"))), "mp4", len(list((C.SHEET / "mp4").glob("*.mp4"))))


if __name__ == "__main__":
    main()
