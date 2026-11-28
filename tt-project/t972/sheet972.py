"""t972: write the look sheet, dense beside Sol on sulphur's h3-fast-r2v worker (from t946's sheet946.py).

Reads what the other scripts wrote under the data root (/home/smarton/fasth3/data/t972): post/vbsum.json
(vbsum972.py), audio972.json (audio972.py), psnr972.json (frames972.py), post/time.txt (time972.py, when it is
there), the kept shares in the driver's results.jsonl, and the look findings in look972.json beside this file
({"result": text, "notes": text, "cells": {cell id: text}, "seeds": {"<cell id>_s<seed>": text}}); a part that is
not there yet shows as pending.
Images (png/) are frames972.py's, clips (mp4/) are audio972.py's: the clip's own picture with the audio as served.
Writes <sheet>/index.html (sheet: /home/smarton/fasth3/private/sol-lightx2v-r2v-sheet).
Usage: sheet972.py
"""
import datetime
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells972 as C  # noqa: E402

TITLE = "LightX2V 4-step reference worker (h3-fast-r2v), 6 s and 10 s: dense beside Sol attention (task 972)"
VERDICT = (
    "verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side "
    "look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, "
    "speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass "
    "miss is reported, never a drop. Here the reference is the dense clip of the same seed."
)
CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 8px;border-top:2px solid #999;padding-top:14px}
h3{font-size:15px;margin:26px 0 6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}.box{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1250px;white-space:pre-wrap}
.look{background:#fffbe6;border-left:4px solid #d4b106;padding:8px 12px;margin:8px 0;max-width:1250px;white-space:pre-wrap}
pre{background:#fff;border:1px solid #c9c9c9;padding:10px 14px;margin:10px 0;max-width:1350px;overflow-x:auto;font-size:12.5px}
.small{font-size:12.5px;color:#555}img.t{max-width:1350px;width:100%;border:1px solid #999;margin:2px 0 6px}
.vr{display:flex;gap:6px;max-width:1350px;margin:8px 0}.v{flex:1}video{width:100%;border:1px solid #999}
.bad{background:#fde3e3}.pend{color:#999}
"""
DIM = {"subject_consistency": "subject", "background_consistency": "background", "imaging_quality": "imaging",
       "motion_smoothness": "motion"}
PEND = "<td class='pend'>pending</td>"
E = html.escape


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def table(head, rows):
    out = ["<table><tr>" + "".join(f"<th>{E(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(c if c.startswith("<td") else f"<td>{E(c)}</td>" for c in r) + "</tr>")
    return "\n".join(out + ["</table>"])


def mean(v):
    return sum(v) / len(v)


def columns(arms):
    return " | ".join(C.ARM[a] for a in arms)


def main():
    vb, au, ps = load(C.POST / "vbsum.json"), load(C.R / "audio972.json"), load(C.R / "psnr972.json")
    look = load(HERE / "look972.json")
    time_txt = (C.POST / "time.txt").read_text(errors="replace") if (C.POST / "time.txt").exists() else ""
    kept = C.kept()
    cells, seeds = C.cells(), C.seeds()
    clips = au.get("clips", {})
    now = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=8)
    stamp = now.strftime("%H:%M PST %b %d")
    body = [
        f"<h1>{E(TITLE)}</h1>",
        f"<div class='small'>FastH3 task 972 · page written {E(stamp)} · blx04, Blackhole Galaxy 4x8 · the LightX2V ref2v 4-step "
        "adapter as sulphur serves h3-fast-r2v (video shift 12, audio shift 3) · 1344x768, 6 s (158 frames) and 10 s (243 "
        "frames), 4 forwards · prompt: a red fox trotting toward the camera on a snowy meadow · reference job (one "
        f"reference picture) and sulphur's plain text job on the same worker (no picture) · seeds {E(', '.join(map(str, seeds)))} · the "
        "reference is the dense clip of the same seed</div>",
        f"<div class='box'>{E(VERDICT)}</div>",
        f"<div class='box'><b>Result.</b> {E(look.get('result', 'pending'))}</div>",
    ]
    if look.get("notes"):
        body.append(f"<div class='box'>{E(look['notes'])}</div>")

    # the arms
    rows = []
    for a in C.ARMS:
        share = [f"{kept[c['id']][a] * 100:.1f}%" if a in kept.get(c["id"], {}) else "" for c in cells]
        rows.append([a, C.ARM[a], C.ARM_LONG[a]] + (["all" if a == C.REF else x for x in share]))
    body.append("<b>Arms.</b> The kept share is what the driver read back from the masks of the arm's first clip.")
    body.append(table(["arm", "column", "what it is"] + [f"kept, {c['title']}" for c in cells], rows))

    # times
    if time_txt.strip():
        body.append("<b>Step and clip times</b>")
        body.append(f"<pre>{E(time_txt.rstrip())}</pre>")

    # VBench
    rows = []
    for c in cells:
        got = vb.get("cells", {}).get(c["id"], {})
        for a in C.ARMS[1:]:
            arm = got.get("arms", {}).get(a, {})
            for d in C.DIMS:
                r = arm.get("dims", {}).get(d)
                if not r:
                    rows.append([c["title"], C.ARM[a], DIM[d], PEND, "", "", "", "", "", ""])
                    continue
                verdict = r["verdict"] or "no verdict: fewer than 2 seeds"
                bad = r["verdict"] not in (None, "within spread") and r["gap"] < 0
                rows.append([c["title"], C.ARM[a], DIM[d], str(r["n"]), f"{r['dense']:.4f}", f"{r['arm']:.4f}", f"{r['gap']:+.4f}",
                             "" if r["seed_sd"] is None else f"{r['seed_sd']:.4f}", "" if r["gap_se"] is None else f"{r['gap_se']:.4f}",
                             f"<td class='bad'>{E(verdict)}</td>" if bad else verdict])
            p = arm.get("vbench_pass")
            word = "pending" if p is None else "pass" if p else "not within spread"
            cell = f"<td class='bad'>{E(word)}</td>" if p is False else f"<td class='pend'>{E(word)}</td>" if p is None else f"<td><b>{E(word)}</b></td>"
            rows.append([c["title"], C.ARM[a], f"all {len(C.DIMS)} dimensions", "", "", "", "", "", "", cell])
    body.append("<b>VBench</b>, mean over seeds, each arm against dense of the same seeds; every dimension: higher is better. "
                "Verdict by the project's rule: within spread when the gap is no larger than dense's seed-to-seed sd; lower or higher "
                "only when it is beyond that sd and over 2 x the gap's standard error; outside spread, not significant otherwise. "
                "An arm passes when no dimension is below dense's spread.")
    body.append(table(["cell", "arm", "dimension", "seeds", "dense", "arm", "gap", "dense seed sd", "gap se", "verdict"], rows))

    # audio
    rows = []
    for c in cells:
        for a in C.ARMS:
            rs = [clips[C.key(c, a, s)] for s in seeds if C.key(c, a, s) in clips]
            if not rs:
                rows.append([c["title"], C.ARM[a], PEND] + [""] * 10)
                continue
            e, raw = [r["exp"] for r in rs], [r["raw"] for r in rs]
            both = [s for s in seeds if C.key(c, a, s) in clips and C.key(c, C.REF, s) in clips]
            gap = "" if a == C.REF or not both else f"{mean([clips[C.key(c, a, s)]['exp']['lufs'] - clips[C.key(c, C.REF, s)]['exp']['lufs'] for s in both]):+.1f}"
            cos = [au["pairs"][C.key(c, a, s)] for s in seeds if C.key(c, a, s) in au.get("pairs", {})]
            rows.append([
                c["title"], C.ARM[a], str(len(rs)), f"{mean([x['lufs'] for x in raw]):.1f} (min {min(x['lufs'] for x in raw):.1f})",
                f"{mean([x['lufs'] for x in e]):.1f} (min {min(x['lufs'] for x in e):.1f})", gap,
                f"{sum(bool(x.get('lift_at_bound')) for x in e)}/{len(e)}", f"{max(x['peak'] for x in e):.1f}",
                f"{max(x['clipped'] for x in e):.4f}", f"{mean([x['floor'] for x in e]):.1f}", f"{mean([x['top'] - x['floor'] for x in e]):.1f}",
                f"{mean([x['voiced'] for x in e]):.0f}", f"mean {mean(cos):.2f}, min {min(cos):.2f}" if cos else "",
            ])
    body.append("<b>Audio</b>, each arm by its own quality beside dense, measured on the track as sulphur's export serves it (lift "
                "toward -18 dB by at most +15 dB, peaks limited to -2 dBFS, AAC 192k). The prompt has no speech, so speech and sync "
                "do not apply; the voiced share is an upper bound for voice-like sound. The last column is a first pass (raw "
                "waveform cosine against dense of the same seed): reported, never a verdict.")
    body.append(table(["cell", "arm", "clips", "raw LUFS", "served LUFS", "served minus dense, LU", "lift at its +15 dB bound",
                       "true peak max, dBTP", "clipped max, %", "noise floor, dBFS", "top minus floor, dB", "voiced, %",
                       "first pass: cosine"], rows))

    # first pass
    rows = []
    for c in cells:
        for a in C.ARMS[1:]:
            rs = [ps[f"{c['id']}_s{s}"]["pairs"][a] for s in seeds if a in ps.get(f"{c['id']}_s{s}", {}).get("pairs", {})]
            rows.append([c["title"], C.ARM[a]] + ([f"{mean([r['psnr'] for r in rs]):.2f} (min {min(r['psnr'] for r in rs):.2f})",
                        f"{mean([r['pcc'] for r in rs]):.3f} (min {min(r['pcc'] for r in rs):.3f})", str(len(rs))] if rs else [PEND, "", ""]))
    body.append("<b>First pass</b>, each arm against dense of the same seed, every 6th frame: reported, never a verdict.")
    body.append(table(["cell", "arm", "PSNR dB", "PCC", "seeds"], rows))

    body.append("<div class='small'>Below, per job and seed: a strip of 4 moments of the clip (10, 40, 70 and 95%) as rows at half "
                "size, one column an arm with dense on the left; then the 40% and the 95% frame cropped to the 672x384 window where "
                "Sol differs most from dense, at 2x (nearest neighbour, no smoothing); links to the same two frames at full "
                "size; and the clips, each with its audio as sulphur's export serves it.</div>")
    for c in cells:
        body.append(f"<h2>{E(c['title'])}</h2>")
        body.append(f"<div class='look'><b>Look.</b> {E(look.get('cells', {}).get(c['id'], 'pending'))}</div>")
        for s in seeds:
            name = f"{c['id']}_s{s}"
            body.append(f"<h3>{E(c['title'])}, seed {s}</h3>")
            if look.get("seeds", {}).get(name):
                body.append(f"<div class='look'>{E(look['seeds'][name])}</div>")
            p = ps.get(name)
            if p and (C.SHEET / "png" / f"{name}_strip.jpg").exists():
                first = "; ".join(f"{C.ARM[a]}: PSNR {r['psnr']:.1f} dB, PCC {r['pcc']:.3f}" for a, r in p["pairs"].items())
                body.append(f"<div class='small'>columns, left to right: {E(columns(p['arms']))} · frames {E(', '.join(map(str, p['picks'])))}"
                            f"{' · first pass against dense: ' + E(first) if first else ''}</div>"
                            f"<img class='t' loading='lazy' src='png/{name}_strip.jpg'>")
                where = "; ".join(f"frame {k['frame']}: x {k['x0']}-{k['x0'] + k['w']}, y {k['y0']}-{k['y0'] + k['h']}" for k in p["crops"])
                body.append(f"<div class='small'>2x crops, same columns ({E(where)}) · full size: "
                            f"<a href='png/{name}_full0.jpg'>frame at 40%</a>, <a href='png/{name}_full1.jpg'>frame at 95%</a></div>"
                            f"<img class='t' loading='lazy' src='png/{name}_crop.jpg'>")
                if (C.SHEET / "png" / f"{name}_corner.jpg").exists():
                    body.append("<div class='small'>last frame, bottom-right 448x256 at 2x, same columns (corner972.py)</div>"
                                f"<img class='t' loading='lazy' src='png/{name}_corner.jpg'>")
            else:
                body.append("<div class='small pend'>images: pending</div>")
            row = []
            for a in C.ARMS:
                k = C.key(c, a, s)
                if (C.SHEET / "mp4" / f"{k}.mp4").exists():
                    row.append(f"<div class='v'><video controls preload='none' src='mp4/{k}.mp4'></video>"
                               f"<div class='small'>seed {s}, {E(C.ARM[a])}</div></div>")
                else:
                    row.append(f"<div class='v small pend'>seed {s}, {E(C.ARM[a])}: pending</div>")
            body.append("<div class='vr'>" + "".join(row) + "</div>")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>{E(TITLE)}</title><style>"
            + CSS + "</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")
    C.SHEET.mkdir(parents=True, exist_ok=True)
    tmp = C.SHEET / "index.html.tmp"
    tmp.write_text(page)
    tmp.rename(C.SHEET / "index.html")
    print("sheet", C.SHEET / "index.html", "png", len(list((C.SHEET / "png").glob("*.jpg"))), "mp4", len(list((C.SHEET / "mp4").glob("*.mp4"))))


if __name__ == "__main__":
    main()
