"""t890: write the look sheet: dense, Sol, held and mask-held clips of the same seeds, the same frames of each.

Reads what the other scripts wrote under /home/smarton/fasth3/data/t890 (time890.json, vbsum890.json, audio890.json,
psnr890.json, speech890.json) and the look findings in look890.json beside this file ({"result": text, "clips":
{"<prompt>_s<seed>": text}, "notes": text}); a part that is not there yet shows as pending.
Images (png/) are frames890.py's, clips (mp4/) are audio890.py's: the clip's own picture with the audio as served.
Writes /home/smarton/fasth3/private/held-masks-sheet/index.html.
Usage: sheet890.py
"""
import datetime
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells890 as C  # noqa: E402

VERDICT = (
    "verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side "
    "look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, "
    "speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass "
    "miss is reported, never a drop."
)
CSS = """
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:22px;margin:0 0 6px}h2{font-size:18px;margin:34px 0 8px;border-top:2px solid #999;padding-top:14px}
h3{font-size:15px;margin:26px 0 6px}
table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #c9c9c9;padding:4px 7px;vertical-align:top;text-align:left}
th{background:#eee}.num{text-align:right;font-variant-numeric:tabular-nums}.bad{background:#fde3e3}.note{color:#555}
.row{display:flex;gap:8px;flex-wrap:wrap}.row div{flex:1 1 300px;min-width:260px}video,img{max-width:100%;display:block}
.pending{color:#a05a00}
"""
e = html.escape


def load(name):
    p = C.R / name
    return json.loads(p.read_text()) if p.exists() else {}


def table(head, rows):
    out = ["<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>"]
    for r in rows:
        out.append("<tr>" + "".join(f"<td class='{'num' if isinstance(c, (int, float)) else ''}'>{c if isinstance(c, str) else f'{c:.4g}'}</td>" for c in r) + "</tr>")
    return "\n".join(out + ["</table>"])


def main():
    time_, vb, audio, psnr, speech = (load(n) for n in ("time890.json", "vbsum890.json", "audio890.json", "psnr890.json", "speech890.json"))
    look = json.loads((HERE / "look890.json").read_text()) if (HERE / "look890.json").exists() else {}
    pend = "<span class='pending'>pending</span>"
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-8))).strftime("%Y-%m-%d %H:%M PST")
    h = [f"<!doctype html><meta charset='utf-8'><title>Held masks at 10 s</title><style>{CSS}</style>",
         "<h1>Held masks at 10 s: dense, Sol, held and mask held, same seeds and frames</h1>",
         f"<p class='note'>10Eros-Max v1.0 as served (text jobs, 1344x768, 243 frames, 8 forwards), one Blackhole Galaxy 4x8 (blx04). Written {now}.</p>",
         f"<p><b>Result.</b> {e(look['result']) if look.get('result') else pend}</p>", f"<p class='note'>{e(VERDICT)}</p>", "<ul>"]
    h += [f"<li><b>{e(a)}</b>: {e(C.TITLE[a])}</li>" for a in C.ARMS]
    h.append("</ul><p class='note'>Held and mask held take the mask of the first forward of each clip and reuse it in forwards 2 to 8; "
             "held also reuses the pooled K and V of that forward (task 773's mode). A plan cache inside the sparse op needs only the mask held.</p>")
    if look.get("notes"):
        h.append(f"<p>{e(look['notes'])}</p>")

    h.append("<h2>Times</h2>")
    arms = time_.get("arms", {})
    if arms:
        sol = arms.get("sol", {})
        rows = [[a, r["clips"], f"{r['step_ms']:.1f} ({r['step_ms_min']:.0f}-{r['step_ms_max']:.0f})",
                 f"{r['step_ms'] - sol['step_ms']:+.1f}" if sol and a != "sol" else "-", f"{r['first_step_s']:.2f}",
                 f"{r['clip']:.2f} ({r['clip_min']:.2f}-{r['clip_max']:.2f})",
                 f"{r['clip'] - sol['clip']:+.2f}" if sol and a != "sol" else "-"] for a, r in arms.items()]
        h.append(table(["arm", "timed clips", "ms a step (median of forwards 2-8; min-max)", "against Sol, ms a step", "first step s", "whole clip s (min-max)",
                        "against Sol, s a clip"], rows))
        h.append("<p class='note'>hostdelay: Sol with a 0.6 ms host busy-wait before every sparse call (no device work). pre2x: the host pre-pass run twice. "
                 "heldpre: held, with the pre-pass still run and its result thrown away. Each arm ran as a block; its first clip is not timed.</p>")
    else:
        h.append(pend)

    h.append("<h2>VBench</h2>")
    for pair, rows in vb.items():
        if pair == "clips" or not rows:
            continue
        arm, ref = pair.split("_vs_")
        h.append(f"<h3>{e(arm)} against {e(ref)}</h3>")
        h.append(table(["dimension", "clips", ref, arm, "gap", "worst clip", "spread of " + ref, "clips below", ""],
                       [[d, r["n"], f"{r['ref']:.4f}", f"{r['arm']:.4f}", f"{r['gap']:+.4f}", f"{r['worst_clip']} {r['worst']:+.4f}", f"{r['sd_ref']:.4f}",
                         f"{r['below']}/{r['n']}", "worse" if r["worse"] else ""] for d, r in rows.items()]))
    if not any(v for k, v in vb.items() if k != "clips"):
        h.append(pend)

    h.append("<h2>Audio, as served</h2>")
    clips = audio.get("clips", {})
    if clips:
        rows = []
        for key, c in clips.items():
            x, raw = c["exp"], c["raw"]
            rows.append([key.replace("__", " "), f"{raw['lufs']:.1f}", f"{x['lift_db']:.1f}{' (bound)' if x['lift_at_bound'] else ''}", f"{x['lufs']:.1f}", f"{x['lra']:.1f}",
                         f"{x['peak']:.1f}", f"{x['clipped']:.4f}", f"{x['floor']:.1f}", f"{x['range_db']:.1f}", f"{x['voiced']:.0f}"])
        h.append(table(["clip", "raw LUFS", "lift dB", "served LUFS", "range LU", "true peak dBTP", "clipped %", "floor dBFS", "top - floor dB", "voiced %"], rows))
        if audio.get("pairs"):
            h.append("<p class='note'>First pass, cosine of the raw waveforms: " + "; ".join(f"{e(k)} {v:.3f}" for k, v in audio["pairs"].items()) + "</p>")
    else:
        h.append(pend)
    if speech.get("clips"):
        h.append("<h3>Speech (machine transcript of the served track; script words heard in order)</h3>")
        h.append(table(["clip", "script words", "heard", "hits", "word error rate", "transcript"],
                       [[k.replace("__", " "), c.get("script_words", 0), c.get("heard_words", 0), c.get("hits", 0), f"{c.get('wer', float('nan')):.2f}", e(c["text"])]
                        for k, c in speech["clips"].items()]))
        h.append("<p class='note'>Lip sync is not measured; watch the speech clip below.</p>")

    h.append("<h2>Clips and frames</h2>")
    for prompt, seed in C.CLIPS:
        key = f"{prompt}_s{seed}"
        arms_here = [a for a in C.ARMS if (C.SHEET / "mp4" / f"{C.key(a, prompt, seed)}.mp4").exists()]
        if not arms_here:
            continue
        h.append(f"<h3>{e(prompt)}, seed {seed}</h3>")
        if look.get("clips", {}).get(key):
            h.append(f"<p><b>Look.</b> {e(look['clips'][key])}</p>")
        h.append("<div class='row'>" + "".join(
            f"<div><b>{e(a)}</b><video controls preload='none' poster='png/{key}_{a}_full0.jpg' src='mp4/{C.key(a, prompt, seed)}.mp4'></video></div>" for a in arms_here) + "</div>")
        g = psnr.get(key)
        if g:
            h.append(f"<p class='note'>Rows top to bottom: {e(', '.join(g['arms']))}; frames {g['picks']}.</p><img src='png/{key}_strip.jpg'>")
            h.append("<p>Full size: " + " ".join(f"<a href='png/{key}_{a}_full{j}.jpg'>{e(a)} frame {g['picks'][(1, 3)[j]]}</a>" for j in (0, 1) for a in g["arms"])
                     + "".join(f" <a href='png/{key}_diff{j}.jpg'>difference to Sol x4 (held, mask held), frame {g['picks'][(1, 3)[j]]}</a>"
                               for j in (0, 1) if (C.SHEET / "png" / f"{key}_diff{j}.jpg").exists()) + "</p>")
            h.append(table(["first pass", "PSNR dB", "worst frame dB", "PCC"],
                           [[k.replace("_vs_", " against "), f"{v['psnr']:.2f}", f"{v['psnr_min_frame']:.2f}", f"{v['pcc']:.4f}"] for k, v in g["pairs"].items()]))
    C.SHEET.mkdir(parents=True, exist_ok=True)
    tmp = C.SHEET / "index.html.tmp"
    tmp.write_text("\n".join(h))
    tmp.rename(C.SHEET / "index.html")
    print(C.SHEET / "index.html")


if __name__ == "__main__":
    main()
