#!/usr/bin/env python3
"""row1059.py: the tables of ROW1.txt, the page and the files of row 1, from table.json and the jobs' records.

  python -I row1059.py      writes <results>/tables.txt, index.html, clips/, sheets/, stills/, measures/ and,
                            when ROW1-head.txt is beside this script, ROW1.txt = head + tables + ROW1-tail.txt

Nothing is measured here: the numbers are score1059.py's and the jobs' own records (results.jsonl, setup.jsonl).
"""
import html
import json
import os
import shutil
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t1059")
D = Path(__file__).resolve().parent
OUT = Path("/home/smarton/fasth3/private/fine-noise/row1-ltx-rt")
MEAS = R / "meas"
SHA = "8f79ff9811f4"
LABELS = ("hf-default", "hf-exact", "lx-default", "lx-exact")
CELL = {
    ("hf", "served", "default"): "hyperflow-default",
    ("hf", "exact", "dense"): "hyperflow-dense-exact",
    ("lx", "served", "default"): "lightx2v-default",
    ("lx", "exact", "dense"): "lightx2v-dense-exact",
    ("hf", "served", "dense"): "(bisect) hyperflow dense, served math",
    ("hf", "served", "sol"): "(bisect) hyperflow Sol, no low-res stage",
    ("lx", "served", "dense"): "(bisect) lightx2v dense, served math",
}
REFS = [
    ("Chili (reference)", "chili-slo-ex4-t2v-10s_42.mp4, Chili's own file (crf 17 + grain)", "-", "-", 0.447, (2.13, 3.27), (1.90, 3.47), "the 'absent' mark"),
    ("our Mystic 8 dense", "mysticd-ctl-c4-s42.mp4, a /v1-export file", "dense", "served", 0.470, (3.62, 5.68), (2.26, 3.94), "the 'yes' mark"),
    ("our Mystic 8 exact + dense", "mystic-euler-exact-dense-c4-s42.mp4", "dense", "exact", 0.475, (3.70, 5.57), (2.32, 3.97), "-"),
]
EXPORT_LINE = {
    "lossless": "export: lossless (x264 qp 0 of the frames the pipeline returned) for every row of ours; the reference rows are the files named in them",
    "v1": "export: the /v1 export (x264 ultrafast crf 20, no sharpen) of the same frames; the Mystic 8 dense reference is a /v1-export file too, Chili's is its own crf 17 + grain file",
    "crf17": "export: x264 veryfast crf 17, no sharpen, of the same frames; Chili's reference is its own crf 17 + grain file, the Mystic 8 dense reference a /v1-export file",
}


def records():
    recs, setups = {}, {}
    for label in LABELS:
        d = R / "out" / f"{SHA}-{label}"
        if (d / "results.jsonl").exists():
            for line in (d / "results.jsonl").read_text().splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if "error" not in rec:
                    recs[rec["name"]] = rec
        if (d / "setup.jsonl").exists():
            lines = (d / "setup.jsonl").read_text().splitlines()
            if lines:
                setups[label] = json.loads(lines[-1])
    return recs, setups


def attention(rec):
    """The attention mode of each forward, from the pipeline's own dense-step answers and its log lines."""
    flags = rec.get("dense_steps") or []
    args = rec.get("dense_step_args") or []
    low = [a for a in args if len(a) > 1 and a[1]]
    lowres = next((line for line in rec.get("log", []) if "low-res first stage" in line), "")
    n = rec.get("forwards", len(flags))
    full = flags[-(n - len(low)):] if low else flags[-n:]
    text = "".join("D" if f else "S" for f in full)
    if low:
        text = "L" * len(low) + text
    return text, lowres


def fmt_pair(p):
    return f"{p[0]:.2f} / {p[1]:.2f}" if p else "-"


def table(rows, export, recs):
    lines = [EXPORT_LINE[export]]
    head = ("cell", "clip", "attention by forward", "math", "tex_ratio T", "fur F / A", "fur F:A", "whole frame F / A", "by the rule")
    body = []
    if True:
        for ref in REFS:
            body.append((ref[0], ref[1], ref[2], ref[3], f"{ref[4]:.3f}", fmt_pair(ref[5]), f"{ref[5][0] / ref[5][1]:.2f}", fmt_pair(ref[6]), ref[7]))
    for row in rows:
        if row["export"] != export:
            continue
        name = row["name"]
        model, math, arm = name.split("-")[:3]
        rec = recs.get(name, {})
        att, _ = attention(rec) if rec else ("?", "")
        body.append(
            (
                CELL.get((model, math, arm), "?"),
                name,
                att,
                math,
                f"{row['tex_ratio']:.3f}" if "tex_ratio" in row else "-",
                fmt_pair((row["fur_F"], row["fur_A"])),
                f"{row['fur_F'] / row['fur_A']:.2f}",
                fmt_pair((row["whole_F"], row["whole_A"])) if "whole_F" in row else "-",
                row.get("class", "(read at lossless)"),
            )
        )
    widths = [max(len(str(r[i])) for r in [head, *body]) for i in range(len(head))]
    for r in [head, *body]:
        lines.append("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    lines.append("attention by forward: L = low-res first stage forward (dense, at the smaller latent), D = dense ring, S = Sol-Attn sparse.")
    lines.append("F = bandnoise flicker of the finest band (1-3 px), in gray levels a frame; A = that band's amount (RMS); F:A = flicker per unit of fine detail; fur = the clip's 128x128 fur window.")
    return lines


def resolved(recs, setups):
    lines = ["WHAT RAN (the pipeline's own answers and log lines, recorded by the job for each clip)"]
    for name in sorted(recs):
        rec = recs[name]
        if rec.get("warm_up"):
            continue
        att, lowres = attention(rec)
        lines.append(
            f"{name}: forwards {rec.get('forwards_ran')} ({att}); sampler {rec.get('sampler_ran')}; video shift {rec.get('video_shift')}, audio shift {rec.get('audio_shift')}; "
            f"step cache default '{rec.get('step_cache_default', '')}'; ring matmuls LoFi {rec.get('ring_matmul_lofi')}; "
            f"low-res: {lowres or 'none'}; sigmas {rec.get('video_sigmas')}; start noise sha256 {str((rec.get('noise_sha256') or {}).get('video', ''))[:16]}"
        )
        for line in rec.get("log", []):
            if any(k in line for k in ("attention: ", "step cache", "refine", "sampler: ")):
                lines.append(f"    log: {line[:200]}")
    for label, s in setups.items():
        lines.append(
            f"set-up {label}: LoRA {Path(str(s.get('lora'))).name} at strength 1.0; Sol preset {s.get('sol_preset')}; low-res defaults of these weights {s.get('lowres_defaults_of_weights')}; "
            f"step cache defaults of these weights {s.get('step_cache_defaults_of_weights')}; math switches {s.get('math')}; model load {s.get('load_s')} s"
        )
    return lines


def times(recs):
    lines = ["TIMES (no speed work here; for the reconcile line only)"]
    for name in sorted(recs):
        rec = recs[name]
        if rec.get("warm_up"):
            continue
        steps = rec.get("step_s") or []
        sections = rec.get("sections_s") or {}
        whole = rec.get("render_s", 0.0)
        named = sum(steps) + sum(v for k, v in sections.items() if k != "denoising") + rec.get("to_denoise_s", 0.0)
        lines.append(
            f"{name}: clip {whole:.2f} s = forwards {sum(steps):.2f} s ({' '.join(f'{s:.2f}' for s in steps)}) + before the first forward {rec.get('to_denoise_s', 0.0):.2f} s "
            f"+ stages {json.dumps({k: v for k, v in sections.items() if k != 'denoising'})}; residue {whole - named:+.2f} s; gap to the 3.7 s target {whole - 3.7:+.2f} s"
        )
    return lines


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    rows = json.loads((MEAS / "table.json").read_text())
    recs, setups = records()
    names = sorted({r["name"] for r in rows})
    for name in names:
        label = f"{name.split('-')[0]}-{'default' if name.split('-')[1] == 'served' else 'exact'}"
        d = R / "out" / f"{SHA}-{label}"
        for src, dst in ((d / f"{name}.mp4", OUT / "clips" / f"{name}.mp4"), (d / "lossless" / f"{name}.mp4", OUT / "clips" / "lossless" / f"{name}.mp4"), (d / "crf17" / f"{name}.mp4", OUT / "clips" / "crf17" / f"{name}.mp4")):
            if src.exists():
                link(src, dst)
        still = MEAS / "stills" / f"{name}-f100.png.plain.png"
        if still.exists():
            link(still, OUT / "stills" / f"{name}-f100.png")
    for sheet in sorted((MEAS / "sheets").glob("*.png")):
        link(sheet, OUT / "sheets" / sheet.name)
    (OUT / "measures").mkdir(exist_ok=True)
    shutil.copy2(MEAS / "table.json", OUT / "measures" / "table.json")
    for f in ("refs-bandnoise.jsonl", "refs-finenoise.jsonl"):
        shutil.copy2(MEAS / f, OUT / "measures" / f)
    with open(OUT / "measures" / "records.jsonl", "w") as f:
        for name in sorted(recs):
            f.write(json.dumps(recs[name]) + "\n")
        for label, s in setups.items():
            f.write(json.dumps({"setup": label, **s}) + "\n")
    lines = ["MAIN TABLE", *table(rows, "lossless", recs), "", "EXTRA ROWS: the /v1 export", *table(rows, "v1", recs), "", "EXTRA ROWS: crf 17", *table(rows, "crf17", recs), "", *resolved(recs, setups), "", *times(recs)]
    (OUT / "tables.txt").write_text("\n".join(lines) + "\n")
    head, tail = D / "ROW1-head.txt", D / "ROW1-tail.txt"
    if head.exists():
        (OUT / "ROW1.txt").write_text(head.read_text().rstrip() + "\n\n" + "\n".join(lines) + "\n" + ("\n" + tail.read_text() if tail.exists() else ""))
    by = {(r["name"], r["export"]): r for r in rows}
    page = [
        "<!doctype html><meta charset=utf-8><title>Row 1: HyperFlow and LightX2V from ltx-rt</title>",
        "<style>body{font:14px system-ui;margin:20px;background:#111;color:#ddd}a{color:#8cf}video{width:672px;display:block}table{border-collapse:collapse}td,th{border:1px solid #444;padding:4px 8px;text-align:left}img{max-width:100%}.c{display:inline-block;margin:0 16px 24px 0;vertical-align:top}</style>",
        f"<h1>Row 1: HyperFlow 8 steps and LightX2V 4 steps straight from ltx-rt {SHA}</h1>",
        "<p>Hedgehog slow-camera case, seeds 42 and 43, 10 s (243 frames), 1344x768. Each clip plays on its own. The players show the /v1 export (x264 ultrafast crf 20, no sharpen); the lossless file and the crf 17 file of the same frames are linked under each. Numbers and the answer: <a href='ROW1.txt'>ROW1.txt</a>; rule written first: <a href='RULE.txt'>RULE.txt</a>.</p>",
        "<p>export: the numbers under each clip are read at the lossless export (fur window 128x128); Chili reads T 0.447, fur 2.13 / 3.27; our Mystic 8 dense reads T 0.470, fur 3.62 / 5.68.</p>",
    ]
    for name in names:
        model, math, arm = name.split("-")[:3]
        r = by.get((name, "lossless"), {})
        att = attention(recs[name])[0] if name in recs else "?"
        page.append(
            f"<div class=c><h3>{html.escape(CELL.get((model, math, arm), '?'))}, seed {name.rsplit('-s', 1)[-1]}</h3>"
            f"<video controls preload=metadata src='clips/{name}.mp4'></video>"
            f"<div>{name}: attention {att}, {math} math. T {r.get('tex_ratio', '-')}, fur {fmt_pair((r['fur_F'], r['fur_A'])) if r else '-'}, whole frame {fmt_pair((r['whole_F'], r['whole_A'])) if 'whole_F' in r else '-'}: <b>{r.get('class', '-')}</b></div>"
            f"<div><a href='clips/{name}.mp4'>/v1 export</a> | <a href='clips/lossless/{name}.mp4'>lossless</a> | <a href='clips/crf17/{name}.mp4'>crf 17</a> | <a href='stills/{name}-f100.png'>frame 100</a></div></div>"
        )
    page.append("<h2>Sheets (frames 100 to 107 of a 96x96 crop at 3x, the frame-to-frame differences x6, an x-t strip)</h2>")
    for sheet in sorted((OUT / "sheets").glob("*.png")):
        page.append(f"<h3>{sheet.stem}</h3><a href='sheets/{sheet.name}'><img loading=lazy src='sheets/{sheet.name}'></a>")
    (OUT / "index.html").write_text("\n".join(page) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
