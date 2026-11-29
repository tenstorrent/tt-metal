"""t997: the report and the page of the t2va keyframe check (chain997k): dense beside the default, per cell and kind.

Reads what postk.sh's steps wrote under <data>/k/ (cellsk.py has the paths): the cells' results.jsonl (clip seconds,
sparse forwards), bg/<cell>.jsonl (bgstab.py rows), psnr979.json (frames979.py), post/vbsum.txt (vbsum979.py) and the
look findings in lookk.json beside this file ({"result": text, "cells": {cell id: text}}). A part that is not there
yet reads pending.
Background rule (the background-stability TOOL file and the task's update of 19:27 PST 11-28): a pair counts when both
cameras move 0.5 px a frame or more and within 3x of each other; a pair is outside when ratio_own - 1 is over twice
dense's seed-to-seed SD/mean, or the default keeps under 0.7 of dense's static share (dense's 0.15 or more). The
measure alone decides a kind only with a mean ratio over its line on 5 or more counted pairs and a mean difference
over 0.1 px a frame; otherwise the look decides.
Writes <data>/k/post/report.txt and <sheet>/keyframes/index.html, and prints the report.
Usage: python -I reportk.py
"""
import html
import importlib
import json
import os
import shutil
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# T997_CELLS names the module that points cells979 at the cells: cellsk (the keyframe check on the 0.75 file) or
# cells025 (the Mystic 0.25 re-run, which also sets KINDS, LOOK, TITLE and INTRO).
CELLS = importlib.import_module(os.environ.get("T997_CELLS") or "cellsk")
import cells979 as C  # noqa: E402

E = html.escape
KINDS = getattr(CELLS, "KINDS", (("last", "last-frame"), ("firstlast", "first+last-frame")))


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def rows(path):
    return [json.loads(line) for line in path.read_text(errors="replace").splitlines() if line.strip()] if path.exists() else []


def mean(v):
    return sum(v) / len(v)


def clip_lines(cells):
    out, table = [], {}
    for c in cells:
        rs = [r for r in rows(c["results"]) if r.get("kind") == "timed"]
        for arm in C.ARMS:
            mine = [r for r in rs if r["arm"] == arm]
            if not mine:
                out.append(f"{c['id']} {arm}: no timed clip")
                continue
            wall = [r["wall_s"] for r in mine]
            table[c["id"], arm] = mean(wall)
            out.append(f"{c['id']} {arm}: {len(mine)} timed clip(s), clip {mean(wall):.2f} s (min {min(wall):.2f}, max {max(wall):.2f}), "
                       f"sparse forwards {sorted({r['sparse_forwards'] for r in mine})}, flags {sorted({r['sol_flags'] for r in mine})}, "
                       f"switch {sorted({json.dumps(r['env']) for r in mine})}, job {sorted({r['job'] for r in mine})}")
        if (c["id"], "dense") in table and (c["id"], "default") in table:
            d, a = table[c["id"], "dense"], table[c["id"], "default"]
            out.append(f"{c['id']}: dense {d:.2f} s -> default {a:.2f} s ({a - d:+.2f} s)")
    return out, table


def bg_lines(cells):
    """Per pair, per cell and per kind (both lengths together)."""
    out, by_kind = [], {}
    for c in cells:
        rs = rows(C.R / "bg" / f"{c['id']}.jsonl")
        if not rs:
            out.append(f"{c['id']}: background rows pending")
            continue
        dense = [r["dense"]["swim_mean"] for r in rs if r.get("valid")]
        line = 1 + 2 * statistics.stdev(dense) / mean(dense) if len(dense) > 1 and mean(dense) > 0 else None
        for r in rs:
            d, a = r["dense"], r["arm"]
            o = a.get("own", {})
            if not r.get("valid") or "swim_mean" not in o:
                out.append(f"{c['id']} {r['label']}: not valid")
                continue
            cams = sorted([d["cam_px"], o.get("cam_px", 0.0)])
            counts = cams[0] >= 0.5 and cams[1] <= 3 * cams[0]
            static_low = d["static_frac"] >= 0.15 and a["static_frac"] < 0.7 * d["static_frac"]
            outside = (line is not None and r["ratio_own"] > line) or static_low
            diff = o["swim_mean"] - d["swim_mean"]
            by_kind.setdefault(c.get("group", c["task"]), []).append(dict(counts=counts, ratio=r["ratio_own"], diff=diff, line=line, outside=outside))
            out.append(f"{c['id']} {r['label']}: dense swim {d['swim_mean']:.3f} px (cam {d['cam_px']:.2f}, static {d['static_frac']:.2f}) | "
                       f"default swim {o['swim_mean']:.3f} px (cam {o.get('cam_px', 0):.2f}, static {a['static_frac']:.2f}) | ratio_own "
                       f"{r['ratio_own']:.2f}, difference {diff:+.3f} px, mask iou {a.get('mask_iou')} | "
                       f"{'counts' if counts else 'does not count (camera)'}{', OUTSIDE' if outside else ''}{', static share low' if static_low else ''}")
        out.append(f"{c['id']}: line {'%.2f' % line if line else 'none (fewer than 2 valid pairs)'} (1 + 2 x dense seed SD/mean)")
    for kind, name in KINDS:
        got = [p for p in by_kind.get(kind, []) if p["counts"]]
        if not got:
            out.append(f"kind {name}: no counted pair{'' if kind in by_kind else ' (rows pending)'}")
            continue
        lines = [p["line"] for p in got if p["line"]]
        ratio, diff = mean([p["ratio"] for p in got]), mean([p["diff"] for p in got])
        over = bool(lines) and ratio > mean(lines)
        alone = over and len(got) >= 5 and diff > 0.1
        out.append(f"kind {name}: {len(got)} counted pair(s) of {len(by_kind[kind])}, mean ratio_own {ratio:.2f} against the line "
                   f"{'%.2f' % mean(lines) if lines else 'none'}, mean difference {diff:+.3f} px a frame, {sum(p['outside'] for p in got)} pair(s) "
                   f"outside: {'the measure alone says it swims' if alone else 'the measure alone does not decide; the look decides'}")
    return out


def psnr_lines(cells, ps):
    out = []
    for c in cells:
        got = [ps[f"{c['id']}_s{s}"]["pairs"]["default"] for s in c["seeds"] if "default" in ps.get(f"{c['id']}_s{s}", {}).get("pairs", {})]
        out.append(f"{c['id']}: " + (f"PSNR mean {mean([r['psnr'] for r in got]):.2f} dB (min {min(r['psnr'] for r in got):.2f}), PCC mean "
                                     f"{mean([r['pcc'] for r in got]):.4f}, n={len(got)} (first pass, never a verdict)" if got else "pending"))
    return out


def main():
    cells, ps, look = C.cells(), load(C.R / "psnr979.json"), load(HERE / getattr(CELLS, "LOOK", "lookk.json"))
    clips, _ = clip_lines(cells)
    vb = (C.POST / "vbsum.txt").read_text(errors="replace").rstrip() if (C.POST / "vbsum.txt").exists() else "pending"
    report = "\n".join(["== clips (timed clips; each arm ran as a block after its own warm clip)"] + clips
                       + ["== background stability, dense against the default on the same seeds (bgstab.py, own mask)"] + bg_lines(cells)
                       + ["== first pass against dense"] + psnr_lines(cells, ps) + ["== VBench against dense", vb])
    C.POST.mkdir(parents=True, exist_ok=True)
    (C.POST / "report.txt").write_text(report + "\n")
    print(report)

    title = getattr(CELLS, "TITLE", "10Eros-Max Mystic keyframe jobs on a t2va pipeline: dense beside the default (Sol attention), task 997")
    intro = getattr(CELLS, "INTRO", None) or (
        "<p><b>Mystic rows on this page: 0.75 fuse, not served.</b> Rendered on v1tm.safetensors (LoRA at 0.75); serving moved "
        "to the 0.25 fuse (v1tm025.safetensors) on 11-28 (user msg #1613), so these rows decide nothing for serving.</p>"
        "<div class='small'>FastH3 task 997 · blx04, Blackhole Galaxy 4x8 · ltx-rt 2a13c065d65 · one t2va pipeline (Mystic v1tm), 4 steps, "
        "1344x768 · last-frame and first+last-frame jobs, 10 s (243 frames) and 6 s (158) · camera-motion prompts, the key frames taken "
        "from task 990's dense clips · the default arm sets no switch and runs Sol by the 10eros-max preset (3 dense forwards, then "
        "sparse, tau 1.13): the same schedule sulphur's Mystic workers set with H3_SOL_ATTN=1</div>")
    body = [
        f"<h1>{E(title)}</h1>",
        intro,
        f"<div class='box'><b>Result.</b> {E(look.get('result', 'pending'))}</div>",
        f"<pre>{E(report)}</pre>",
    ]
    (C.SHEET / "mp4").mkdir(parents=True, exist_ok=True)
    for c in cells:
        body.append(f"<h2>{E(c['title'])}</h2><div class='look'><b>Look.</b> {E(look.get('cells', {}).get(c['id'], 'pending'))}</div>")
        for s in c["seeds"]:
            name = f"{c['id']}_s{s}"
            body.append(f"<h3>seed {s}: {E(C.PROMPT[s])}</h3>")
            if (C.SHEET / "png" / f"{name}_strip.jpg").exists():
                body.append(f"<div class='small'>columns: dense | default · frames {E(', '.join(map(str, ps.get(name, {}).get('picks', []))))} · "
                            f"full size: <a href='png/{name}_full0.jpg'>frame at 40%</a>, <a href='png/{name}_full1.jpg'>frame at 95%</a></div>"
                            f"<img class='t' loading='lazy' src='png/{name}_strip.jpg'>"
                            f"<div class='small'>2x crops where the default differs most from dense</div><img class='t' loading='lazy' src='png/{name}_crop.jpg'>")
            else:
                body.append("<div class='small pend'>images: pending</div>")
            for kind in ("mask", "swim"):
                if (C.SHEET / "bg" / c["id"] / f"s{s}.{kind}.jpg").exists():
                    body.append(f"<div class='small'>background tool, {kind} picture, dense left, default right</div>"
                                f"<img class='t' loading='lazy' style='max-width:900px' src='bg/{c['id']}/s{s}.{kind}.jpg'>")
            row = []
            for a in C.ARMS:
                k, src = C.key(c, a, s), Path(c["stems"][a](s) + ".mp4")
                dst = C.SHEET / "mp4" / f"{k}.mp4"
                if not dst.exists() and src.exists():
                    try:  # the clip as the driver wrote it; audio979.py's file (served audio) wins when it is there
                        os.link(src, dst)
                    except OSError:
                        shutil.copyfile(src, dst)
                row.append(f"<div class='v'><video controls preload='none' src='mp4/{k}.mp4'></video><div class='small'>seed {s}, {E(a)}</div></div>"
                           if dst.exists() else f"<div class='v small pend'>seed {s}, {E(a)}: pending</div>")
            body.append("<div class='vr'>" + "".join(row) + "</div>")
    css = ("body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}"
           ".small{font-size:12px;color:#555}.pend{color:#a60}.box,.look{background:#fff;border:1px solid #ddd;padding:8px 12px;margin:8px 0}"
           "pre{background:#fff;border:1px solid #ddd;padding:8px;overflow-x:auto;font-size:12px}img.t{max-width:100%;display:block;margin:4px 0 12px}"
           ".vr{display:flex;gap:8px;flex-wrap:wrap}.v video{width:520px}")
    tmp = C.SHEET / "index.html.tmp"
    tmp.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{E(title)}</title><style>{css}</style></head><body>\n"
                   + "\n".join(body) + "\n</body></html>\n")
    tmp.rename(C.SHEET / "index.html")


if __name__ == "__main__":
    main()
