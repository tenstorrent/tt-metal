#!/usr/bin/env python3
"""read1918.py: the reader of task 1918 (CPU only; run through tt-project/harness/bin/fasth3-cpu).

  read1918.py OUT CLIPDIR [CLIPDIR ...] --ex1 EX1_START.png --t1808 T1808_START.png
  read1918.py OUT --mp4 FILE.mp4 [--start START.png]        (any one clip: the test of the reader)

A CLIPDIR is a clip folder of the job as fetched (<clip>-f<forwards>.mp4, rows.jsonl, setup.jsonl). Per clip, by
tt-project/t1918/RULE.txt (written before any clip was opened): the clip decoded to grey 336x192 (area scale), mean
absolute difference in grey levels; step(n) = frame n against frame n-1 for n = 1..40, its maximum and frame, the
steps at frames 18 / 22 / 26, d22 and d40 (frame 0 against frames 22 and 40), the verdict CUTS / KEEPS / UNCLEAR,
and one look grid (start picture, frames 8, 24, 120 side by side, 1344 px wide). Also kept: the packed sequence and
the pipeline's own 'packed sequence ... -> bucket ...' lines of the job's row.
Writes OUT/rows.json, OUT/rows.md and OUT/grid-<job>-<clip>-f<forwards>.png. No quality verdict.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

GW, GH = 336, 192
N = 40
LOOK = (8, 24, 120)
CLIPS = ("served-job", "start-as-reference", "t1808-inputs")
NUM = {"served-job": "(1)", "start-as-reference": "(2)", "t1808-inputs": "(3)"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def grey(rgb):
    g = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return cv2.resize(g, (GW, GH), interpolation=cv2.INTER_AREA)


def decode(path, last):
    """Frames 0..last of the clip as RGB arrays (fewer when the clip is shorter)."""
    out = []
    with av.open(str(path)) as c:
        for fr in c.decode(c.streams.video[0]):
            out.append(fr.to_ndarray(format="rgb24"))
            if len(out) > last:
                break
    return out


def verdict(max_step, d22, d40):
    far = max(d22, d40)
    if max_step >= 6.0 and far >= 25.0:
        return "CUTS"
    if max_step < 4.0 and far < 20.0:
        return "KEEPS"
    return "UNCLEAR"


def grid(start, frames, labels, title, path):
    cells = [start] + frames
    sheet = Image.new("RGB", (GW * len(cells), GH + 14), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    for i, (im, lab) in enumerate(zip(cells, labels)):
        if im is not None:
            sheet.paste(im.convert("RGB").resize((GW, GH), Image.LANCZOS), (GW * i, 14))
        draw.text((GW * i + 3, 1), lab if im is not None else f"{lab}: none", fill=(255, 255, 255))
    draw.text((GW * len(cells) - 6 * len(title) - 6, 1), title, fill=(160, 160, 160))
    sheet.save(path)


def read_clip(mp4, start_png, out, key):
    rgb = decode(mp4, max(N, *LOOK))
    assert len(rgb) > N, f"{mp4}: {len(rgb)} frames decoded, {N + 1} wanted"
    g = [grey(f) for f in rgb[: N + 1]]
    steps = [round(float(np.abs(g[n] - g[n - 1]).mean()), 2) for n in range(1, N + 1)]  # steps[n - 1] = step(n)
    top = int(np.argmax(steps)) + 1
    d22 = round(float(np.abs(g[0] - g[22]).mean()), 2)
    d40 = round(float(np.abs(g[0] - g[40]).mean()), 2)
    row = {"frames_decoded_up_to": len(rgb) - 1, "size": [int(rgb[0].shape[1]), int(rgb[0].shape[0])],
           "max_step": steps[top - 1], "max_step_frame": top, "step18": steps[17], "step22": steps[21],
           "step26": steps[25], "d22": d22, "d40": d40, "verdict": verdict(steps[top - 1], d22, d40), "steps_1_40": steps,
           "mp4_sha256_here": sha256(mp4)}
    start = None
    if start_png and Path(start_png).exists():
        start = Image.open(start_png).convert("RGB")
        s = grey(np.asarray(start.resize((rgb[0].shape[1], rgb[0].shape[0]), Image.LANCZOS)))
        row["start_picture_against_frame0"] = round(float(np.abs(s - g[0]).mean()), 2)  # not in the rule: a fact only
    looks = [Image.fromarray(rgb[i]) if i < len(rgb) else None for i in LOOK]
    name = f"grid-{key}.png"
    grid(start, looks, ["start picture"] + [f"frame {i}" for i in LOOK], key, out / name)
    row["grid"] = name
    return row


def reading(v):
    """The rule's reading of one forward count from the verdicts of clips (1), (2), (3)."""
    v1, v2, v3 = (v.get(c) for c in CLIPS)
    if v1 is None or v3 is None:
        return "no reading: clip (1) or (3) is missing"
    if "UNCLEAR" in (v1, v3):
        return f"(1) {v1}, (3) {v3}: an UNCLEAR clip is settled by its look grid first (RULE.txt)"
    if v3 == "CUTS":
        text = "(3) cuts too: a setting (forwards, sequence length, a key, or a tree change since b5fe2096ada7); named by one more arm in a second job"
    elif v1 == "CUTS":
        text = "(1) cuts and (3) keeps: the model's answer to that scene and voice on a job the authors' code refuses; a policy matter for ltx-rt-mac"
    else:
        text = "(1) keeps: the cut is not reproduced without the server's first-frame pin at these forwards and keys; the serving project's own keys or its pin are the next thing to match"
    if v1 == "CUTS":
        text += f". (2) {v2 or 'missing'}: " + {"KEEPS": "the start passed also as a plain picture reference removes the cut",
                                               "CUTS": "the start passed also as a plain picture reference does not remove the cut"}.get(
            v2, "settled by its look grid")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("clipdirs", nargs="*")
    ap.add_argument("--ex1")
    ap.add_argument("--t1808")
    ap.add_argument("--mp4")
    ap.add_argument("--start")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, errors, setups = [], [], []
    if a.mp4:
        rows.append({"job": "test", "name": Path(a.mp4).stem, "clip": None, "forwards": None, "mp4": a.mp4,
                     **read_clip(a.mp4, a.start, out, f"test-{Path(a.mp4).stem}")})
    for d in map(Path, a.clipdirs):
        job, meta = d.name, {}
        for name in ("rows.jsonl", "setup.jsonl"):
            if (d / name).exists():
                for line in (d / name).read_text().splitlines():
                    r = json.loads(line)
                    if r.get("kind") == "clip":
                        meta[r["name"]] = r
                    elif r.get("kind") == "error":
                        errors.append({"job": job, **{k: r.get(k) for k in ("name", "where", "error")}})
                    elif r.get("kind") == "load":
                        setups.append({"job": job, **{k: r.get(k) for k in ("tree", "build", "forwards", "extra", "extra_env",
                                                                           "switches", "resolved", "ladder", "load_s")}})
        for mp4 in sorted(d.glob("*.mp4")):
            if mp4.name.startswith("tmp-"):
                continue
            m = meta.get(mp4.stem, {})
            clip, _, fwd = mp4.stem.rpartition("-f")
            row = {"job": job, "name": mp4.stem, "clip": clip, "forwards": int(fwd) if fwd.isdigit() else None,
                   "mp4": str(mp4), "seq_logical_padded": m.get("seq"), "lines": m.get("lines"), "refs": m.get("refs"),
                   "voice": m.get("voice"), "noise": m.get("noise"), "extra": m.get("extra"), "extra_env": m.get("extra_env")}
            try:
                row.update(read_clip(mp4, a.t1808 if clip == "t1808-inputs" else a.ex1, out, f"{job}-{mp4.stem}"))
                row["mp4_sha256_matches_the_job_row"] = (row["mp4_sha256_here"] == m.get("mp4_sha256")) if m else None
            except Exception as exc:  # noqa: BLE001 (the row of a clip that does not read is its error)
                row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            rows.append(row)
    readings = []
    for job in sorted({r["job"] for r in rows if r["job"] != "test"}):
        for fwd in sorted({r["forwards"] for r in rows if r["job"] == job and r["forwards"]}, reverse=True):
            v = {r["clip"]: r.get("verdict") for r in rows if r["job"] == job and r["forwards"] == fwd}
            readings.append({"job": job, "forwards": fwd, "verdicts": v, "reading": reading(v)})
    (out / "rows.json").write_text(json.dumps({"rule": "tt-project/t1918/RULE.txt", "rows": rows, "readings": readings,
                                               "errors": errors, "setups": setups}, indent=1) + "\n")
    md = ["# Task 1918: grey steps of the clips (rule: tt-project/t1918/RULE.txt; first pass, no quality verdict)", "",
          "Grey 336x192, mean absolute difference in grey levels. step(n): frame n against n-1, n = 1..40. d22 / d40: frame 0",
          "against frames 22 / 40. CUTS: max step >= 6.0 and max(d22, d40) >= 25.0. KEEPS: max step < 4.0 and max(d22, d40) < 20.0.",
          "", "| job | clip | forwards | max step (frame) | step 18 / 22 / 26 | d22 | d40 | verdict | packed -> padded | look grid |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            md.append(f"| {r['job']} | {NUM.get(r['clip'], '')} {r['clip']} | {r['forwards']} | not read: {r['error']} | | | | | | |")
            continue
        seq = r.get("seq_logical_padded")
        md.append(f"| {r['job']} | {NUM.get(r['clip'], '')} {r['clip'] or r['name']} | {r['forwards']} | {r['max_step']} ({r['max_step_frame']}) "
                  f"| {r['step18']} / {r['step22']} / {r['step26']} | {r['d22']} | {r['d40']} | {r['verdict']} "
                  f"| {f'{seq[0]} -> {seq[1]}' if seq else '-'} | {r['grid']} |")
    md += ["", "## Reading by the rule, per forward count", ""]
    md += [f"- {x['job']}, {x['forwards']} forwards: {x['reading']}" for x in readings] or ["- none (no clip of the job read)"]
    md += ["", "## The pipeline's own lines, per clip", ""]
    for r in rows:
        for line in r.get("lines") or []:
            md.append(f"- {r['job']} {r['name']}: `{line}`")
    if errors:
        md += ["", "## Errors of the job", ""] + [f"- {e['job']} {e['name']} ({e['where']}): {e['error'][:300]}" for e in errors]
    if setups:
        md += ["", "## Loads", ""] + [f"- {json.dumps(s)[:900]}" for s in setups]
    (out / "rows.md").write_text("\n".join(md) + "\n")
    print(f"read1918: {len(rows)} clip(s), {len(errors)} error row(s) -> {out}/rows.md")
    for r in rows:
        print(f"  {r['job']} {r['name']}: " + (r.get("error") or f"max step {r['max_step']} at {r['max_step_frame']}, d22 {r['d22']}, d40 {r['d40']}: {r['verdict']}"))
    return 0 if rows and not any("error" in r for r in rows) else 3


if __name__ == "__main__":
    sys.exit(main())
