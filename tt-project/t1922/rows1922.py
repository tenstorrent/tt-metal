"""Task 1922: the table of the start-picture split job and its one look sheet. Reads only.
  fasth3-cpu python rows1922.py [L=/home/smarton/fasth3/data/t1918] [tag=ps-f6-x483329]
In:  the drivers' rows (<L>/out/<tag>/rows.jsonl of this job, of task 1918's and of task 1919's), <L>/t1922/dense.json
     (dense1918.py as it is, on this job's clips and the clips of record), the mp4 clips.
Out: <L>/t1922/rows.md, rows.json, look-all.png (one line a clip: frames 0, 18, 22, 26, 40, 80, 120).
The grey step at frames 18, 22 and 26 (the coordinator's update 7561.10: the frames of the dissolve in serving's clip)
is dense1918.py's own measure: the mean absolute difference of frame n and frame n-1 on the 336x192 grey frame.
The row words and their limits are RULE.txt's, written before the job was sent.
"""
import json
import sys

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

L = sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1918"
TAG = sys.argv[2] if len(sys.argv) > 2 else "ps-f6-x483329"
D = f"{L}/t1922"
# line order of the sheet and the table: seed 42 (served job, reference kind without a voice, plain), then seed 43
CLIPS = [("served-job-f6", "sc-f6-x483329", "reference + voice (serving's job)"),
         ("no-voice-f6", "vs-f6-x483329", "reference, no voice"),
         ("plain-s42-f6", TAG, "plain start picture"),
         ("seed-43-f6", "vs-f6-x483329", "reference + voice (serving's job)"),
         ("ref-novoice-s43-f6", TAG, "reference, no voice"),
         ("plain-s43-f6", TAG, "plain start picture"),
         ("other-voice-f6", "vs-f6-x483329", "reference + another voice")]
LOOK = (0, 18, 22, 26, 40, 80, 120)
STEPS = (18, 22, 26)
GW, GH = 336, 192
FAR, NEAR = 46.5, 26.6  # RULE.txt: 70 % and 40 % of served-job's 66.4


def _rows(path):
    try:
        return [json.loads(x) for x in open(path) if x.strip()]
    except FileNotFoundError:
        return []


def _word(d120):
    if d120 >= FAR:
        return "ends as far from the start as served-job"
    return "stays near the start" if d120 <= NEAR else "partly"


def _read(mp4):
    """frames of LOOK, and the grey step at STEPS (dense1918.py's measure)"""
    keep, g = {}, {}
    with av.open(mp4) as c:
        for n, fr in enumerate(c.decode(c.streams.video[0])):
            if n > max(LOOK):
                break
            rgb = fr.to_ndarray(format="rgb24")
            if n in LOOK:
                keep[n] = Image.fromarray(rgb)
            if n in STEPS or n + 1 in STEPS:
                g[n] = cv2.resize(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32),
                                  (GW, GH), interpolation=cv2.INTER_AREA)
    return keep, {n: round(float(np.abs(g[n] - g[n - 1]).mean()), 1) for n in STEPS if n in g and n - 1 in g}


def main():
    dense = {r["clip"]: r for r in json.load(open(f"{D}/dense.json"))}
    drv = {}
    for tag in sorted({t for _, t, _ in CLIPS}):
        drv.update({r["name"]: r for r in _rows(f"{L}/out/{tag}/rows.jsonl") if r.get("kind") == "clip"})
    extra = [r for r in _rows(f"{L}/out/{TAG}/rows.jsonl") if r.get("kind") != "clip"]
    ref_noise = {}  # seed -> the reference kind's start noise of record (video, cond_first)
    for name in ("no-voice-f6", "seed-43-f6"):
        nz = (drv.get(name) or {}).get("noise") or {}
        if nz.get("hooked"):
            ref_noise[int(drv[name]["seed"])] = (nz.get("video"), nz.get("cond_first"))
    table, tiles, w, h = [], [], 192, 110
    for name, tag, kind in CLIPS:
        r, d = drv.get(name), dense.get(name)
        if r is None:
            table.append({"clip": name[:-3], "kind": kind, "state": "not run"})
            continue
        nz = r.get("noise") or {}
        seed = int(r["seed"])
        row = {"clip": r["clip"], "kind": kind, "seed": seed, "task": r.get("task", "ref2va"),
               "subfolder": r.get("subfolder", "ref2va_bf16"), "refs": r["refs"], "packed": r.get("seq"),
               "hooked": nz.get("hooked"), "noise_video": str(nz.get("video")), "noise_cond_first": str(nz.get("cond_first")),
               "noise_why": nz.get("why"), "cond_shapes": nz.get("shapes"), "mp4_sha256": str(r.get("mp4_sha256"))[:16]}
        want = ref_noise.get(seed)
        row["same_noise_as_reference_kind"] = bool(nz.get("hooked")) and want is not None and nz.get("video") == want[0]
        row["same_cond_first_as_reference_kind"] = bool(nz.get("hooked")) and want is not None and nz.get("cond_first") == want[1]
        try:
            keep, steps = _read(f"{L}/out/{tag}/{name}.mp4")
        except Exception as exc:  # a clip that is not there is said, not fatal
            row["look"] = f"no frames: {type(exc).__name__}"
            keep, steps = {}, {}
        row["step_18_22_26"] = [steps.get(n) for n in STEPS]
        if d:
            row.update({"d0": d["d0"], "run_step_ge_4": d["frames_with_step_ge_4"], "peak_step": d["max_step_1_120"],
                        "step_every_8": d["grey_step_every_8"], "d_to_120": d["d_to_120"], "row_word": _word(d["d0"]["120"])})
        table.append(row)
        tiles.append([(f"{n} {r['clip']} s{seed}", keep.get(n)) for n in LOOK])
    if tiles:
        sheet = Image.new("RGB", (w * len(LOOK), (h + 14) * len(tiles)), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        for j, line in enumerate(tiles):
            for i, (label, im) in enumerate(line):
                if im is not None:
                    sheet.paste(im.resize((w, h), Image.LANCZOS), (w * i, (h + 14) * j + 14))
                draw.text((w * i + 3, (h + 14) * j + 1), label, fill=(255, 255, 255))
        sheet.save(f"{D}/look-all.png")
    json.dump({"rows": table, "other_rows": extra, "reference_noise_of_record": {str(k): v for k, v in ref_noise.items()}},
              open(f"{D}/rows.json", "w"), indent=1)
    out = ["| clip | kind | seed | weights | packed | start noise = reference kind's at this seed (video / first-picture rows) | frame 0 against 22 / 40 / 80 / 120 | step at 18 / 22 / 26 | frames with step >= 4 | peak step (frame) | row word |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        if "d0" not in t:
            out.append(f"| {t['clip']} | {t['kind']} | {t.get('seed', '')} | | | | {t.get('state', 'not read')} | | | | |")
            continue
        d0, run, pk, st = t["d0"], t["run_step_ge_4"], t["peak_step"], t["step_18_22_26"]
        runs = f"{run[0]}-{run[1]} ({run[2]} frames)" if run else "none"
        noise = f"{'yes' if t['same_noise_as_reference_kind'] else 'NO'} / {'yes' if t['same_cond_first_as_reference_kind'] else 'NO'}" \
                f" (hooked {t['hooked']}, {t['noise_video'][:12]})"
        out.append(f"| {t['clip']} | {t['kind']} | {t['seed']} | {t['subfolder']} | {t['packed'][0]} -> {t['packed'][1]} | {noise} | "
                   f"{d0['22']} / {d0['40']} / {d0['80']} / {d0['120']} | {st[0]} / {st[1]} / {st[2]} | {runs} | {pk[0]} ({pk[1]}) | {t['row_word']} |")
    for e in extra:
        out.append(f"\nother row: {json.dumps(e)[:400]}")
    open(f"{D}/rows.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
