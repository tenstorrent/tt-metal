"""rows1292.py: level rows of task 1292 part B by RULE-SIZE.txt (i) and the verdict by RULE-BRACKET.txt (B), as text
lines. CPU only; python -I through fasth3-cpu.
  rows1292.py clip <label> <clip json> <export mp4> <width> <height>   one clip's rows; writes <export>.rows.json
  rows1292.py bracket <141 s44 rows.json> [<124 s45> <158 s45> [<141 s45>]]   the 'bracket:' line (- for a clip not kept)
The measure: mean luma (Y of yuv420p, whole frame) per frame on the x264 veryfast crf 17 export decoded back to
frames. Five frames: 0, 40, 79, 120, 157 of a 158-frame clip; 0, 31, 62, 93, 123 of a 124-frame clip; 0, 35, 70, 105,
140 of a 141-frame clip (first, quarter points, last). Beside them the luma at frames 0, 8, 24 and 120 and the clip
mean. No time figure is read or printed."""
import json
import os
import subprocess
import sys

import numpy as np

PICK = {158: [0, 40, 79, 120, 157], 124: [0, 31, 62, 93, 123]}
SIDE = [0, 8, 24, 120]
PICS = 125.05
FULL_ROWS = 47 * 1008  # video rows of the full clip (1344x768 x 158), without the pictures' rows


def ys(mp4, w, h):  # mean luma per frame of an export, decoded back
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    n, out = w * h * 3 // 2, []
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        out.append(float(np.frombuffer(b, np.uint8, w * h).mean()))
    p.wait()
    return out


def rows(label, rec, mp4, w, h):
    y = ys(mp4, w, h)
    pick = PICK.get(len(y)) or [round(i * (len(y) - 1) / 4) for i in range(5)]
    five = [y[i] for i in pick]
    m5, mean = sum(five) / len(five), sum(y) / len(y)
    geo = rec.get("decode_geometry") or [None] * 4
    pics = [p.get("latent") for p in (rec.get("packed") or {}).get("pictures", [])]
    shape = rec.get("latent_shape") or [None]
    vrows = shape[0] - geo[3] if shape[0] and geo[3] is not None else None  # the latent's rows without the pictures' rows
    refs = rec.get("references") or []  # main's driver records one line of text here, ltx-rt's a list
    size = rec.get("size")
    size = "x".join(str(v) for v in size) if isinstance(size, list) else size
    return {
        "label": label, "name": rec.get("name"), "job": rec.get("job"), "commit": rec.get("commit") or rec.get("tree"), "size": size,
        "frames": len(y), "pick": pick, "five": [round(v, 1) for v in five], "mean_of_five": round(m5, 1), "clip_mean": round(mean, 1),
        "side_frames": SIDE, "side": [round(y[i], 1) for i in SIDE if i < len(y)],
        "lowest": [round(min(y), 1), int(np.argmin(y))], "holds_level_rule2": m5 >= 103.0, "above_126": m5 > 126.0,
        "video_sigmas": rec.get("video_sigmas"), "audio_sigmas": rec.get("audio_sigmas"), "video_shift": rec.get("video_shift"),
        "audio_shift": rec.get("audio_shift"), "noise": (rec.get("noise_sha256") or [rec.get("noise") or {}])[0], "pattern_ran": rec.get("pattern_ran"),
        "forwards": rec.get("forwards"), "warnings": rec.get("warnings"), "latent_sha256": rec.get("latent_sha256"),
        "latent_shape": rec.get("latent_shape"), "decode_geometry": geo, "latent_frames": geo[0], "video_rows": vrows,
        "rows_of_full": round(vrows / FULL_ROWS, 3) if vrows else None, "picture_latents": pics,
        "references": [[os.path.basename(r.get("file", "")), r.get("size")] for r in refs] if isinstance(refs, list) else refs,
        "dynamic_length": rec.get("dynamic_length"), "arm_env": rec.get("arm_env"),
    }


def word(r):
    return ("holds" if r["holds_level_rule2"] else "low") + (" (above 126)" if r["above_126"] else "")


def verdict(x, hi, lo, cut_hi, cut_lo):  # RULE-BRACKET.txt (B): x = the 141-frame level, hi / lo = the 124 / 158-frame levels
    if x > hi + 3 or x < lo - 3:
        return "not monotonic", f"{x} lies outside {round(lo - 3, 1)} to {round(hi + 3, 1)}: no step or slide verdict"
    if x >= cut_hi:
        return "STEP between 141 and 158 frames", f"{x} is {cut_hi} or more: at most a quarter of the fall lies between 124 and 141 frames"
    if x <= cut_lo:
        return "STEP between 124 and 141 frames", f"{x} is {cut_lo} or less: at least three quarters of the fall lies between 124 and 141 frames"
    return "SLIDE", f"{x} is above {cut_lo} and below {cut_hi}: each 17-frame interval carries more than a quarter of the fall"


def bracket(m44, a45, l45, m45):
    out = {"seed44": None, "seed45": None}
    if m44:
        w, why = verdict(m44["mean_of_five"], 110.2, 78.7, 102.3, 86.6)  # the rule's own numbers for seed 44
        out["seed44"] = {"x": m44["mean_of_five"], "hi": 110.2, "lo": 78.7, "verdict": w, "why": why}
    if a45 and l45:
        hi, lo = a45["mean_of_five"], l45["mean_of_five"]
        s = {"hi": hi, "lo": lo, "x": m45["mean_of_five"] if m45 else None, "verdict": None}
        if hi < 103.0:
            s["why"] = f"numbers only: its 124-frame clip does not hold ({hi} is under 103)"
        elif hi - lo < 15:
            s["why"] = f"numbers only: its 158-frame clip ({lo}) is less than 15 levels below its 124-frame clip ({hi})"
        elif not m45:
            s["why"] = f"its ends are {hi} (124 frames) and {lo} (158 frames), a fall of {round(hi - lo, 1)}; its 141-frame clip was not rendered: no verdict"
        else:
            fall = hi - lo
            s["cuts"] = [round(hi - fall / 4, 1), round(hi - 3 * fall / 4, 1)]
            s["verdict"], s["why"] = verdict(s["x"], hi, lo, s["cuts"][0], s["cuts"][1])
        out["seed45"] = s
    a, b = out["seed44"], out["seed45"]
    out["verdict"] = a["verdict"] if a else None
    out["seeds_disagree"] = bool(a and b and b.get("verdict") and b["verdict"] != a["verdict"])
    return out


def bracket_line(o):
    a, b = o["seed44"], o["seed45"]
    t = "bracket: seed 44, 1344x768: 124 frames 110.2 (blx04 job 561), 141 frames "
    t += f"{a['x']}, 158 frames 78.7 (job 477); by RULE-BRACKET.txt (B): {a['verdict']} ({a['why']})" if a else "not rendered, 158 frames 78.7 (job 477): no verdict"
    if b:
        t += f"; seed 45, said apart: 124 frames {b['hi']}, 141 frames {b['x'] if b['x'] is not None else 'not rendered'}, 158 frames {b['lo']}: "
        t += f"{b['verdict']} ({b['why']})" if b.get("verdict") else b["why"]
        if o["seeds_disagree"]:
            t += "; the seeds disagree"
    else:
        t += "; seed 45: its 124-frame or its 158-frame clip was not rendered, so no second read"
    return t


if __name__ == "__main__":
    if sys.argv[1] == "clip":
        label, js, mp4, w, h = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
        r = rows(label, json.load(open(js)), mp4, w, h)
        json.dump(r, open(mp4[: -len(".mp4")] + ".rows.json", "w"), indent=1)
        print(
            f"- {label} ({r['name']}, blx04 job {r['job']}, {r['size']} x {r['frames']}): luma at frames "
            f"{'/'.join(str(i) for i in r['pick'])} {'/'.join(str(v) for v in r['five'])}, mean of the five {r['mean_of_five']}: "
            f"{word(r)}; luma at frames 0/8/24/120 {'/'.join(str(v) for v in r['side'])}, clip mean {r['clip_mean']}, lowest "
            f"{r['lowest'][0]} at frame {r['lowest'][1]}; latent {r['latent_shape']}, decode geometry {r['decode_geometry']}, video rows "
            f"{r['video_rows']} ({r['rows_of_full']} of the full clip's {FULL_ROWS}), picture latents {r['picture_latents']}; "
            f"shifts {r['video_shift']} / {r['audio_shift']}, video sigmas {r['video_sigmas']}; forwards {r['forwards']} "
            f"({r['pattern_ran']}); driver warnings: {r['warnings'] or 'none'}"
        )
    else:
        got = [json.load(open(f)) if f != "-" and os.path.exists(f) else None for f in (sys.argv[2:6] + ["-"] * 4)[:4]]
        o = bracket(*got)
        if len(sys.argv) > 6:
            json.dump(o, open(sys.argv[6], "w"), indent=1)
        print(bracket_line(o))
