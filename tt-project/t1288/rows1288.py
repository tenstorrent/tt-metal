"""rows1288.py: level rows of task 1288 part A by RULE-SIZE.txt (i), as text lines. CPU only; python -I through fasth3-cpu.
  rows1288.py clip <label> <clip json> <export mp4> <width> <height>   one clip's rows; writes <export>.rows.json
  rows1288.py pair <a.rows.json> <b.rows.json>                         the pair reading and the 'size:' line
The measure: mean luma (Y of yuv420p, whole frame) per frame on the x264 veryfast crf 17 export decoded back to
frames. Five frames: 0, 40, 79, 120, 157 of a 158-frame clip; 0, 31, 62, 93, 123 of the 124-frame clip. Beside them
the luma at frames 0, 8, 24 and 120 and the clip mean. No time figures are read or printed."""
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


def pair(a, b):  # RULE-SIZE.txt (i), the pair reading
    ha, hb = a["holds_level_rule2"], b["holds_level_rule2"]
    if not ha and hb:
        read = "falls with width and height alone (a low, b holds)"
    elif ha and hb:
        read = "falls with rows (both hold; the fall sits above about 0.78 of the full clip's rows)"
    elif not ha and not hb:
        read = "not separated (both low: a rows fall between 0.44 and 0.71 of the full clip and a size fall between 896x512 and 1152x640 both fit)"
    else:
        read = "neither reading fits (a holds, b low): numbers only"
    apart = abs(a["mean_of_five"] - b["mean_of_five"])
    if ha == hb and apart > 10:
        read += f"; the two means are {apart:.1f} apart"
    auth = "dark on our device" if not ha else "not dark on our device"
    return read, auth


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
        a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
        read, auth = pair(a, b)
        print(
            f"size: (a) 1344x768 x 124 (blx04 job {a['job']}) five-frame mean {a['mean_of_five']} {word(a)}, frames 0/8/24/120 "
            f"{'/'.join(str(v) for v in a['side'])}; (b) 1152x640 x 158 (job {b['job']}) five-frame mean {b['mean_of_five']} {word(b)}, "
            f"frames 0/8/24/120 {'/'.join(str(v) for v in b['side'])}; pictures {PICS}, full size x 158 was 78.7, 896x512 x 158 was 118.8; "
            f"rows of the full clip: a {a['rows_of_full']}, b {b['rows_of_full']}; by the rule: {read}; the authors' shape is {auth}"
        )
