"""rows1275.py <label> <clip json> <export mp4> <width> <height>: one clip's level rows by RULE.txt, as text lines.
The measure of RULE.txt: mean luma (Y of yuv420p, whole frame) per frame on the x264 veryfast crf 17 export decoded
back to frames; frames 0, 40, 79, 120, 157 and the clip mean. CPU only; run with python -I through fasth3-cpu.
No time figures are read or printed."""
import json
import subprocess
import sys

import numpy as np

PICK = [0, 40, 79, 120, 157]
PICS = 125.05
JOB477 = {"condition": "bb5ae374fa281492", "video": "3a79a1344335e8ff", "audio": "8ec790e85d6999d8"}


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
    five = [y[i] for i in PICK if i < len(y)]
    m5, mean = sum(five) / len(five), sum(y) / len(y)
    noise = (rec.get("noise_sha256") or [{}])[0]
    same = all(noise.get(k) == v for k, v in JOB477.items())
    out = {
        "label": label, "name": rec.get("name"), "job": rec.get("job"), "commit": rec.get("commit"), "size": rec.get("size"),
        "frames": len(y), "five": [round(v, 1) for v in five], "mean_of_five": round(m5, 1), "clip_mean": round(mean, 1),
        "lowest": [round(min(y), 1), int(np.argmin(y))], "holds_level_rule2": m5 >= 103.0, "above_126": m5 > 126.0,
        "low_by_1257_line": mean < PICS - 20, "video_sigmas": rec.get("video_sigmas"), "audio_sigmas": rec.get("audio_sigmas"),
        "video_shift_request": rec.get("video_shift_request"), "noise": {k: noise.get(k) for k in JOB477},
        "noise_same_as_job_477": same, "pattern_ran": rec.get("pattern_ran"), "forwards": rec.get("forwards"),
        "warnings": rec.get("warnings"), "latent_sha256": rec.get("latent_sha256"), "latent_shape": rec.get("latent_shape"),
    }
    return out


if __name__ == "__main__":
    label, js, mp4, w, h = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    r = rows(label, json.load(open(js)), mp4, w, h)
    json.dump(r, open(mp4[: -len(".mp4")] + ".rows.json", "w"), indent=1)
    print(
        f"- {label} ({r['name']}, blx04 job {r['job']}, {r['size']} x {r['frames']}): luma at frames 0/40/79/120/157 "
        f"{'/'.join(str(v) for v in r['five'])}, mean of the five {r['mean_of_five']}, clip mean {r['clip_mean']}, lowest "
        f"{r['lowest'][0]} at frame {r['lowest'][1]}; rule 2: {'holds the level' if r['holds_level_rule2'] else 'low'}"
        f"{' (above 126)' if r['above_126'] else ''}; video sigmas {r['video_sigmas']}, audio sigmas {r['audio_sigmas']}; "
        f"start noise {'equal to' if r['noise_same_as_job_477'] else 'not'} job 477's; forwards {r['forwards']} "
        f"({r['pattern_ran']}); driver warnings: {r['warnings'] or 'none'}"
    )
