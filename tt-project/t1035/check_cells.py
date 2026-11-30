"""t1035: check the 16 shift-table cells task 1030 rendered (blx04 job 544) but did not name in its hand-off.

No device, no render: reads job 544's results.jsonl, the copies in the user's folder, task 1030's shimmer rows and
face calls, and probes each clip. Writes <shift folder>/cells.json and prints one line a cell.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1035/check_cells.py
"""
import hashlib, json, subprocess, sys
from pathlib import Path

OUT = Path("/home/smarton/fasth3/data/t1030/out/4dd5215c522c-shift")
SHIFT = Path("/home/smarton/fasth3/private/dense-parity-v1t/shift")
T1030 = Path(__file__).resolve().parent.parent / "t1030"
ARM_D = Path("/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s6.mp4")
CELLS = [f"{c}-{f}" for c in ("s6", "ex4") for f in ("4f-sh12", "4f-sh8", "4f-sh6", "4f-sh4", "4f-sh3", "4f-list", "8f-sh6", "8f-sh12")]
LIST = [1.0, 0.95, 0.85, 0.6, 0.0]


def sigmas(forwards, shift):
    t = [1 - i / forwards for i in range(forwards + 1)]
    return [round(shift * x / (1 + (shift - 1) * x), 5) for x in t]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def probe(p):
    v = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_packets,duration", "-of", "json", str(p)],
        capture_output=True, text=True, check=True).stdout)["streams"]
    return {s["codec_type"]: s for s in v}


def psnr(a, b):
    r = subprocess.run(["ffmpeg", "-v", "info", "-threads", "4", "-i", str(a), "-i", str(b), "-lavfi", "psnr", "-an", "-f", "null", "-"],
                       capture_output=True, text=True)
    line = [l for l in r.stderr.splitlines() if "PSNR" in l and "average" in l]
    return line[-1].split("average:")[1].split()[0] if line else None


rows = {r["name"]: r for r in map(json.loads, (OUT / "results.jsonl").read_text().splitlines())}
shim = {r["clip"][:-4]: r for r in map(json.loads, (SHIFT / "shimmer.jsonl").read_text().splitlines())}
faces = json.loads((T1030 / "shift_verdict.json").read_text())["faces"]
setup = [json.loads(l) for l in (OUT / "setup.jsonl").read_text().splitlines()]
load = next(s for s in setup if s.get("kind") == "load")
noise = {}
cells, bad = {}, 0
for cell in CELLS:
    case, f, arm = cell.split("-")
    n = int(f[0])
    key = f"{case}_{f}_{arm}"
    r = rows.get(f"shift_{case}_f{n}_{arm}")
    why = []
    if r is None:
        cells[cell] = "invalid: no row in job 544's results.jsonl"; bad += 1; continue
    want = LIST if arm == "list" else sigmas(n, int(arm[2:]))
    if [round(x, 5) for x in r["video_sigmas"]] != want:
        why.append(f"sigmas {r['video_sigmas']} are not {want}")
    if len(r["step_s"]) != n or r["num_inference_steps"] != n + 1:
        why.append(f"{len(r['step_s'])} forwards timed, {n} wanted")
    if r["seed"] != (6 if case == "s6" else 42) or r["job"] != "544":
        why.append(f"seed {r['seed']} job {r['job']}")
    if noise.setdefault(case, r["noise_sha256"]) != r["noise_sha256"]:
        why.append("starting noise differs from the case's other cells")
    src, dst = OUT / f"shift_{case}_f{n}_{arm}.mp4", SHIFT / f"{key}.mp4"
    if not (src.exists() and dst.exists() and sha(src) == sha(dst)):
        why.append("the clip in the user's folder is not job 544's file")
    p = probe(dst)
    v, a = p.get("video", {}), p.get("audio", {})
    if (v.get("width"), v.get("height"), v.get("nb_read_packets"), v.get("r_frame_rate")) != (1344, 768, "243", "24/1"):
        why.append(f"video stream {v}")
    if not a or abs(float(a.get("duration", 0)) - 243 / 24) > 0.1:
        why.append(f"audio stream {a}")
    s, face = shim.get(key), faces.get(key)
    if not s or s.get("frames") != 243:
        why.append("no shimmer row over 243 frames")
    if not face:
        why.append("no face call")
    if why:
        cells[cell] = "invalid: " + "; ".join(why); bad += 1
    else:
        cells[cell] = {"valid": True, "clip": str(dst), "seed": r["seed"], "forwards": n, "video_sigmas": r["video_sigmas"],
                       "audio_shift": r["audio_shift"], "noise_sha256": r["noise_sha256"], "shimmer": s["shimmer"],
                       "shimmer_p90": s["shimmer_p90"], "detail": s["detail"], "encode": "x264 ultrafast crf 20 (pipeline export)",
                       "face_holds": face, "face_call_by": "AI look at 2x crops of frames 150-155 (task 1030)",
                       "render_s": r["render_s"], "job": "blx04 544", "audio_s": round(float(a["duration"]), 2),
                       "second_look": "task 1035, same rule, 22:47 PST 11-29: agrees (" + ("streaks across the eye and mouth band change frame to frame" if case == "s6" else "both animals' faces whole and stable") + ")"}
    print(cell, json.dumps(cells[cell])[:260])
extra = {"dense_switches": load.get("dense"), "fallback": load.get("fallback"), "transformer_file": load.get("transformer_file"),
         "weights_sha256": load.get("weights"), "noise_sha256": noise}
if ARM_D.exists():
    extra["psnr_db_s6_4f_sh12_vs_arm_D_job_349"] = psnr(SHIFT / "s6_4f_sh12.mp4", ARM_D)
print("extra", json.dumps(extra))
tmp = SHIFT / "cells.json.tmp"
tmp.write_text(json.dumps({"cells": cells, "checks": extra, "by": "task 1035, check_cells.py: records of blx04 job 544 re-read, clips probed; no new render"}, indent=1) + "\n")
tmp.rename(SHIFT / "cells.json")
sys.exit(1 if bad else 0)
