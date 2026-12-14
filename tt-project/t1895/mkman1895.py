#!/usr/bin/env python3
"""mkman1895.py OUT WEIGHTS_BOX.txt SCENE [SCENE ...]: write OUT/MANIFEST.json, the fixture manifest of task 1895's
cohort (Flash arm A first + last beside its dense twin, ltx-rt-mac's acceptance protocol, note 5bcf94692d604a20).

Reads OUT/FIXTURES.json and OUT/cases1895.json (prep1895.py), OUT/RULE.json (frozen), the kit under
tt-project/t1895/box, our weights list tt-project/t1446/bean/SHA256SUMS.fl2va_bf16 and WEIGHTS_BOX.txt (sha256sum of
the files on the box). Refuses to overwrite a manifest. Run from the project root; CPU only, reads and one write.
"""
import hashlib
import json
import os
import sys

out, wbox, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
K = "tt-project/t1895"
SEEDS = (45, 46)
COMMIT = "bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae"
BUILD = "a29b7b89691c"
ENV = f"{K}/box/tasks/nvsched-bd5ff4ccf50e-{BUILD}.env"
BOX = "/mnt/raid/smarton/fasth3-d30u08"


def fsha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


assert not os.path.exists(f"{out}/MANIFEST.json"), "MANIFEST.json exists: a frozen manifest is never rewritten"
fix = json.load(open(f"{out}/FIXTURES.json"))
assert fix["cases_sha256"] == fsha(f"{out}/cases1895.json"), "cases1895.json is not the one FIXTURES.json names"
assert set(scenes) == set(fix["scenes"]), f"scenes {scenes} against the fixtures' {sorted(fix['scenes'])}"
ours = {l.split()[1]: l.split()[0] for l in open("tt-project/t1446/bean/SHA256SUMS.fl2va_bf16") if "int8" not in l}
box = {l.split()[1]: l.split()[0] for l in open(wbox) if l.split()[1:2] and l.split()[1].startswith("fl2va_bf16/")}
assert ours == box and len(ours) == 9, "the weights on the box are not the nine files of our list"
keys = [l.strip() for l in open(ENV) if l.strip()]
cases = []
for sc in scenes:
    for seed in SEEDS:
        stem = f"t1895{sc}-served-{sc}s-n243-f6-e-s{seed}"
        cases.append({"case": f"{sc}-s{seed}", "scene": sc, "seed": seed, "dense_clip": f"{stem}-d5", "arm_clip": f"{stem}-d0"})
doc = {
    "what": "fixture manifest of the acceptance cohort for Flash arm A first + last (task 1895), frozen before any A clip of it",
    "protocol": "ltx-rt-mac's note 5bcf94692d604a20 (07:04 PST 2026-12-14); ltx-rt-mac judges, FastH3 gives no verdict",
    "fail_rule": "any missing result is pending; any failed case fails the protocol; no seed replacement, no threshold retuning",
    "cases": cases,
    "scenes": {sc: fix["scenes"][sc] for sc in scenes},
    "scenes_from": "serving's mode matrix inputs (test inputs, no user data); held-out scenes ex2 and ex5 named by the "
                   "serving project (its note e764a91075fdb228); ex4 is the case of task 1882",
    "fixtures_file": {"name": "FIXTURES.json", "sha256": fsha(f"{out}/FIXTURES.json")},
    "prompts_file": {"name": "cases1895.json", "sha256": fix["cases_sha256"]},
    "seeds": list(SEEDS),
    "noise": "the driver's seeded start noise; D and A of a case run from the same noise, and each clip's sidecar "
             "records noise_sha256 (equal for the two is a check of every case). The hash exists only once a job has "
             "made the noise: D of a case is rendered before its A, so it is on record before that A",
    "clip": {"model": "HyperFlow Flash, fl2va_bf16", "seconds": 10, "frames": 243, "fps": 24, "size": [1344, 768],
             "padded_tokens": 77824, "forwards": 6, "conditioning": "first + last picture, no voice, no reference",
             "sound": "the generated sound track is kept with every clip (raw samples and in the delivered mp4)"},
    "arms": {"D": "6 forwards dense (clip token -d5)",
             "A": "NVIDIA's Sol schedule: forwards 1-2 dense, 3-6 sparse, tau 1.25, 64-token blocks, dense edge blocks "
                  "0, 1, 45, 46 of 47 (clip token -d0)",
             "differ_only_by": "the schedule: both clips of a case come from one process (one model load), the same "
                               "weights, noise, pictures, prompt and keys file; the driver switches the schedule per clip"},
    "keys": {"file": os.path.basename(ENV), "sha256": fsha(ENV), "lines": keys},
    "source": {"retained_commit": COMMIT, "tree_on_box": f"{BOX}/t1847/tree-bd5ff4ccf50e (its COMMIT file reads {COMMIT})",
               "build": f"{BOX}/build-{BUILD}",
               "override": "the driver only: drive1895.py = task 1882's drive1882.py (sha256 "
                           "610210d7204563f47e3d1710f7ba883dc60f3c465a6b7476dd2e0fd3745c77eb, the driver of 1882's "
                           "A first + last rows) with the scene list of the clip token widened and one mark line; "
                           "no model or tree file is changed",
               "kit_sha256": {f: fsha(f"{K}/box/{f}") for f in ("drive1895.py", "job1895.sh", "r1895.sh", "libs1895.sh", "watch.sh", "rows1895.sh")},
               "kit_builder": {"name": "mk1895.py", "sha256": fsha(f"{K}/mk1895.py")}},
    "weights": {"folder_on_box": f"{BOX}/models/flash/fl2va_bf16", "sha256": dict(sorted(ours.items())),
                "checked": "sha256sum of the nine files on yyz2-d30u08 on 2026-12-14 08:20 PST: equal to our list"},
    "exports": {"lossless": "frames/<clip>.yuv (yuv420p planes as the model's decode gave them, 243 frames) and "
                            "frames/<clip>.audio.npy (raw samples, 32 kHz stereo)",
                "delivered": "the job's own <clip>.mp4 from the tree's export_video_audio_yuv: libx264 preset ultrafast "
                             "crf 20 yuv420p, AAC stereo 32 kHz (calibration: an encode of the kept frames gives the same bytes)"},
    "rule": {"name": "RULE.json", "sha256": fsha(f"{out}/RULE.json"), "epsilons": "all 0 (calibration: every repeat gave identical bytes)"},
    "box": "yyz2-d30u08, every job through tt-buddy's broker (-t 600, preemptable), one scene per job: a warm clip "
           "(arm schedule, seed 45, no row), then s45 D, s45 A, s46 D, s46 A",
    "per_job_record": ["broker job id and rc", "AICLK and 1-minute host load at start (jobs/<name>.clk)",
                       "sha256 of kit files, pictures, prompts file, keys file and the tree's COMMIT (jobs/<name>.ident)",
                       "sha256 of every file the job's processes have mapped executable, read after the warm clip and "
                       "before the first row clip (jobs/<name>.libs; the three jobs' lists must be equal)",
                       "per clip sidecar: noise_sha256, frames_sha256, audio_sha256, build, forwards, edge check"],
    "made_by": {"name": "mkman1895.py", "sha256": fsha(sys.argv[0])},
}
with open(f"{out}/MANIFEST.json", "w") as f:
    json.dump(doc, f, indent=1)
    f.write("\n")
os.chmod(f"{out}/MANIFEST.json", 0o444)
h = fsha(f"{out}/MANIFEST.json")
with open(f"{out}/COHORT.frozen", "w") as f:
    f.write(f"manifest sha256: {h}\nscenes: {' '.join(scenes)}\n")
print("MANIFEST.json", h, len(cases), "cases")
