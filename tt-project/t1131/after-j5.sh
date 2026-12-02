#!/bin/bash
# after-j5.sh: what the wake after chain j5 (label lx.clean: the cleanup commit stacked on the fix, at its tree
# defaults) runs first. Prints the records of the cleanup's two clips beside the fix's (job 123, label lx.fix) and
# says whether latents, picture and sound are the same bytes, then the still-window sheets of the cleanup's clips
# beside main's and the fix's (CPU, through fasth3-cpu). No device step.
# Out: /home/smarton/fasth3/private/lightx2v-static/clean-{s44,s42}/.
set -u
P=/home/smarton/fasth3/tt-metal; O=/home/smarton/fasth3/private/lightx2v-static; C=$O/clips
cd $P || exit 2
cat tt-project/t1131/j5.results 2>/dev/null
$P/python_env/bin/python3 - <<'PY'
import json
from pathlib import Path
R = Path("/home/smarton/fasth3/data/t1131/out")
SHOW = ("job", "commit", "tree", "pattern_ran", "ring_matmul_lofi", "sdpa_matmul_fidelity_built", "sol_schedule", "sol_asked", "arm_env", "load_env",
        "lowres_forwards", "noise_sha256", "latent_sha256", "crc32", "audio_sha256", "render_s", "to_denoise_s", "step_s", "warnings", "attention_log")
for name in ("lx-ex4s-10-f4-a-s44", "lx-ex4-10-f4-a-s42"):
    recs = {}
    for label in ("lx.clean", "lx.fix"):
        p = R / label / f"{name}.json"
        if not p.exists():
            print(f"RECORD missing {p}")
            continue
        recs[label] = json.loads(p.read_text())
        print("RECORD", label, name, json.dumps({k: recs[label].get(k) for k in SHOW}))
    if len(recs) == 2:
        for k in ("pattern_ran", "sol_schedule", "noise_sha256", "latent_sha256", "crc32", "audio_sha256"):
            a, b = recs["lx.clean"].get(k), recs["lx.fix"].get(k)
            print("SAME" if a == b and a is not None else "DIFFERENT", name, k, "" if a == b else f"clean {a} fix {b}")
PY
tail -4 tt-project/t1131/j5.post.log 2>/dev/null
[ -e $C/lx-ex4s-10-f4-clean-s44.mp4 ] && [ -e $C/lx-ex4-10-f4-clean-s42.mp4 ] || { echo "AFTER-J5 the cleanup's exports are not both in $C"; exit 1; }
mkdir -p $O/clean-s44 $O/clean-s42
tt-project/harness/bin/fasth3-cpu python_env/bin/python3 tt-project/t1131/look1131.py $O/clean-s44 c44 \
  /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips/main-lx-ex4-s44.mp4 $C/lx-ex4s-10-f4-clean-s44.mp4 $C/lx-ex4s-10-f4-fix-s44.mp4 $C/lx-ex4s-10-f4-a-s44.mp4 \
  > $O/clean-s44/look.log 2>&1; echo "AFTER-J5 start frame look rc=$?"; grep static $O/clean-s44/look.log
T1131_WIN='{"still1": [512, 512, 192], "still2": [512, 224, 192]}' T1131_REG='{"still1": [480, 480, 256], "still2": [480, 192, 256]}' \
  tt-project/harness/bin/fasth3-cpu python_env/bin/python3 tt-project/t1131/look1131.py $O/clean-s42 c42 \
  /home/smarton/fasth3/private/served-vs-dense/clips/lx-ex4-10-f4-e-s42.mp4 $C/lx-ex4-10-f4-clean-s42.mp4 $C/lx-ex4-10-f4-fix-s42.mp4 $C/lx-ex4-10-f4-a-s42.mp4 \
  > $O/clean-s42/look.log 2>&1; echo "AFTER-J5 text look rc=$?"; grep static $O/clean-s42/look.log
ls $O/clean-s44 $O/clean-s42 | grep -E "c44|c42"
