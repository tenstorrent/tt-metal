#!/bin/bash
# after-j4.sh: what the wake after chain j4 (blx04 job 123, label lx.fix: the fix's landing head at its tree defaults)
# runs first. Prints the two records' fields the landing needs, then the still-window sheets of the fix's clips beside
# main's (CPU, through fasth3-cpu). No device step. Out: /home/smarton/fasth3/private/lightx2v-static/fix-{s44,s42}/.
set -u
P=/home/smarton/fasth3/tt-metal; R=/home/smarton/fasth3/data/t1131/out; O=/home/smarton/fasth3/private/lightx2v-static; C=$O/clips
cd $P || exit 2
cat tt-project/t1131/j4.results 2>/dev/null
$P/python_env/bin/python3 - <<'PY'
import json
from pathlib import Path
R = Path("/home/smarton/fasth3/data/t1131/out")
for label, name in (("lx.fix", "lx-ex4s-10-f4-a-s44"), ("lx.fix", "lx-ex4-10-f4-a-s42"), ("lx", "lx-ex4s-10-f4-a-s44"), ("lx", "lx-ex4s-10-f4-b-s44"),
                    ("lx", "lx-ex4-10-f4-a-s42"), ("lx", "lx-ex4-10-f4-b-s42")):
    p = R / label / f"{name}.json"
    if not p.exists():
        print(f"RECORD missing {p}")
        continue
    r = json.loads(p.read_text())
    print("RECORD", label, name, json.dumps({k: r.get(k) for k in ("job", "commit", "tree", "pattern_ran", "ring_matmul_lofi", "sol_schedule", "sol_asked",
          "arm_env", "load_env", "lowres_forwards", "noise_sha256", "render_s", "to_denoise_s", "step_s", "warnings", "attention_log")}))
PY
tail -4 tt-project/t1131/j4.post.log 2>/dev/null
[ -e $C/lx-ex4s-10-f4-fix-s44.mp4 ] && [ -e $C/lx-ex4-10-f4-fix-s42.mp4 ] || { echo "AFTER-J4 the fix's exports are not both in $C"; exit 1; }
mkdir -p $O/fix-s44 $O/fix-s42
tt-project/harness/bin/fasth3-cpu python_env/bin/python3 tt-project/t1131/look1131.py $O/fix-s44 f44 \
  /home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips/main-lx-ex4-s44.mp4 $C/lx-ex4s-10-f4-fix-s44.mp4 $C/lx-ex4s-10-f4-b-s44.mp4 $C/lx-ex4s-10-f4-a-s44.mp4 \
  > $O/fix-s44/look.log 2>&1; echo "AFTER-J4 start frame look rc=$?"; grep static $O/fix-s44/look.log
T1131_WIN='{"still1": [512, 512, 192], "still2": [512, 224, 192]}' T1131_REG='{"still1": [480, 480, 256], "still2": [480, 192, 256]}' \
  tt-project/harness/bin/fasth3-cpu python_env/bin/python3 tt-project/t1131/look1131.py $O/fix-s42 f42 \
  /home/smarton/fasth3/private/served-vs-dense/clips/lx-ex4-10-f4-e-s42.mp4 $C/lx-ex4-10-f4-fix-s42.mp4 $C/lx-ex4-10-f4-b-s42.mp4 $C/lx-ex4-10-f4-a-s42.mp4 \
  > $O/fix-s42/look.log 2>&1; echo "AFTER-J4 text look rc=$?"; grep static $O/fix-s42/look.log
ls $O/fix-s44 $O/fix-s42 $O/pairs | grep -E "f44|f42|fix"
