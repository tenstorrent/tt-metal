#!/bin/bash
# Task 1946, fallback kit for yyz2-c21u08: stage the files of the broker body on the box. Run on blx04 (no device, no job):
#   bash /home/smarton/fasth3/tt-metal/tt-project/t1946/c21/stage.sh
# Writes only under /mnt/raid/smarton/fasth3-c21u08/t1946 (ledger #10923 covers task 1946's staging there):
#   bin/job1946c.sh   the broker body (this folder's job1946c.sh)
#   job/drive1946b.py the leaf-build driver (T1588 resumable writer; this folder)
#   job/drive1946c.py a copy of ../drive1946.py whose guard for a process's first clip is T1946_FIRST_S (cold kernel cache)
#   env/c21.env       the env block of run1946.sh with the box's paths
#   job.env           TT_METAL_HOME of build 91b739f8f40b (send.sh wants it non-empty)
# It ends with STAGE_DONE after `job1946c.sh stage check -` found no file missing (the build rsync of
# stage-build-c21.sh must have ended with STAGE_DONE first); a missing file is listed and stage.sh ends 3.
# Undo: rm -rf --one-file-system $T/t1946/bin $T/t1946/env $T/t1946/job $T/t1946/job.env
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); P=$(dirname "$HERE")
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1946
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
# the guard patch: the first clip of a process needs T1946_FIRST_S seconds (60 when unset), the rest keep 25 s
python3 - "$P/drive1946.py" "$TMP/drive1946c.py" << 'PY'
import sys
s = open(sys.argv[1]).read()
a = "FRAMES, H, W = 243, 768, 1344\n"
b = "(60 if first else 25)"
assert s.count(a) == 1 and s.count(b) == 1, "drive1946.py changed: the guard patch does not fit"
s = s.replace(a, a + '_t1946_first_guard = float(os.environ.get("T1946_FIRST_S") or 60)  # task 1946 c21 kit: cold kernel cache, first clip about 240 s\n')
s = s.replace(b, "((_t1946_first_guard if not warm else 60) if first else 25)")
open(sys.argv[2], "w").write(s)
PY
python3 -m py_compile "$TMP/drive1946c.py"
# the env block of run1946.sh (blx04), with the box's paths
cat > $TMP/c21.env << ENV
H3_TRANSFORMER_FILE=$Q/in/v1t.safetensors
H3_TRANSFORMER_LAYOUT=comfy_pruned
MINIMAX_H3_LOWRES_UPSCALER=$T/models/upscaler/upscaler.safetensors
TT_DIT_HOST_WEIGHT_CACHE=1
TT_METAL_OPERATION_TIMEOUT_SECONDS=60
MINIMAX_H3_AUDIO_T_SHARD=0
MINIMAX_H3_QKV_MM_FIDELITY=hifi2
MINIMAX_H3_AGMM_MODE=balanced
MINIMAX_H3_FF_UP_MM_FIDELITY=lofi
MINIMAX_H3_SDPA_MM_FIDELITY=lofi
H3_VAE_TILE_OVERLAP=32
ENV
echo "TT_METAL_HOME=$T/build-91b739f8f40b" > $TMP/job.env
$SSH $BOX "mkdir -p $Q/bin $Q/env $Q/job $Q/in $Q/cwd $Q/rc $Q/jobs $Q/out"
scp -q -o BatchMode=yes $HERE/job1946c.sh $BOX:$Q/bin/job1946c.sh.new
scp -q -o BatchMode=yes $HERE/drive1946b.py $BOX:$Q/job/drive1946b.py.new
scp -q -o BatchMode=yes $TMP/drive1946c.py $BOX:$Q/job/drive1946c.py.new
scp -q -o BatchMode=yes $TMP/c21.env $BOX:$Q/env/c21.env.new
scp -q -o BatchMode=yes $TMP/job.env $BOX:$Q/job.env.new
$SSH $BOX "cd $Q && mv bin/job1946c.sh.new bin/job1946c.sh && mv job/drive1946b.py.new job/drive1946b.py && mv job/drive1946c.py.new job/drive1946c.py && mv env/c21.env.new env/c21.env && mv job.env.new job.env && chmod +x bin/job1946c.sh && sha256sum bin/job1946c.sh job/drive1946b.py job/drive1946c.py | cut -c1-16,65-"
# the files the body needs; the build rsync must be over (STAGE_DONE of stage-build-c21.sh)
$SSH $BOX "bash $Q/bin/job1946c.sh stage check 6f-af+6f-al+1p-af+1p-al" && echo STAGE_DONE
