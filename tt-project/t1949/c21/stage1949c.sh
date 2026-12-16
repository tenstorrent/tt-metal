#!/bin/bash
# Task 1949, kit for yyz2-c21u08: stage the files of the broker body on the box. Run on blx04 (no device, no job):
#   bash tt-project/t1949/c21/stage1949c.sh
# Writes only under /mnt/raid/smarton/fasth3-c21u08/t1949 (a few hundred KB; clips of the jobs come to about 150 MB):
#   bin/job1949c.sh       the broker body (this folder)
#   job/drive1949.py      the driver (../drive1949.py), job/prompt-long.txt the served-length prompt (../prompt-long.txt)
#   env/c21.env           task 1946's env block on the box without the split key (the job sets it per process)
#   job.env               TT_METAL_HOME of build 91b739f8f40b (send.sh wants it non-empty)
# Task 1946's staging (weights, tree, build, models, pictures, voice) is read in place, never changed.
# It ends with STAGE_DONE after the check mode found no file missing. /mnt/raid must keep 150 G free.
# Undo: ssh yyz2-c21u08 rm -rf --one-file-system /mnt/raid/smarton/fasth3-c21u08/t1949
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); P=$(dirname "$HERE")
BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1949; S=$T/t1946
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
free=$($SSH $BOX "df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9")
[ "$free" -ge 150 ] || { echo "stage: /mnt/raid has $free G free, under 150 G: nothing staged"; exit 75; }
python3 -m py_compile "$P/drive1949.py"; bash -n "$HERE/job1949c.sh"
$SSH $BOX "mkdir -p $Q/bin $Q/env $Q/job $Q/cwd $Q/rc $Q/jobs $Q/out $Q/home $Q/tmp && grep -v '^MINIMAX_H3_AUDIO_T_SHARD=' $S/env/c21.env > $Q/env/c21.env.new && echo TT_METAL_HOME=$T/build-91b739f8f40b > $Q/job.env.new"
scp -q -o BatchMode=yes $HERE/job1949c.sh $BOX:$Q/bin/job1949c.sh.new
scp -q -o BatchMode=yes $P/drive1949.py $BOX:$Q/job/drive1949.py.new
scp -q -o BatchMode=yes $P/prompt-long.txt $BOX:$Q/job/prompt-long.txt.new
$SSH $BOX "cd $Q && mv bin/job1949c.sh.new bin/job1949c.sh && mv job/drive1949.py.new job/drive1949.py && mv job/prompt-long.txt.new job/prompt-long.txt && mv env/c21.env.new env/c21.env && mv job.env.new job.env && sha256sum bin/job1949c.sh job/drive1949.py | cut -c1-16,65-"
sha256sum $HERE/job1949c.sh $P/drive1949.py | cut -c1-16
$SSH $BOX "bash $Q/bin/job1949c.sh stage check plain+voice8+voice" && echo "STAGE_DONE free $free G"
