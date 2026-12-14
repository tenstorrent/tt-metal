#!/bin/bash
# t1841, project host: send the device dump job (task 1808's arm a2, seed 42, every forward dumped) to yyz2-d30u08
# through the box's device broker (tt-device-mcp run-bg, -t 600, preemptable; no direct device run).
#   send1841.sh          build the kit in the stage folder, copy it, check the box, submit one job, write its id to
#                        tt-project/t1841/devjob.id and return at once. With devjob.id present nothing is sent.
#   send1841.sh status   the broker's status of that job (and the job's exit code file, once it is there)
# Exit 0: sent (or already sent). 75: the box is not free or took no job (send again later). Else: failed.
# Box side: /mnt/raid/smarton/fasth3-t1841/dev (bin, out, cwd, home); out/a2-s42/DONE marks a whole dump.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal/tt-project/t1841
P1808=/home/smarton/fasth3/tt-metal/tt-project/t1808
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
S=/home/smarton/fasth3/data/flash-voice-authors/stage/fasth3-t1841
BOX=yyz2-d30u08; Q=/mnt/raid/smarton/fasth3-t1841/dev; T=/mnt/raid/smarton/fasth3-d30u08
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"

if [ "${1:-}" = status ]; then
  [ -s $R/devjob.id ] || { echo "send1841: no devjob.id, nothing was sent"; exit 2; }
  ID=$(head -n 1 $R/devjob.id | tr -c -d '0-9')
  [ -n "$ID" ] || { echo "send1841: devjob.id holds no job id"; exit 2; }
  $SSH $BOX "tt-device-mcp status -j $ID; echo \"job.rc: \$(cat $Q/out/job.rc 2> /dev/null || echo not written yet)\""
  exit $?
fi
[ $# = 0 ] || { echo "use: send1841.sh [status]"; exit 2; }
if [ -s $R/devjob.id ]; then
  echo "send1841: already sent, job $(head -n 1 $R/devjob.id) (nothing sent; \`send1841.sh status\` reads it)"
  exit 0
fi

# the kit: the driver, the box-side job, and drive1808.py which the driver loads
for f in $R/drive1841.py $R/devjob1841.sh $P1808/drive1808.py; do
  [ -s $f ] || { echo "send1841: missing $f"; exit 3; }
done
bash -n $R/devjob1841.sh || { echo "send1841: devjob1841.sh does not parse"; exit 3; }
[ -d $S ] || { echo "send1841: no stage folder $S"; exit 3; }
mkdir -p $S/dev/bin $S/dev/cwd $S/dev/out $S/dev/home || exit 3
cp $R/drive1841.py $R/devjob1841.sh $P1808/drive1808.py $S/dev/bin/ || exit 3
echo "TT_METAL_HOME=$T/build-a29b7b89691c" > $S/dev/job.env
(cd $S/dev && sha256sum bin/drive1841.py bin/devjob1841.sh bin/drive1808.py job.env) > $S/DEV.sha256 || exit 3
cp $S/DEV.sha256 $S/dev/DEV.sha256 || exit 3

[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "send1841: the box did not answer"; exit 75; }
timeout 300 $TTP copy -- rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" $S/dev/ yyz2-d30u08:/mnt/raid/smarton/fasth3-t1841/dev/ \
  || { echo "send1841: the copy failed"; exit 4; }
$SSH $BOX "cd $Q && sha256sum -c --quiet DEV.sha256 && command -v tt-device-mcp > /dev/null" \
  || { echo "send1841: the kit on the box is not the staged one, or the box has no tt-device-mcp"; exit 4; }

timeout 40 $TTP occupancy yyz2-d30u08 --step test; rc=$?
case $rc in
0) ;;
75 | 1 | 124) echo "send1841: occupancy says stay off or did not answer (exit $rc); nothing sent"; exit 75 ;;
*) echo "send1841: occupancy failed (exit $rc); nothing sent"; exit $rc ;;
esac

$SSH $BOX "cd $Q/cwd && tt-device-mcp run-bg -w $Q/cwd -e $Q/job.env -t 600 --preemptable 'bash $Q/bin/devjob1841.sh'" > $R/devjob.submit 2>&1
ID=$(grep -o -E "Job [0-9]+" $R/devjob.submit | head -n 1 | awk '{print $2}')
[ -n "$ID" ] || { echo "send1841: the broker took no job: $(tail -n 2 $R/devjob.submit | tr '\n' ' ' | cut -c1-300)"; exit 75; }
echo "$ID" > $R/devjob.id
echo "send1841: job $ID sent at $(TZ=America/Los_Angeles date +%H:%M:%S) PST; \`send1841.sh status\` reads it; the dump goes to $BOX:$Q/out/a2-s42"
exit 0
