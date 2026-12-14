#!/bin/bash
# t1808: run the reader (read1808.py) on the box's CPUs for one set and pull what it wrote. CPU only, no device.
# Use: ttp lock --cpu yyz2-d30u08 -- bash read1808.sh <voice|sheet>
# The box is ours until 20:40 PST of 12-13 (coordinator update of 18:25 PST; the spec said 19:10): the read's time limit ends at 20:38 PST.
set -u
R=/home/smarton/fasth3/tt-metal; C=$R/tt-project/t1808
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=/mnt/raid/smarton/fasth3-t1793; W=$T/tree-b5fe2096ada7
D=/home/smarton/fasth3/data/flash-voice-arms
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
SET=${1:?set}
case $SET in voice | sheet | sheetf) ;; *) echo "set voice|sheet|sheetf"; exit 2 ;; esac
LEFT=$((1797223080 - $(date +%s))); [ $LEFT -gt 700 ] && LEFT=700
[ $LEFT -ge 60 ] || { echo "read1808.sh: under a minute to 20:38 PST, not started"; exit 8; }
[ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { echo "the box did not answer"; exit 75; }
rsync -a --timeout=60 -e "$SSH" $C/read1808.py $BOX:$Q/bin/ || exit 75
$SSH $BOX "mkdir -p $Q/out/t1808/read/$SET && cd $Q/cwd && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
  nice -n 19 timeout $LEFT $T/venv/bin/python -u $Q/bin/read1808.py $Q $W/models/tt_dit/tests/models/ltx/tools $SET" 2>&1 | cut -c1-1000
rc=${PIPESTATUS[0]}
mkdir -p $D/read/$SET
rsync -a -z --timeout=300 -e "$SSH" $BOX:$Q/out/t1808/read/$SET/ $D/read/$SET/ || echo "pull failed"
echo "read1808.sh $SET rc $rc at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exit $rc
