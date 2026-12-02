#!/bin/bash
# early1122.sh <tag> <label> <clip name>...: wait until a job has kept the named clips, export them (playable clips only: no crops, no
# measures) and notify the folder: the updates of 23:00 and 23:17 PST 12-01 ("the minute each clip exists, notify its path, before crops
# or reading"). CPU only; started detached or by seq1122.sh.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
R=/home/smarton/fasth3/data/t1122
TAG=$1; LABEL=$2
shift 2
end=$(($(date +%s) + 36000))
while :; do
  ok=1
  for n in "$@"; do [ -e $R/out/$LABEL/$n.json ] || ok=0; done
  [ $ok = 1 ] && break
  [ "$(date +%s)" -ge $end ] && { echo "early1122 $TAG: the clips were not kept within 10 h; no notify sent"; exit 1; }
  sleep 5
done
echo "early1122 $TAG: clips kept at $(date -u +%H:%M:%S) UTC"
(cd $R/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1122.py --export $LABEL) >> $D/early.$TAG.post.log 2>&1
echo "early1122 $TAG: export rc=$? at $(date -u +%H:%M:%S) UTC"
/home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/early1122.py "$@" > $D/early.$TAG.notify.txt || { echo "early1122 $TAG: no text"; exit 1; }
cat $D/early.$TAG.notify.txt
$P/harness/bin/ttp notify --severity normal "$(cat $D/early.$TAG.notify.txt)"
echo "early1122 $TAG: notify rc=$? at $(date -u +%H:%M:%S) UTC"
$P/harness/bin/ttp progress report result --key "early.$TAG" "clips of $LABEL exported and their paths notified: $*" || true
