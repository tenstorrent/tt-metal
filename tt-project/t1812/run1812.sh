#!/bin/bash
# Task 1812, project-host side: one box job under the caller's `ttp detach --lock yyz2-d35u02`.
#   run1812.sh <flash|lightx2v> <tag> <budget s>
# Starts job1812.sh on the box in a session of its own (an ssh drop does not end it or lose the lock here),
# then holds until its rc file is there. Exit: the box job's rc; 6 the start failed; 7 no rc in time.
set -uo pipefail
M=${1:?model}; TAG=${2:?tag}; BUD=${3:?budget}; Q=/mnt/raid/smarton/fasth3-d35u02/t1812
S="ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d35u02"
$S "cd $Q || exit 2; [ ! -e out/$TAG ] && [ ! -e tmp/$TAG.pid ] || exit 2; setsid nohup bash -c './job1812.sh $M $TAG $BUD; echo \$? > tmp/$TAG.rc' > tmp/$TAG.out 2>&1 < /dev/null & echo \$! > tmp/$TAG.pid" ||
  { echo "run1812: start failed rc $?"; exit 6; }
END=$(($(date +%s) + BUD + 90))
while [ "$(date +%s)" -lt $END ]; do
  r=$($S "cd $Q; if [ -e tmp/$TAG.rc ]; then cat tmp/$TAG.rc; else timeout 100 tail --pid=\$(cat tmp/$TAG.pid) -f /dev/null; echo wait; fi" 2> /dev/null) || r=wait
  case $r in
    wait | '') sleep 5 ;;
    *) $S "tail -n 15 $Q/tmp/$TAG.out"; echo "run1812: job rc $r"; exit "$r" ;;
  esac
done
echo "run1812: no rc file after $((BUD + 90)) s"; exit 7
