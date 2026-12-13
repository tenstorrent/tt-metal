#!/bin/bash
# job1717bf.sh <tag> <budget> <label> fl <plan> [build] [eager] [serve]: task 1717 part B's job body for f201's broker
# (a copy of task 1707's job1707f.sh).
# Runs t1717/job1717b.sh run ... (which holds the lane lock, checks 32 chips, stops its driver by a stop file) and writes
# t1717/res/<tag>: DONE | STOPPED | REFUSED <why> | FAILED, with rc, the seconds held and the end time.
# Exit 0 for all but FAILED (6): the broker runs its chip check only after a job that failed with chips open.
set -uo pipefail
T=/home/smarton/fasth3-f201; Q=$T/t1717
TAG=${1:?tag}; shift
case $TAG in *[!A-Za-z0-9_-]*) echo "job1717bf: tag: letters, digits, _ and -"; exit 2 ;; esac
mkdir -p $Q/res || exit 3
S0=$(date +%s)
bash $Q/job1717b.sh run "$TAG" "$@" &
C=$!
trap 'kill -TERM $C 2> /dev/null' TERM HUP INT
rc=0
while :; do wait $C; rc=$?; kill -0 $C 2> /dev/null || break; done
if [ $rc -gt 128 ]; then wait $C; r2=$?; [ $r2 = 127 ] || rc=$r2; fi
case $rc in 0) W=DONE ;; 7) W=STOPPED ;; 75) W="REFUSED busy" ;; 4) W="REFUSED chips" ;; 3) W="REFUSED missing" ;; 2) W="REFUSED usage" ;; *) W=FAILED ;; esac
L="$W rc=$rc held_s=$(($(date +%s) - S0)) end=$(TZ=America/Los_Angeles date '+%H:%M PST') load=$(cut -d' ' -f1 /proc/loadavg)"
echo "$L" > $Q/res/$TAG.tmp && mv $Q/res/$TAG.tmp $Q/res/$TAG
echo "RESULT1717 $TAG $L"
[ "$W" = FAILED ] && exit 6
exit 0
