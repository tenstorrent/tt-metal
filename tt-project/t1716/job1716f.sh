#!/bin/bash
# job1716f.sh <tag> <both|before|after> <plan>: task 1716's before/after job body for f201's broker.
# Arm before = tree 2714361fe8e8, arm after = tree 2e1ce1686eb7 (the landed cut). Each arm runs the whole plan in one
# process (t1716/job1716.sh run ..., which holds the lane lock, checks 32 chips and stops its driver by a stop file)
# under the label <tag>-<arm>. both: 280 s an arm inside one broker job of 600 s; one arm alone: 570 s.
# Writes t1716/res/<tag>: DONE | STOPPED | REFUSED <why> | FAILED, with each arm's rc. Exit 0 for all but FAILED (6).
set -uo pipefail
T=/home/smarton/fasth3-f201; Q=$T/t1716
TAG=${1:?tag}; MODE=${2:?both, before or after}; PLAN=${3:?plan}
case $TAG in *[!a-z0-9-]*) echo "job1716f: tag: a-z, digits and -"; exit 2 ;; esac
case $MODE in both) ARMS="before after"; EACH=280 ;; before | after) ARMS=$MODE; EACH=570 ;; *) echo "job1716f: mode: both, before or after"; exit 2 ;; esac
mkdir -p $Q/res || exit 3
S0=$(date +%s); C=; TERMED=0; W=DONE; RCS=
trap 'TERMED=1; [ -n "$C" ] && kill -TERM $C 2> /dev/null' TERM HUP INT
for arm in $ARMS; do
  [ $TERMED = 1 ] && { W=STOPPED; RCS="$RCS $arm=term"; break; }
  case $arm in before) TREE=2714361fe8e8 ;; *) TREE=2e1ce1686eb7 ;; esac
  left=$((S0 + 575 - $(date +%s))); b=$EACH; [ $b -gt $left ] && b=$left
  if [ $b -lt 150 ]; then echo "ARM1716 $TAG $arm tree=$TREE skipped: $left s left"; [ "$W" = DONE ] && W=STOPPED; RCS="$RCS $arm=skip"; continue; fi
  A0=$(date +%s)
  T1716_TREE=$TREE bash $Q/job1716.sh run "$TAG-$arm" $b "$TAG-$arm" ref "$PLAN" build &
  C=$!
  rc=0
  while :; do wait $C; rc=$?; kill -0 $C 2> /dev/null || break; done
  if [ $rc -gt 128 ]; then wait $C; r2=$?; [ $r2 = 127 ] || rc=$r2; fi
  C=
  echo "ARM1716 $TAG $arm tree=$TREE rc=$rc held_s=$(($(date +%s) - A0)) load=$(cut -d' ' -f1 /proc/loadavg)"
  RCS="$RCS $arm=$rc"
  case $rc in
  0) ;;
  7) [ "$W" = DONE ] && W=STOPPED ;;
  75) W="REFUSED busy"; break ;;
  4) W="REFUSED chips"; break ;;
  3) W="REFUSED missing"; break ;;
  2) W="REFUSED usage"; break ;;
  *) W=FAILED; break ;;
  esac
done
L="$W arms:$RCS held_s=$(($(date +%s) - S0)) end=$(TZ=America/Los_Angeles date '+%H:%M PST') load=$(cut -d' ' -f1 /proc/loadavg)"
echo "$L" > $Q/res/$TAG.tmp && mv $Q/res/$TAG.tmp $Q/res/$TAG
echo "RESULT1716 $TAG $L"
[ "$W" = FAILED ] && exit 6
exit 0
