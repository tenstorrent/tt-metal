#!/bin/bash
# t1739 (copy of t1736/run1736.sh, labels fl1739-<arm>), box side (yyz2-d35u02): the arm blocks of one device job, one after the other in one hold of the lane lock.
#   ttp lock yyz2-d35u02 -- ssh -o BatchMode=yes yyz2-d35u02 /mnt/raid/smarton/fasth3-d35u02/bin/run1739.sh \
#     <tag> <budget s, 150..570> <arm>=<plan> [<arm>=<plan> ...]
# arm: stock (no env file), sol6, lofi3456, sol5d1 (first forward dense), sol6lofi, sol6t10 (tau 1.0) (tasks/t1736-<arm>.env). Each arm is one run of
# job1736.sh (its own process and device open) with the seconds left of the one budget; an arm with under 150 s left
# is not started (exit 7 = send it again: the driver renders only clips that have no mp4 yet). After each arm: the
# files written to the kernel cache after that arm's warm-up clip ended (0 = no kernel build in its timed clips).
# No reset, no chip write, no sudo. Exit 0 all arms done, 7 send again, 6 an arm failed, 75 busy or not usable yet.
set -uo pipefail
TAG=${1:?tag}; BUDGET=${2:?budget}; shift 2
T=/mnt/raid/smarton/fasth3-d35u02; START=$(date +%s)
say() { echo "run1739 $(TZ=America/Los_Angeles date '+%H:%M:%S PST'): $*"; }
case $TAG in ''|*[!a-z0-9]*) echo "tag: a-z and 0-9"; exit 2 ;; esac
case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
[ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
[ -e $T/READY ] || [ -e $T/USABLE ] || { say "no READY or USABLE file in $T yet (task 1731); nothing opened"; exit 75; }
[ ! -e $T/HOLD ] && [ ! -e $T/NOT-USABLE ] || { say "HOLD or NOT-USABLE in $T; nothing opened"; exit 75; }
# the exit code as a file: the sender reads it, so a dropped connection loses nothing (job a lost its end that way)
mkdir -p $T/jobs; trap 'echo $? > $T/jobs/run1739-$TAG.rc' EXIT
CHILD=; STOP=
trap 'STOP=1; [ -n "$CHILD" ] && kill -TERM $CHILD 2> /dev/null' TERM HUP INT
out=0
for a in "$@"; do
  arm=${a%%=*}; plan=${a#*=}
  case $arm in stock) more= ;; sol6|lofi3456|sol5d1|sol6lofi|sol6t10|sol36|sol46|sol56|sol36t10|sol46t10|sol56t10) more=t1736-$arm.env ;; *) echo "arm: stock, sol6, lofi3456, sol5d1 or sol6lofi"; exit 2 ;; esac
  label=fl1739-$arm
  [ -z "$STOP" ] || { say "$arm not started: stopped"; out=7; break; }
  left=$((START + BUDGET - $(date +%s)))
  [ $left -ge 150 ] || { say "$arm not started: $left s left of $BUDGET"; out=7; break; }
  say "arm $arm: label $label, $left s left, load $(cut -d' ' -f1 /proc/loadavg), free $(awk '/MemAvailable/ {printf "%d GiB", $2 / 1048576}' /proc/meminfo)"
  $T/bin/job1739.sh flash $TAG-$arm $left $label "$plan" $more &
  CHILD=$!; wait $CHILD; rc=$?
  while kill -0 $CHILD 2> /dev/null; do wait $CHILD; rc=$?; done
  CHILD=
  w=$(ls $T/out/$label/$label-w*-t-s44.json 2> /dev/null | head -n 1)
  if [ -n "$w" ]; then
    say "arm $arm rc $rc: kernel cache files written after its warm-up clip: $(find $T/cache/jit -type f -newer "$w" 2> /dev/null | wc -l)"
  else
    say "arm $arm rc $rc: no warm-up record"
  fi
  case $rc in 0) ;; 7) out=7; break ;; 75) out=75; break ;; *) out=6; break ;; esac
done
say "end $TAG after $(($(date +%s) - START)) s, rc $out, load $(cut -d' ' -f1 /proc/loadavg)"
exit $out
