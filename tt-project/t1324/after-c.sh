#!/bin/bash
# after-c.sh <after-b rc file> <after-b pid> <deadline epoch>: the model-free end of task 1324's candidate arm
# (written in run 4854). after-b.sh holds chain c (the M-E job, 1120x640 Euler, 10 seeds); its submit waits on the
# blx04 disk check (harness/bin/fasth3-blx04-disk). This step waits for after-b to end, re-makes the table (after-b
# does not after chain c), the pose rows, the sheets and the pages, and, only when the table names M-E AS THE FIX,
# runs step4d.py (rows d). It writes after-c.status (named | not-named | no-clips | no-job) and after-c.summary.txt.
# Deadline: when no M-E job was submitted by <deadline epoch>, it stops after-b and its chain (this task's own
# processes, by pid) and ends with "no-job", so the task does not sleep for ever on a refusing disk check.
set -u
RC=${1:?after-b rc file}; BP=${2:?after-b pid}; DL=${3:?deadline epoch}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1324; X=/home/smarton/fasth3/private/head-dip-rate
CPU=$P/harness/bin/fasth3-cpu; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
say() { echo "$(now) after-c: $*"; }
submitted() { grep -qE "^c\.1[[:space:]]+job[[:space:]]+[0-9]+" $D/c.state 2>/dev/null; }
cd $P || exit 2
while [ ! -e "$RC" ]; do
  if [ "$(date +%s)" -ge "$DL" ] && ! submitted; then
    say "deadline: no M-E job was submitted (last reason: $(cut -c1-220 $D/c.refused 2>/dev/null)); stopping after-b (pid $BP) and its chain"
    kids=$(ps -o pid= --ppid "$BP" 2>/dev/null | tr '\n' ' ')
    case "$(tr '\0' ' ' < /proc/$BP/cmdline 2>/dev/null)" in *after-b.sh*) kill -TERM "$BP" $kids 2>/dev/null ;; esac
    sleep 5
    submitted && say "WARNING: a job id appeared in c.state at the stop: $(tail -n 1 $D/c.state | cut -c1-80)"
    echo no-job > $D/after-c.status
    say "end: no-job"
    exit 0
  fi
  sleep 60
done
say "after-b ended, rc $(head -c 20 "$RC" | tr -d '\n')"
n=$(ls $X/clips 2>/dev/null | grep -c '^v1t-ex4s-10-f8-me-s[0-9]*\.mp4$')
say "M-E exports: $n"
$CPU $PY -I $D/measure1324.py table > $D/after-c.table.log 2>&1 || say "table failed"
$CPU $PY -I $D/pose1324.py pose > $D/after-c.pose.log 2>&1 || say "pose failed"
$CPU $PY -I $D/pose1324.py sheets >> $D/after-c.pose.log 2>&1 || say "sheets failed"
$CPU $PY -I $D/pose1324.py page >> $D/after-c.pose.log 2>&1 || say "pose page failed"
$CPU $PY -I $D/measure1324.py page >> $D/after-c.table.log 2>&1 || say "page failed"
CAND=$(grep -m1 "candidate M-E" $X/table.txt | sed 's/^ *//' | cut -c1-300)
say "candidate line: ${CAND:-none}"
st=not-named
[ "$n" -ge 1 ] || st=no-clips
case "$CAND" in
  *"NAMED AS THE FIX"*)
    st=named
    say "step 4d rows start"
    if $CPU $PY -I $D/step4d.py > $D/after-c.step4d.log 2> $D/after-c.step4d.err; then
      say "step 4d rows: $X/rows/step4d.txt"
    else
      say "step4d failed (see $D/after-c.step4d.err)"
    fi ;;
esac
{
  echo "status: $st; M-E exports: $n; candidate line: ${CAND:-none}"
  grep -m1 "verdict of part 3:" $X/table.txt
  grep "M-E" $X/table.txt | head -n 14
  grep "f8-me" $X/pose.txt | head -n 4
  tail -n 3 $D/c.state
} 2>/dev/null | cut -c1-420 > $D/after-c.summary.txt
echo $st > $D/after-c.status
say "end: $st"
