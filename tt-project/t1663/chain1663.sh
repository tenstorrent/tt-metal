#!/bin/bash
# t1663 chain, blx04 side (after t1637/chain1637.sh). Lane yyz2-d30u08, each job a direct run of job1663.sh under the
# lane's `ttp lock` (the lock is free for the other tasks between jobs), each 570 s at most:
#   1. wait for the staging job's rc file (75 min at most); not 0: `stage1663.sh big` here, 2 tries
#   2. `stage1663.sh scripts` (job1663.sh and drive1663.py to the lane), 3 tries
#   3. up to 6 jobs, tags j1..j6. A job that converts the transformer leaf, or stops on time, ends 7; a lost ssh is
#      255: the next tag follows. 0 = the arm's record and dumps are there. Busy (75: the occupancy check, the lock,
#      the job's own look at the chips, no ssh route): a minute later again, no tag used.
#   4. fetch out/t1663 (lxr-fl, job-j2, *.jsonl, run.log; no *.yuv, no file over 200 MB) to /home/smarton/fasth3/data/t1663
#   5. cmp1663.py against the CPU reference of task 1542, if that script is there -> CMP-1663.txt
# Ends with a line `CHAIN1663 DONE jobs=<n> cmp_rc=<rc>` (exit 0) or `CHAIN1663 FAILED: <what>` (exit 1); the exit
# code also goes to $D/chain/done. The tags that ran are in $D/chain/state: a relaunch goes on with the next tag.
# The chain signals nothing on the lane; a job ends by itself inside its budget.
# Usage: ttp detach --idle-ok "waits on the lane job" chain1663 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1663/chain1663.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1663; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1663; ST=$D/chain/state; DONE=$D/chain/done
STAGE_RC=${STAGE_RC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/6336/stage1663b.rc}
REF=/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --max-size=200m --exclude='*.yuv' --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }

if [ "${1:-}" = _job ]; then
  # inside the lock: _job <lane> <lane folder> <tag> <budget>. The route to the lane drops now and then: the job is
  # sent only over a route that answers (none in 8 tries: 75, not started, no tag used). After a lost ssh the lock is
  # kept until the job has ended on the box (it ends by itself inside its budget), so nobody starts on chips our job
  # still holds
  shift; BOX=$1; T=$2; shift 2
  up=; for _ in $(seq 8); do if $SSH $BOX true; then up=1; break; fi; sleep 15; done
  [ -n "$up" ] || { echo "chain1663 _job: no ssh route to $BOX in 8 tries; the job was not started"; exit 75; }
  $SSH -o ServerAliveInterval=30 $BOX $T/bin/job1663.sh run "$@"; rc=$?
  if [ $rc = 255 ]; then
    for _ in $(seq 42); do sleep 15; $SSH $BOX "flock -n $T/job.lock true" && break; done
  fi
  exit $rc
fi

mkdir -p $D/chain || exit 1
rm -f $DONE
trap 'rc=$?; echo $rc > $DONE' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
touch $ST

# 1. the staging job (started before this chain): its rc file; anything but 0, or no file after 75 min: stage here
n=0
while [ ! -s $STAGE_RC ] && [ $n -lt 150 ]; do
  [ $((n % 10)) = 0 ] && say "waiting for the staging job's rc file $STAGE_RC ($((n / 2)) of 75 min)"
  n=$((n + 1)); sleep 30
done
src=$(cat $STAGE_RC 2> /dev/null | tr -d ' \t\n')
if [ "$src" = 0 ]; then
  say "staging: rc 0 in $STAGE_RC"
else
  say "staging: rc '${src:-no file}' in $STAGE_RC; stage1663.sh big runs here"
  ok=
  for i in 1 2; do
    bash $H/stage1663.sh big > $D/chain/stage-big-$i.log 2>&1; rc=$?
    if [ $rc = 0 ] && grep -q 'STAGE1663 OK$' $D/chain/stage-big-$i.log; then ok=1; break; fi
    say "stage big try $i of 2: rc=$rc: $(grep -a . $D/chain/stage-big-$i.log | tail -n 1 | cut -c1-240)"
  done
  [ -n "$ok" ] || { echo "CHAIN1663 FAILED: staging"; exit 1; }
  say "staging: done here (try $i)"
fi

# 2. the job body and the driver to the lane
ok=
for i in 1 2 3; do
  bash $H/stage1663.sh scripts > $D/chain/stage-scripts.log 2>&1; rc=$?
  if [ $rc = 0 ] && grep -q 'STAGE1663 SCRIPTS OK' $D/chain/stage-scripts.log; then ok=1; break; fi
  say "stage scripts try $i of 3: rc=$rc: $(grep -a . $D/chain/stage-scripts.log | tail -n 1 | cut -c1-240)"; sleep 15
done
[ -n "$ok" ] || { echo "CHAIN1663 FAILED: scripts"; exit 1; }
say "scripts: $(grep -a 'STAGE1663 SCRIPTS OK' $D/chain/stage-scripts.log | tail -n 1 | cut -c1-200)"

job() {  # job <tag>: 0 done, 7 stopped on time, 255 ssh lost, 75 busy for 90 min, 90 the occupancy check failed, else failed
  local tag=$1 rc n=0
  while :; do
    $TTP occupancy $BOX --step test > $D/chain/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "$tag: occupancy check rc=$rc: $(tail -n 1 $D/chain/$tag.occ | cut -c1-200)"; return 90; }
    if [ $rc = 0 ]; then
      $TTP lock $LOCK -- bash $H/chain1663.sh _job $BOX $T $tag 570 > $D/chain/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    n=$((n + 1)); [ $n -ge 90 ] && break
    say "$tag: the lane or its lock is busy (75), wait $n of 90; again in 60 s"; sleep 60
  done
  # the job's own start line has the lane's load
  say "$tag: $(grep -a 'job1663 .*: start ' $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-330)"
  say "$tag rc=$rc: $(grep -a . $D/chain/$tag.log 2> /dev/null | tail -n 1 | cut -c1-220)"
  return $rc
}

# 3. the jobs: the first with rc 0 ends the loop; a tag in the state file ran already and is never sent again
if grep -q ' rc=0$' $ST; then
  say "jobs: the state has a done job ($(grep ' rc=0$' $ST | tail -n 1)); on to the fetch"
else
  got=
  for tag in j1 j2 j3 j4 j5 j6; do
    if grep -q "^$tag " $ST; then say "$tag: ran already ($(grep "^$tag " $ST | tail -n 1))"; continue; fi
    job $tag; rc=$?
    case $rc in 75|90) ;; *) echo "$tag rc=$rc" >> $ST ;; esac  # 75 and 90: the job did not start
    last=$(grep -a 'T1663 ' $D/chain/$tag.log 2> /dev/null | grep -avE 'T1663 body ends|T1663 stop raised' | tail -n 1 | cut -c1-200)
    $TTP progress report result --key job-$tag "rc=$rc ${last:-no T1663 line}" > /dev/null 2>&1 || true
    case $rc in
    0) got=1; break ;;
    7|255) ;;
    *) echo "CHAIN1663 FAILED: job $tag rc=$rc"; tail -n 20 $D/chain/$tag.log 2> /dev/null | cut -c1-300; exit 1 ;;
    esac
  done
  [ -n "$got" ] || { echo "CHAIN1663 FAILED: no done after 6 jobs"; exit 1; }
fi
NJ=$(grep -c ' rc=' $ST)

# 4. the fetch: the arm's record and dumps, the job's records, the logs (rsync resumes; 30 tries 15 s apart)
rs() {  # rs <what> <rsync args...>
  local what=$1 i rc=1; shift
  for i in $(seq 30); do
    "${RS[@]}" "$@" >> $D/chain/fetch.log 2>&1; rc=$?
    [ $rc = 0 ] && return 0
    say "fetch $what: rsync try $i of 30 rc=$rc: $(tail -n 1 $D/chain/fetch.log | cut -c1-160)"; sleep 15
  done
  return $rc
}
mkdir -p $D/lxr-fl $D/job-j2 || { echo "CHAIN1663 FAILED: fetch"; exit 1; }
if rs lxr-fl $BOX:$T/out/t1663/lxr-fl/ $D/lxr-fl/ && rs job-j2 $BOX:$T/out/t1663/job-j2/ $D/job-j2/ \
  && rs logs --include='*.jsonl' --include='run.log' --exclude='*' $BOX:$T/out/t1663/ $D/ && [ -s $D/lxr-fl/arm.json ]; then
  say "fetch: $(ls $D/lxr-fl | grep -c '\.pt$') .pt files and arm.json in $D/lxr-fl, $(du -sh $D/lxr-fl | cut -f1)"
else
  echo "CHAIN1663 FAILED: fetch"; exit 1
fi

# 5. the compare with the CPU reference (CPU only, through fasth3-cpu); its rc is recorded, not judged here
CMP=none
if [ -e $H/cmp1663.py ]; then
  (cd /home/smarton/fasth3/tt-metal/tt-project && harness/bin/fasth3-cpu python3 -I t1663/cmp1663.py $D/lxr-fl $REF > $D/CMP-1663.txt 2>&1); CMP=$?
  first=$(grep -a -m1 '^FIRST:' $D/CMP-1663.txt | cut -c1-300)
  say "compare rc=$CMP: ${first:-no FIRST line in $D/CMP-1663.txt}"
  $TTP progress report result --key compare "${first:-cmp1663.py rc=$CMP, no FIRST line in $D/CMP-1663.txt}" > /dev/null 2>&1 || true
else
  say "compare: no $H/cmp1663.py, not run"
fi

# 6.
echo "CHAIN1663 DONE jobs=$NJ cmp_rc=$CMP"
exit 0
