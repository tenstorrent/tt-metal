#!/bin/bash
# t1048 chain for the exact-math split (SPLIT-RULE.txt; the coordinator's update of 08:44 PST 11-30): the five
# exactness switches, each alone on the served math (Turbo, 8 forwards, Euler, Sol; one model load an arm, several
# arms a broker job through runsplit1048.sh), scored by split1048.py; then, when the rule picks one or two switches,
# the confirm arm on Mystic 0.25 dense. At most 3 broker jobs that ran, for all of it (600 s, preemptable, never 1200).
#   chain1048s.sh <commit> [name]   launched with: ttp detach <name> --idle-ok "waits on the blx04 broker" -- ...
# The scoring starts only once split1048.ready exists. Results: <name>.results (PST); <name>.scored once the result
# note is out; <name>.done holds the exit code at the end.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1048; P=/home/smarton/fasth3/tt-metal/tt-project
DEST=/home/smarton/fasth3/private/dense-parity-v1t/slow-camera-switches/exact-split
SHA=${1:?commit}; N=${2:-chain1048s}; S=${SHA:0:12}
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
export FH_URGENT_TASK=t1048
source $P/harness/templates/chain/chainlib.sh
M=$D/$N.done; rm -f "${D:?}/${N:?}.done" "${D:?}/${N:?}.scored"
CHAIN_STATE=$D/$N.state; CHAIN_LOG=$D/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=7
FAIL=0; JOBS=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $D/$N.results; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
clips() { ls $R/out/$S-turbo-split_*/*.mp4 $R/out/$S-mystic-subset/*.mp4 2>/dev/null | grep -vc tmp || true; }
split_done() { local x; for x in sdpa vae agmm qkv ffup; do [ -e $R/out/$S-turbo-split_$x/done ] || return 1; done; }
subset_done() { [ -e $R/out/$S-mystic-subset/done ]; }
IDS=
phase() {  # phase <tag> <spec> <test that passes once the phase's clips are all on disk>; jobs that ran count to 3
  local tag=$1 spec=$2 fin=$3 t=0 rc L hold n ev
  while [ $JOBS -lt 3 ] && [ $t -lt 30 ] && ! $fin; do
    t=$((t + 1))
    bash $D/runsplit1048.sh "$SHA" "$(sed -n 's/^CMD=.* //p' $spec)" check >> $D/$N.log 2>&1 || { say "$tag.$t input check failed (nothing submitted): $(tail -2 $D/$N.log | head -1)"; FAIL=13; return 1; }
    rc=0; chain_job $tag.$t $D/blx04-submit.sh $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$tag.$t job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$tag.$t job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    JOBS=$((JOBS + 1)); IDS="$IDS $CHAIN_JOB_ID"
    if [ -n "$CHAIN_JOB_ID" ] && ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 20 || echo 120)); then
      printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $D/$N.safety_stop
      ttp progress report failure --key t1048-safety "device fault after our job $CHAIN_JOB_ID: stopped, no retry" || true
      FAIL=99; return 1
    fi
    say "$tag.$t job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc clips=$(clips) jobs_ran=$JOBS of 3 box=blx04"
    [ "$CHAIN_JOB_EXIT" = 0 ] && continue
    [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ] || [ "$CHAIN_JOB_EXIT" = 7 ] || { FAIL=1; return 1; }
    [ "$CHAIN_JOB_EXIT" = 7 ] || sleep 120  # a user's job took the box (users go first): the next try waits its turn and resumes
  done
  return 0
}
score() { $P/harness/bin/fasth3-cpu $PY -I $D/split1048.py score 2>> $D/$N.log | tee -a $D/$N.log | sed -n 's/^ROWS: //p' | tail -1; }
ttp obligation progress o278 "t1048 exact-math split (which of the five exactness switches carries the shimmer gain): submitting the first of at most 3 blx04 jobs $(now); rule written first: $D/SPLIT-RULE.txt" >> $D/$N.log 2>&1 || true
phase split $D/spec-turbo-split.txt split_done || true
[ $FAIL != 99 ] || exit 0
k=failure; ! split_done || k=result
ttp progress report $k --key t1048-split "exact-math split at $S: blx04 jobs$IDS, $(clips) of 20 split clips on disk, last exit=$CHAIN_JOB_EXIT status=$CHAIN_JOB_STATUS" || true
n=0; until [ -e $D/split1048.ready ]; do
  n=$((n + 1)); [ $n -le 120 ] || { say "split1048.ready still missing after 60 min: clips on disk, nothing scored"; FAIL=14; exit 0; }
  sleep 30; done
rows=$(score) || true
say "score: ${rows:-none (failed: see $N.log)}"
$P/harness/bin/fasth3-cpu $PY -I $D/split1048.py pairs >> $D/$N.log 2>&1 || say "pairs failed (see $N.log)"
conf="the confirm arm (Mystic 0.25 dense with the pick) is next"
if ! split_done; then conf="no confirm arm: the split is not complete after $JOBS jobs (fail=$FAIL)"
elif ! grep -q '[a-z]' $R/subset.pick 2>/dev/null; then conf="no confirm arm: the rule picks no one or two switches"
elif [ $JOBS -ge 3 ]; then conf="no confirm arm: the split used all 3 jobs"; fi
ttp note "result: exact-math split, 10Eros-Max v1.0 Turbo 8 forwards Euler, each exactness switch alone on the served math (blx04 jobs$IDS, scored $(now)): ${rows:-no rows (see $D/$N.log)} Then: $conf. Folder: $DEST (SPLIT.txt, index.html with a side-by-side per clip, base left, arm right; rule RULE.txt, written before the first job). No default changes: a proposal." >> $D/$N.log 2>&1 || true
echo "$(now)" > $D/$N.split_scored
if [ "${conf:0:2}" != no ]; then
  phase subset $D/spec-mystic-subset.txt subset_done || true
  [ $FAIL != 99 ] || exit 0
  rows=$(score) || true
  say "score with the confirm arm ($(cat $R/subset.pick)): ${rows:-none (failed: see $N.log)}"
  $P/harness/bin/fasth3-cpu $PY -I $D/split1048.py pairs >> $D/$N.log 2>&1 || say "pairs failed (see $N.log)"
  ttp note "result: exact-math split with the confirm arm, Mystic 0.25 8 forwards Euler dense with $(cat $R/subset.pick) (blx04 jobs$IDS, scored $(now)): ${rows:-no rows (see $D/$N.log)} Folder: $DEST. No default changes: a proposal." >> $D/$N.log 2>&1 || true
else
  say "$conf"
fi
echo "$(now)" > $D/$N.scored
ttp obligation progress o278 "t1048 exact-math split scored $(now) (blx04 jobs$IDS): ${rows:0:700} Folder: $DEST" >> $D/$N.log 2>&1 || true
# after the notes: the background rows, VBench, the page with both
$P/harness/bin/fasth3-cpu $PY $P/t990/bgstab.py --pairs $DEST/bg-pairs.txt --out $DEST/bg-rows.jsonl >> $D/$N.bg.log 2>&1 || say "bgstab ended $? (see $N.bg.log)"
$P/harness/bin/fasth3-cpu $PY -I $D/split1048.py page >> $D/$N.log 2>&1 || say "page failed (see $N.log)"
if [ -s $DEST/vbench.list ]; then
  $P/harness/bin/fasth3-score --list $DEST/vbench.list >> $D/$N.vb.log 2>&1 || say "VBench ended $? (see $N.vb.log)"
  $P/harness/bin/fasth3-cpu $PY -I $D/split1048.py page >> $D/$N.log 2>&1 || say "page failed (see $N.log)"
fi
say "chain done fail=$FAIL jobs_ran=$JOBS ids=$IDS"
