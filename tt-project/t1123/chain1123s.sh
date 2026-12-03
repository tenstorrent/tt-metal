#!/bin/bash
# chain1123s.sh <name> <label> <plan> [<optional plan>|-] [<max jobs, default 2>]   (a copy of task #1140's chain1140.sh)
# One named job of task #1123 on blx04's broker: run1123s.sh <ltx-rt commit> <label> 570 <plan> <optional plan> (600 s,
# preemptable). A job that kept only part of its plan (exit 7), or that a preempt or a kill ended, is followed by
# one more that renders the rest (the driver skips kept clips). A job cancelled or expired in the queue never started
# and is no try. After each job post1123s.py exports the kept clips (crf 17) into the result folder and each new clip
# is sent by notify with its path; no measure runs. The first job that misses the label's own leaf converts and writes it.
# The chain's state, log and spec are in chains/ beside this script.
# Launch: ttp detach --idle-ok "waits on the blx04 broker" <name> -- bash chain1123s.sh <name> <label> <plan> ...
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1123; C=$D/chains; P=/home/smarton/fasth3/tt-metal/tt-project
N=${1:?name}; LABEL=${2:?label}; PLAN=${3:?plan}; OPT=${4:--}; MAXJOBS=${5:-2}; CAP=19
SHA=${T1123S_SHA:-$(cat $R/tree-b6a097564b9a/COMMIT)}; RUN=${T1123S_RUN:-run1123s.sh}; TREE=${T1123S_TREE:-ltx-rt}
O=/home/smarton/fasth3/private/lightx2v-10eros
export FH_URGENT_TASK=t1123
source $P/harness/templates/chain/chainlib.sh
mkdir -p $C $R/sent $R/tmp $O/clips $O/strips
M=$C/$N.done; rm -f "$M"
CHAIN_STATE=$C/$N.state; CHAIN_LOG=$C/$N.log; CHAIN_SSH=; CHAIN_SUBMIT_TRIES=1000; CHAIN_SUBMIT_WAIT=60; CHAIN_PLAN=1
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
say() { echo "$* $(now)" >> $C/$N.results; }
state() { echo "$(ls $R/out/$LABEL/*.json 2>/dev/null | grep -c . || true) clips kept under $LABEL"; }
ran() { sort -u $C/$N.ran 2>/dev/null | grep -c . || true; }
ran_all() { cat $C/*.ran 2>/dev/null | sort -u | grep -c . || true; }
device_fault_after() {
  local id=$1 L; sleep ${2:-20}
  L=$(ls -t /var/log/tt-device-broker/*_"$id".log 2>/dev/null | head -1)
  if [ -n "$L" ] && grep -aqE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L"; then
    grep -aE 'fell off the PCIe bus|did NOT come back|did NOT verify healthy|power.cycl' "$L" | head -3; return 0; fi
  return 1
}
running_id() { tt-device-mcp status 2>/dev/null | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 0 } r && $1 ~ /^[0-9]+$/ { print $1; exit }'; }
place() { tt-device-mcp status 2>/dev/null | awk -v id="$1" '/^QUEUED/ { q = 1; next } /^RECENT/ { q = 0 } q && $2 == id { print $1; f = 1; exit } END { if (!f) print "0 (running or ended)" }'; }
submit() {  # the submit script, and a note the moment the broker has the job
  local out rc=0 id
  out=$($D/blx04-submit.sh "$1" 2>&1) || rc=$?
  printf '%s\n' "$out"
  id=$(printf '%s\n' "$out" | sed -n 's/^job=\([0-9][0-9]*\).*/\1/p' | head -1)
  [ -z "$id" ] || ttp note "task #${TASKNO:-1123} $N: blx04 job $id ($LABEL on $TREE ${SHA:0:12}; plan $PLAN; optional $OPT) submitted $(now), place $(place "$id") in line, 600 s preemptable" >> $C/$N.log 2>&1 || true
  return $rc
}
what() {  # a clip's name in plain words
  local b=$1 m w
  case ${b%%-*} in s3m100) m="Sulphur 3 + Mystic V5 at 1.0, full steps" ;; s3m025) m="Sulphur 3 + Mystic V5 at 0.25, full steps" ;;
    s3m025lx) m="Sulphur 3 + Mystic 0.25 + LightX2V (video shift 6, audio shift 3)" ;; s3m025hf) m="Sulphur 3 + Mystic 0.25 + HyperFlow (video shift 12, audio shift 3; its 4 time-embedder targets are merged onto base H3's time embedder, not left out)" ;;
    v1nlx) m="ErosMax (v1n) + LightX2V (video shift 6, audio shift 3)" ;; v1nhf) m="ErosMax (v1n) + HyperFlow (video shift 12, audio shift 3; its 4 time-embedder targets are merged onto base H3's time embedder, not left out)" ;;
    v1nm025lx) m="ErosMax + Mystic 0.25 (v1nm025) + LightX2V (video shift 6, audio shift 3)" ;; v1nm025hf) m="ErosMax + Mystic 0.25 (v1nm025) + HyperFlow (video shift 12, audio shift 3; its 4 time-embedder targets are merged onto base H3's time embedder, not left out)" ;; *) m=${b%%-*} ;; esac
  case $b in *-alley-*) w="the alley, text only" ;; *-ex4s-*) w="the hedgehog start frame (ex4)" ;; *-c4-*) w="text cell (case 4)" ;; *) w=clip ;; esac
  case $b in *-a-s*) w="$w, our tree at its defaults" ;; *-d-s*) w="$w, our tree with the speed defaults off" ;; esac
  echo "$m, $w, $(echo $b | sed -n 's/.*-\(6\|10\)-f\([0-9]*\)-.*-s\([0-9]*\)$/\1 s 1344x768, \2 forwards, seed \3/p')"
}
post() {  # export of what the label has kept so far (CPU; one at a time through fasth3-cpu), then one notify a new clip
  local c b
  (cd $R/tmp && $P/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I $D/post1123s.py --export $LABEL) >> $C/$N.post.log 2>&1 || echo "post rc=$? $(now)" >> $C/$N.post.log
  touch $C/$N.exported
  for c in $O/clips/${LABEL%%.*}-*.mp4; do
    [ -e "$c" ] || continue
    b=$(basename $c .mp4)
    [ ! -e $R/sent/$b ] || continue
    : > $R/sent/$b
    [ "${CLIPNOTIFY:-1}" = 0 ] || ttp notify --severity normal "task #1123 clip, rendered on blx04 by our driver ($TREE ${SHA:0:12}), exported $(now) $(TZ=America/Los_Angeles date +%m-%d): $c ($(what $b)). Its job record is its row in $O/clips/index.jsonl. Nobody has looked at it yet; the difference video and the method's numbers follow." >> $C/$N.log 2>&1 || true
    ttp note "task #${TASKNO:-1123} clip: $c ($(what $b)), exported $(now)" >> $C/$N.log 2>&1 || true
  done
}
n=0; until $P/harness/bin/fasth3-box-health blx04 > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -le 240 ] || { say "blx04 still held or not healthy after 8 h: nothing submitted"; FAIL=11; exit 0; }
  sleep 120; done
k=$(cut -f1 $CHAIN_STATE 2>/dev/null | grep -E "^$N\.[0-9]+$" | sort -u | grep -c . || true); k=${k:-0}
# a key a stop left without its end is taken up again by chain_job, not submitted twice
case "$(tail -1 $CHAIN_STATE 2>/dev/null | cut -f2)" in job | pending) k=$((k - 1)) ;; esac
spec=$C/spec-$N.txt
printf 'ID=t1123-%s\nTASK=t1123\nCONFIG=t1123-%s\nTIMEOUT=600\nWORKDIR=%s\nENV=%s\nCMD=bash %s/%s %s %s 570 %s %s\n' \
  $N $LABEL $R $P/t636/env636.yaml $D $RUN "$SHA" $LABEL "$PLAN" "$OPT" > $spec.tmp && mv $spec.tmp $spec
while :; do
  [ "$(ran)" -lt "$MAXJOBS" ] || { say "job cap $MAXJOBS of $N reached: $(state)"; FAIL=16; break; }
  [ "$(ran_all)" -lt "$CAP" ] || { say "job cap $CAP of the task reached: $(state)"; FAIL=17; break; }
  CHAIN_JOB_EXIT=; CHAIN_JOB_STATUS=; CHAIN_JOB_ID=; started=0; t=0
  while [ $t -lt 30 ]; do  # one job that starts; a cancel or an expiry in the queue is no try
    t=$((t + 1)); k=$((k + 1))
    bash $D/$RUN "$SHA" $LABEL check "$PLAN" "$OPT" >> $C/$N.log 2>&1 || { say "$N.$k input check failed (nothing submitted): $(tail -1 $C/$N.log)"; FAIL=13; exit 0; }
    rc=0; chain_job $N.$k submit $spec < /dev/null || rc=$?
    L=; [ -z "$CHAIN_JOB_ID" ] || L=$(ls -t /var/log/tt-device-broker/*_"$CHAIN_JOB_ID".log 2>/dev/null | head -1)
    if [ "$CHAIN_JOB_STATUS" = killed ] && [ -n "$L" ] && grep -aq 'CANCELLED before it started' "$L"; then
      hold=$(running_id); n=0
      say "$N.$k job=$CHAIN_JOB_ID cancelled in the queue (no try); waits for job ${hold:-none} to end"
      while [ -n "$hold" ] && [ "$(running_id)" = "$hold" ] && [ $n -lt 90 ]; do n=$((n + 1)); sleep 60; done
      continue
    fi
    if [ "$CHAIN_JOB_STATUS" = expired ]; then say "$N.$k job=$CHAIN_JOB_ID expired in the queue with a host reboot (no try)"; continue; fi
    started=1; break
  done
  [ $started = 1 ] || { say "$N: no job started in $t submits"; FAIL=12; break; }
  [ -n "$CHAIN_JOB_ID" ] || { say "$N.$k: no job id (rc=$rc): chain stops"; FAIL=12; break; }
  new=1; grep -qx "$CHAIN_JOB_ID" $C/$N.ran 2>/dev/null && new=0
  echo "$CHAIN_JOB_ID" >> $C/$N.ran
  if ev=$(device_fault_after "$CHAIN_JOB_ID" $([ "$CHAIN_JOB_EXIT" = 0 ] && echo 5 || echo 60)); then
    printf 'job %s: %s\n' "$CHAIN_JOB_ID" "$ev" > $C/$N.safety_stop
    say "device fault after our job $CHAIN_JOB_ID: stopped, no retry"
    FAIL=99; post; exit 0
  fi
  why=; [ ! -s $R/out/$LABEL/stopped ] || why=" ($(head -c 300 $R/out/$LABEL/stopped | tr '\n' ' '))"
  if [ $new = 1 ]; then
    say "$N.$k job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT rc=$rc box=blx04: $(state)$why"
    ttp note "task #${TASKNO:-1123} $N: blx04 job $CHAIN_JOB_ID ($LABEL) ended $(now), exit $CHAIN_JOB_EXIT ($CHAIN_JOB_STATUS): $(state)$why" >> $C/$N.log 2>&1 || true
  fi
  post
  ttp progress report result --key "$N.$k" "blx04 job $CHAIN_JOB_ID ($LABEL) exit $CHAIN_JOB_EXIT: $(state); exported to $O" >> $C/$N.log 2>&1 || true
  [ "$CHAIN_JOB_EXIT" != 0 ] || break
  if [ "$CHAIN_JOB_EXIT" = 7 ]; then say "job $CHAIN_JOB_ID kept part of its plan: one more job renders the rest if a job is left"; continue; fi
  if [ "$CHAIN_JOB_STATUS" = killed ] || [ "$CHAIN_JOB_STATUS" = preempted ]; then
    say "job $CHAIN_JOB_ID ended by a preempt or a kill (status $CHAIN_JOB_STATUS exit $CHAIN_JOB_EXIT): retried once if a job is left"
    sleep 120  # users go first: the next job waits its turn
    continue
  fi
  FAIL=1; say "job $CHAIN_JOB_ID ended ${CHAIN_JOB_EXIT:-unsubmitted}: chain stops, no retry"; break
done
say "chain done fail=$FAIL jobs=$(ran): $(state)"
