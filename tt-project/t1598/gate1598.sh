#!/bin/bash
# t1598, box side (f202 = OM-F2-GBH02, a TYO2 serving box of sulphur's): the only way a FastH3 device job gets into
# this box's broker. Users first. It submits only when all of this holds, and exits 75 (nothing submitted) otherwise:
#   - sulphur's idle signal ($IDLE of lane.env) exits 0: no stream hold, no user job running or pending;
#   - the serving worker's own /health reads device_ready and worker_up true and nothing in `preparing` (it is not
#     starting, loading or reloading a model: job 526 of 12-09 went in while the worker was still coming up);
#   - the broker's status reads whole, shows nothing QUEUED, and nothing RUNNING but the serving worker as ltx-host's own
#     preemptable job, already past its own time limit (inside it, a job sent now would wait and take the box later);
#   - no FastH3 job of this lane runs or waits (submit.state, job.lock), and no other submit is under way;
#   - $T/ROUTE exists: one line, route=broker or route=yield, written only from sulphur's answer to note
#     d7746a026831224b (c). yield: through sulphur's own ~/.cache/sulphur-yield/yield_submit.py --box f202.
# Every job is --preemptable with -t <budget + 20> s, at most 590 s, never more (message id 945).
# After a submit it watches up to 90 s: users who come while the job still waits in the broker get the box, the job is
# withdrawn (the broker's kill of our own job id, nothing else). job1598.sh itself reads the idle signal again before
# it opens a chip and every 5 s after.
#   gate1598.sh parse                    broker status text on stdin -> one line, GO ... (exit 0) or BUSY ... (exit 75)
#   gate1598.sh check                    read-only: would a submit go now?
#   gate1598.sh submit <tag> <budget s, 150..570> <label> <plan> [<file under tasks/>]
#   gate1598.sh status                   read-only: the lane's last job, who has the box, the idle signal
# It changes nothing of sulphur's, signals nothing of theirs, resets nothing.
set -uo pipefail
MODE=${1:?parse, check, submit or status}
busy() { echo "BUSY $*"; exit 75; }

parse() {  # stdin: `tt-device-mcp status` text. Anything it cannot read is BUSY.
  sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | awk '
    function oi() { return ($2 ~ /^[A-Za-z0-9_.-]+$/) ? 2 : 3 }
    function hold(why) { if (why_busy == "") why_busy = why }
    function secs(s,   t) {   # 42s, 56m42s, 1h4m, 2d3h
      if (s == "" || s !~ /^([0-9]+d)?([0-9]+h)?([0-9]+m)?([0-9]+s)?$/) return -1
      t = 0
      if (match(s, /[0-9]+d/)) t += substr(s, RSTART, RLENGTH - 1) * 86400
      if (match(s, /[0-9]+h/)) t += substr(s, RSTART, RLENGTH - 1) * 3600
      if (match(s, /[0-9]+m/)) t += substr(s, RSTART, RLENGTH - 1) * 60
      if (match(s, /[0-9]+s/)) t += substr(s, RSTART, RLENGTH - 1)
      return t
    }
    /^RUNNING[ \t]*$/ { sec = "R"; seen_r = 1; next }
    /^QUEUED[ \t]*$/ { sec = "Q"; seen_q = 1; next }
    /^RECENT/ { sec = "X"; seen_x = 1; next }
    sec == "X" { next }
    /^[ \t]*$/ { next }
    $1 == "ID" || $1 == "(none)" { next }
    sec == "" { hold("status unreadable: a line before RUNNING"); next }
    /^[^ \t]/ || $1 !~ /^[0-9]+$/ { hold("status unreadable: " substr($0, 1, 60)); next }
    sec == "Q" { hold("job " $1 " of " $(oi()) " waits"); next }
    sec == "R" {
      o = oi()
      if ($o == "ltx-host" && match($0, /\[PREEMPTABLE [0-9]+min\]/)) {
        lim = substr($0, RSTART + 13, RLENGTH - 17) * 60; run = secs($(o + 1))
        if (run < 0) { hold("status unreadable: the runtime of job " $1); next }
        if (run < lim + 60) { hold("the serving worker (job " $1 ") is inside its own time limit, " $(o + 1) " of " lim / 60 " min: a job sent now would wait and take the box later"); next }
        workers = workers " " $1; next
      }
      hold("job " $1 " of " $o " runs"); next
    }
    END {
      if (!seen_r || !seen_q || !seen_x) hold("status unreadable: a section is missing")
      if (why_busy != "") { print "BUSY " why_busy; exit 75 }
      if (workers != "") print "GO only the serving worker runs (ltx-host, preemptable, past its limit, job" workers "), nothing queued"
      else print "GO nothing runs, nothing queued"
    }'
}

if [ "$MODE" = parse ]; then parse; exit $?; fi

T=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd -P) || exit 2
[ -s $T/lane.env ] || { echo "gate1598: $T is not the lane folder (no lane.env)"; exit 2; }
. $T/lane.env
[ "$(hostname -s)" = "$HOST_S" ] || { echo "gate1598: this is $(hostname -s), not f202"; exit 2; }
BR=/usr/local/bin/tt-device-mcp
YS=$HOME/.cache/sulphur-yield/yield_submit.py
clean() { sed 's/\x1b\[[0-9;]*[A-Za-z]//g'; }
state() { timeout 20 $BR status -j "$1" 2>&1 | clean | sed -n 's/^ *Status: *\([A-Za-z_-]*\).*/\1/p' | head -n 1 | tr A-Z a-z; }

own() {  # exit 75 while a job of this lane runs or waits
  local id tag st
  if [ -s $T/submit.state ]; then
    read -r id tag _ < $T/submit.state
    case $id in ''|*[!0-9]*) busy "submit.state unreadable" ;; esac
    st=$(state "$id")
    case $st in
    running|queued|pending|preempting|waiting|starting) busy "FastH3 job $id ($tag) of this lane is still in the broker" ;;
    '') timeout 20 $BR status -j "$id" 2>&1 | grep -qiE 'not found|no such|unknown job' || busy "the state of FastH3 job $id is unreadable" ;;
    esac
  fi
  flock -n $T/job.lock true 2> /dev/null || [ ! -e $T/job.lock ] || busy "a FastH3 job holds job.lock"
}

route() {  # sets ROUTE from $T/ROUTE, or exit 75
  [ -s $T/ROUTE ] || busy "no $T/ROUTE: sulphur has not confirmed how a FastH3 job enters this box, nothing is submitted"
  ROUTE=$(sed -n 's/^route=//p' $T/ROUTE | head -n 1)
  case $ROUTE in broker|yield) ;; *) busy "ROUTE: route=broker or route=yield" ;; esac
  [ $ROUTE = yield ] && [ ! -r $YS ] && busy "route=yield, but $YS is not readable"
  return 0
}

idle() { timeout 20 "$IDLE" > $T/tmp/idle.out 2>&1; }
HEALTH=${HEALTH:-http://127.0.0.1:19090/health}
health() {  # one line: ok, or what /health shows instead (the ready= check of t1599/submit1599.sh, plus `preparing`)
  timeout 10 curl -s -m 5 "$HEALTH" 2> /dev/null | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin)
    bad = ["%s %s" % (k, d.get(k)) for k in ("device_ready", "worker_up") if d.get(k) is not True]
    if d.get("preparing"):
        bad.append("preparing: %s" % str(d["preparing"])[:80])
    print(", ".join(bad) or "ok")
except Exception:
    print("unreadable")' 2> /dev/null
}

gate() {  # sulphur's idle signal first, the broker's queue last (the freshest read before a submit)
  local s v rc
  [ -x "$IDLE" ] || busy "no idle signal at $IDLE"
  idle; rc=$?
  [ $rc = 0 ] || busy "sulphur's idle signal says stay off (rc $rc): $(tail -n 1 $T/tmp/idle.out | cut -c1-160)"
  v=$(health); echo "${v:-unreadable}" > $T/tmp/health.out
  [ "$v" = ok ] || busy "the serving worker is starting, loading or preparing a model (/health: ${v:-unreadable}): stay off"
  s=$(timeout 20 $BR status 2>&1) || busy "the broker status is unreadable"
  v=$(printf '%s\n' "$s" | parse)
  case $v in GO*) GATE=$v ;; *) echo "${v:-BUSY status unreadable}"; exit 75 ;; esac
}

mkdir -p $T/tmp
case $MODE in
check)
  own; route; gate
  echo "$GATE; idle: $(tail -n 1 $T/tmp/idle.out | cut -c1-100); health $(cat $T/tmp/health.out); route $ROUTE; load $(cut -d' ' -f1 /proc/loadavg)"
  ;;
submit)
  TAG=${2:-}; BUDGET=${3:-}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-}
  case $TAG in ''|*[!A-Za-z0-9_-]*) echo "tag: letters, digits, _ and - only"; exit 2 ;; esac
  case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
  [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
  case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
  case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
  case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
  TMO=$((BUDGET + 20))
  [ $TMO -le 590 ] || { echo "the broker limit would be $TMO s: at most 590"; exit 2; }
  [ -x $T/bin/job1598.sh ] || { echo "no $T/bin/job1598.sh"; exit 3; }
  [ ! -e $T/jobs/$TAG ] || { echo "tag $TAG was used before: a new tag for each job"; exit 2; }
  exec 8> $T/submit.lock
  flock -n 8 || busy "another submit of this lane is under way"
  own; route; gate
  CMD="$T/bin/job1598.sh flash $TAG $BUDGET $LABEL $PLAN${MORE:+ $MORE}"
  if [ $ROUTE = yield ]; then
    OUT=$(timeout 120 python3 $YS --box $BOX -- $BR run-bg --preemptable -t $TMO -w $T "$CMD" 2>&1); rc=$?
  else
    OUT=$(timeout 60 $BR run-bg --preemptable -t $TMO -w $T "$CMD" 2>&1); rc=$?
  fi
  ID=$(printf '%s\n' "$OUT" | clean | sed -n 's/.*[Jj]ob[ #:]*\([0-9][0-9]*\).*/\1/p' | head -n 1)
  [ $rc = 75 ] && [ -z "$ID" ] && busy "sulphur's submit says stay off: $(printf '%s\n' "$OUT" | tail -n 1 | cut -c1-160)"
  [ -n "$ID" ] || { echo "submit: rc $rc and no job id: $(printf '%s\n' "$OUT" | tail -n 2 | tr '\n' ' ' | cut -c1-240)"; exit 6; }
  echo "$ID $TAG $LABEL $(date +%s)" > $T/submit.state.new && mv $T/submit.state.new $T/submit.state
  echo "SUBMITTED job=$ID tag=$TAG t=$TMO route=$ROUTE; before it: $GATE"
  for _ in $(seq 18); do   # 90 s: users who come while our job still waits get the box
    sleep 5
    case $(state "$ID") in
    queued|pending|waiting)
      if ! idle; then
        timeout 20 $BR kill "$ID" > $T/tmp/withdraw.out 2>&1
        echo "WITHDRAWN job=$ID while it waited, users first: $(tail -n 1 $T/tmp/idle.out | cut -c1-120); broker: $(tail -n 1 $T/tmp/withdraw.out | cut -c1-100)"
        exit 75
      fi ;;
    *) break ;;
    esac
  done
  echo "job $ID is $(state "$ID")"
  ;;
status)
  if [ -s $T/submit.state ]; then
    read -r ID TAG _ < $T/submit.state
    echo "job $ID tag $TAG: $(timeout 20 $BR status -j "$ID" 2>&1 | clean | grep -E '^ *(Status|Exit|Runtime):' | tr -s ' \n' ' ')"
    echo "RESULT $(cat $T/jobs/$TAG/RESULT 2> /dev/null || echo 'none yet')"
  else
    echo "no job of this lane yet"
  fi
  echo "box: $(timeout 20 $BR status 2>&1 | clean | awk '/^RUNNING/ { r = 1; next } /^QUEUED/ { r = 2; next } /^RECENT/ { r = 0 } r && $1 ~ /^[0-9]+$/ { printf "%s %s; ", (r == 1 ? "runs" : "waits"), substr($0, 1, 70) }')"
  echo "health: $(health)"
  idle; echo "idle signal rc $?: $(tail -n 1 $T/tmp/idle.out | cut -c1-160); load $(cut -d' ' -f1 /proc/loadavg)"
  ;;
*) echo "parse, check, submit or status"; exit 2 ;;
esac
