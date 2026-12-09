#!/bin/bash
# t1599, box side (f302 = OM-F3-GBH02, a TYO2 serving box): the only way a FastH3 device job gets into this box's broker.
# Users first. It submits only when all of this holds, and exits 75 (nothing submitted) otherwise:
#   - the broker's status reads whole, shows nothing QUEUED, and nothing RUNNING but the serving worker as ltx-host's own
#     preemptable job (any other running job, a hold or a recovery too, is someone's work: stay off);
#   - no FastH3 job of this lane runs or waits (submit.state, job.lock), and no other submit is under way;
#   - the stream-hold check sulphur named for this box passes ($T/ROUTE, written only after sulphur's answer);
#   - no stay-off time is set, or it is over ($T/HOLD: "<epoch> <why>", for a time the serving project asked for).
#   - the serving worker is up with its device ready ($T/ROUTE's ready= line: sulphur's note d5b42ce215252d3b asks for
#     nothing while its worker is starting or loading, which its idle check does not see until its fix is live).
# Every job is --preemptable with -t <budget + 30> s, at most 600 s, never more (message id 945).
#   submit1599.sh parse                    broker status text on stdin -> one line, GO ... (exit 0) or BUSY ... (exit 75)
#   submit1599.sh check                    read-only: would a submit go now?
#   submit1599.sh submit <tag> <budget s, 150..570> <label> <plan> [<file under tasks/>]
#   submit1599.sh status                   the lane's last job: broker state and its RESULT line
# $T/ROUTE (two lines, from sulphur's answer; without it nothing is ever submitted):
#   route=broker | route=yield             yield: through sulphur's own yield_submit.py --box f302 (their guard hands the
#                                          chips back when serving queues, and names the stop file job1599.sh honours)
#   hold=<command, exit 0 = no user job and no stream on the box> | hold=guard (route=yield only: sulphur said their
#                                          guard's read of the serving queue is the check)
#   ready=<url of the serving edge's /health>   optional third line: its JSON must say device_ready and worker_up true
# It changes nothing of sulphur's, signals nothing, resets nothing.
set -uo pipefail
MODE=${1:?parse, check, submit or status}
T=$(dirname "$(dirname "$(readlink -f "$0")")")
YS=/home/ubuntu/.cache/sulphur-yield/yield_submit.py
BOXNAME=f302
busy() { echo "BUSY $*"; exit 75; }

parse() {  # stdin: `tt-device-mcp status` text. Anything it cannot read is BUSY.
  sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | awk '
    function owner() { return ($2 ~ /^[A-Za-z0-9_.-]+$/) ? $2 : $3 }
    function hold(why) { if (why_busy == "") why_busy = why }
    /^RUNNING[ \t]*$/ { sec = "R"; seen_r = 1; next }
    /^QUEUED[ \t]*$/ { sec = "Q"; seen_q = 1; next }
    /^RECENT/ { sec = "X"; seen_x = 1; next }
    sec == "X" { next }
    /^[ \t]*$/ { next }
    $1 == "ID" || $1 == "(none)" { next }
    sec == "" { hold("status unreadable: a line before RUNNING"); next }
    /^[^ \t]/ || $1 !~ /^[0-9]+$/ { hold("status unreadable: " substr($0, 1, 60)); next }
    sec == "Q" { hold("job " $1 " of " owner() " waits"); next }
    sec == "R" {
      if (owner() == "ltx-host" && index($0, "[PREEMPTABLE ")) { workers = workers " " $1; next }
      hold("job " $1 " of " owner() " runs"); next
    }
    END {
      if (!seen_r || !seen_q || !seen_x) hold("status unreadable: a section is missing")
      if (why_busy != "") { print "BUSY " why_busy; exit 75 }
      if (workers != "") print "GO only the serving worker runs (ltx-host, preemptable, job" workers "), nothing queued"
      else print "GO nothing runs, nothing queued"
    }'
}

if [ "$MODE" = parse ]; then parse; exit $?; fi

[ "$(hostname -s)" = OM-F3-GBH02 ] || { echo "submit1599: this is $(hostname -s), not f302"; exit 2; }
[ -s $T/LANE ] && [ "$(cat $T/LANE)" = "$T" ] || { echo "submit1599: $T is not the lane folder"; exit 2; }
BR=/usr/local/bin/tt-device-mcp

own() {  # exit 75 while a job of this lane runs or waits
  local id tag st
  if [ -s $T/submit.state ]; then
    read -r id tag _ < $T/submit.state
    case $id in ''|*[!0-9]*) busy "submit.state unreadable" ;; esac
    st=$(timeout 20 $BR status -j "$id" 2>&1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g')
    case $(printf '%s\n' "$st" | sed -n 's/^ *Status: *\([A-Za-z_-]*\).*/\1/p' | head -n 1 | tr A-Z a-z) in
    running|queued|pending|preempting|waiting|starting) busy "FastH3 job $id ($tag) of this lane is still in the broker" ;;
    '') printf '%s\n' "$st" | grep -qiE 'not found|no such|unknown job' || busy "the state of FastH3 job $id is unreadable" ;;
    esac
  fi
  flock -n $T/job.lock true 2> /dev/null || [ ! -e $T/job.lock ] || busy "a FastH3 job holds job.lock"
}

route() {  # sets ROUTE and HOLD from $T/ROUTE, or exit 75
  [ -s $T/ROUTE ] || busy "no $T/ROUTE: the entry route and the stream-hold check are not confirmed by sulphur, nothing is submitted"
  ROUTE=$(sed -n 's/^route=//p' $T/ROUTE | head -n 1)
  HOLDLINE=$(sed -n 's/^hold=//p' $T/ROUTE | head -n 1)
  READYURL=$(sed -n 's/^ready=//p' $T/ROUTE | head -n 1)
  case $READYURL in ''|http://127.0.0.1:*/health|http://localhost:*/health) ;; *) busy "ROUTE: ready= takes the box's own /health URL" ;; esac
  case $ROUTE in broker|yield) ;; *) busy "ROUTE: route=broker or route=yield" ;; esac
  [ -n "$HOLDLINE" ] || busy "ROUTE: no hold= line, so no stream-hold check: nothing is submitted"
  [ "$HOLDLINE" = guard ] && [ $ROUTE != yield ] && busy "ROUTE: hold=guard only with route=yield"
  [ $ROUTE = yield ] && [ ! -r $YS ] && busy "route=yield, but $YS is not readable"
  return 0
}

gate() {  # the stream-hold check first, the broker's queue last (the freshest read before a submit)
  # A stay-off time the serving project asked for: $T/HOLD holds "<epoch> <why>" (one line, written by the lane task).
  # Before that epoch nothing is submitted, whatever the other checks read; an unreadable HOLD file is a hold too.
  if [ -e $T/HOLD ]; then
    read -r hu hw < $T/HOLD || true
    case ${hu:-x} in *[!0-9]*) busy "the HOLD file of the lane does not read: stay off" ;; esac
    [ "$(date +%s)" -ge "$hu" ] || busy "stay off until $(TZ=America/Toronto date -d @$hu '+%H:%M EST %m-%d'): ${hw:-asked by the serving project}"
  fi
  local s v rc
  if [ "$HOLDLINE" != guard ]; then
    read -r -a HOLD <<< "$HOLDLINE"
    timeout 60 "${HOLD[@]}" > $T/tmp/hold.out 2>&1; rc=$?
    [ $rc = 0 ] || busy "the stream-hold check says stay off (rc $rc): $(tail -n 1 $T/tmp/hold.out | cut -c1-160)"
  fi
  if [ -n "$READYURL" ]; then  # a read of /health, as sulphur's idle check does it; anything unread is BUSY
    v=$(timeout 10 curl -s -m 5 "$READYURL" 2> /dev/null | python3 -I -c 'import json, sys
try:
    d = json.load(sys.stdin)
    print("ok" if d.get("device_ready") is True and d.get("worker_up") is True
          else "device_ready %s, worker_up %s" % (d.get("device_ready"), d.get("worker_up")))
except Exception:
    print("unreadable")' 2> /dev/null)
    [ "$v" = ok ] || busy "the serving worker is starting or loading (/health: ${v:-unreadable}): stay off"
  fi
  s=$(timeout 20 $BR status 2>&1) || busy "the broker status is unreadable"
  v=$(printf '%s\n' "$s" | parse)
  case $v in GO*) GATE=$v ;; *) echo "${v:-BUSY status unreadable}"; exit 75 ;; esac
}

mkdir -p $T/tmp
case $MODE in
check)
  own; route; gate
  echo "$GATE; route $ROUTE; load $(cut -d' ' -f1 /proc/loadavg)"
  ;;
submit)
  TAG=${2:-}; BUDGET=${3:-}; LABEL=${4:-}; PLAN=${5:-}; MORE=${6:-}
  case $TAG in ''|*[!A-Za-z0-9_-]*) echo "tag: letters, digits, _ and - only"; exit 2 ;; esac
  case $BUDGET in ''|*[!0-9]*) echo "budget in seconds"; exit 2 ;; esac
  [ "$BUDGET" -ge 150 ] && [ "$BUDGET" -le 570 ] || { echo "budget 150..570 s, never more"; exit 2; }
  case $LABEL in ''|*[!a-z0-9-]*) echo "label: a-z, 0-9 and -"; exit 2 ;; esac
  case $PLAN in ''|*[!a-z0-9,-]*) echo "plan: tokens of a-z, 0-9 and -, joined by commas"; exit 2 ;; esac
  case $MORE in *..*|/*|*[!A-Za-z0-9_./-]*) echo "more: a file under $T/tasks"; exit 2 ;; esac
  TMO=$((BUDGET + 30))
  [ $TMO -le 600 ] || { echo "the broker limit would be $TMO s: at most 600"; exit 2; }
  [ -x $T/bin/job1599.sh ] || { echo "no $T/bin/job1599.sh"; exit 3; }
  exec 8> $T/submit.lock
  flock -n 8 || busy "another submit of this lane is under way"
  own; route; gate
  CMD="$T/bin/job1599.sh flash $TAG $BUDGET $LABEL $PLAN${MORE:+ $MORE}"
  if [ $ROUTE = yield ]; then
    OUT=$(timeout 120 python3 $YS --box $BOXNAME -- $BR run-bg --preemptable -t $TMO -w $T "$CMD" 2>&1); rc=$?
  else
    OUT=$(timeout 60 $BR run-bg --preemptable -t $TMO -w $T "$CMD" 2>&1); rc=$?
  fi
  ID=$(printf '%s\n' "$OUT" | sed -n 's/.*[Jj]ob[ #:]*\([0-9][0-9]*\).*/\1/p' | head -n 1)
  [ $rc = 75 ] && [ -z "$ID" ] && busy "sulphur's submit says stay off: $(printf '%s\n' "$OUT" | tail -n 1 | cut -c1-160)"
  [ -n "$ID" ] || { echo "submit: rc $rc and no job id: $(printf '%s\n' "$OUT" | tail -n 2 | tr '\n' ' ' | cut -c1-240)"; exit 6; }
  echo "$ID $TAG $LABEL $(date +%s)" > $T/submit.state.new && mv $T/submit.state.new $T/submit.state
  echo "SUBMITTED job=$ID tag=$TAG t=$TMO route=$ROUTE; before it: $GATE"
  ;;
status)
  [ -s $T/submit.state ] || { echo "no job of this lane yet"; exit 0; }
  read -r ID TAG _ < $T/submit.state
  timeout 20 $BR status -j "$ID" 2>&1 | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | grep -E '^ *(Status|Exit|Runtime):' | tr -s ' \n' ' '
  echo "job $ID tag $TAG: $(cat $T/jobs/$TAG/RESULT 2> /dev/null || echo 'no RESULT yet')"
  ;;
*) echo "parse, check, submit or status"; exit 2 ;;
esac
