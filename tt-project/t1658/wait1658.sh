#!/bin/bash
# t1658 read of a lane's normal path: read-only, model-free, under a minute. No wait uses it any more: both device
# lanes were confirmed on 12-09 (NOTES.md); it stays as the read for a later lane or pair.
#   wait1658.sh pick [<alias> <folder>]   "OK <row> | <the body's DONE line>": a job that ran files with the stop path
#                            ended there with gate, body-ends and `1 passed` lines, and its caller's log on blx04 has
#                            the body's DONE line. "JUDGE <row>: <why>": a person must read it (a passed job without
#                            the body-ends line; no DONE line found 30 min after such a job; 3 ended jobs, none passed).
#                            Exit 1: no such job yet, or ssh failed.
#   wait1658.sh cands [<alias> <folder>]  the ended logs with a gate line, oldest first:
#                            "<job folder> <log> gate=N body=N passed=N age_min=N"
#   wait1658.sh done <job folder>         the body's DONE line of that job from its caller's log on blx04
# Default lane: yyz2-c21u08. Logs: jobs/*/ and t<N>/jobs/*/ (flash.log, run.log). The lines may carry a task's own
# tag (T1205, or T1663 as in task 1663's port of the same loop).
set -uo pipefail
M=${1:?pick, cands or done <job folder>}
A=${2:-yyz2-c21u08}; F=${3:-/mnt/raid/smarton/fasth3-c21u08}; SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
R=/home/smarton/fasth3/tt-metal
cands() {
  timeout 30 $SSH $A "cd $F 2> /dev/null || exit 1; now=\$(date +%s); for f in \$(ls -tr jobs/*/flash.log jobs/*/run.log t*/jobs/*/flash.log t*/jobs/*/run.log 2> /dev/null | xargs -r grep -lE 'T[0-9]+ gate: no stop, the device opens next' 2> /dev/null | head -n 12); do
    grep -qE '^=+ .*[0-9]+ (passed|failed|error|skipped)' \$f || continue; d=\${f%/*}
    echo \"\${d##*/} \$f gate=\$(grep -cE 'T[0-9]+ gate: no stop, the device opens next' \$f) body=\$(grep -cE 'T[0-9]+ body ends: the fixture closes the device' \$f) passed=\$(grep -cE '^=+ 1 passed' \$f) age_min=\$(( (now - \$(stat -c %Y \$f)) / 60 ))\"; done" < /dev/null 2> /dev/null
}
doneline() {  # <job>.log or .out under a task's data folder on blx04 (also without the arm suffix), else a run log line
  local t f
  for t in $1 ${1%-*}; do
    for f in $(timeout 20 find /home/smarton/fasth3/data/t16[0-9][0-9] -maxdepth 4 \( -name "$t.log" -o -name "$t.out" \) 2> /dev/null | head -n 4); do
      grep -aE '(: |^)(RESULT )?DONE( |$)' $f | tail -n 1 | cut -c1-160 | grep . && return 0
    done
  done
  grep -ahE -- "$1.*: (RESULT )?DONE( |$)" $R/tt-project/state/runs/6[3-9][0-9][0-9]/*.log 2> /dev/null | tail -n 1 | cut -c1-160 | grep .
}
pick() {
  local c row tag d a n=0 old=
  c=$(cands) || return 1
  while read -r row; do
    [ -n "$row" ] || continue; n=$((n + 1)); tag=${row%% *}; a=${row##*age_min=}
    case "$row" in
      *" gate=1 body=1 passed=1 "*) if d=$(doneline $tag); then echo "OK $row | $d"; return 0; fi; [ "$a" -lt 30 ] || old=${old:-$row} ;;
      *" body=0 passed=1 "*) echo "JUDGE $row: 1 passed without the body-ends line"; return 0 ;;
    esac
  done <<< "$c"
  [ -z "$old" ] || { echo "JUDGE $old: no DONE line found in a caller's log on blx04"; return 0; }
  case "$c" in *" passed=1 "*) ;; *) [ $n -lt 3 ] || { echo "JUDGE $(head -n 1 <<< "$c"): $n ended stop-path jobs, none passed"; return 0; } ;; esac
  return 1
}
case $M in
  cands) cands; exit $? ;;
  done) doneline ${2:?job folder}; exit $? ;;
  pick) pick; exit $? ;;
esac
false || exit 1
