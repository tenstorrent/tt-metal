#!/bin/bash
# seq1191.sh: task #1191's three one-clip jobs on blx04's broker, one chain after another (never two of ours in line
# at once; chain1191.sh's task cap is 3 jobs, one a chain). Low-step ErosMax (v1t), 10 s, 1344x768, hedgehog start
# frame ex4, full attention, 8 forwards, seed 42, served tree 9cf21b09f31b:
#   a  v1t     the four on (nothing set)
#   b  v1t.oq  to_qkv at hifi2 alone (the other three named at their speed values)
#   c  v1t.b   the four off
# A chain whose record is kept is not run again, so a relaunch after a reboot goes on where it stopped (the chain
# adopts a job that is still in the broker). A device fault, a box unhealthy for 8 h or a failed input check stops
# the sequence: nothing more is submitted.
# Launch: ttp detach seq --idle-ok "waits on the blx04 broker" -- bash tt-project/t1191/seq1191.sh
set -u
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1191
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
kept() { [ -e "$R/out/$1/${1%%.*}-$2.json" ]; }
one() {  # one <name> <label> <plan>
  local n=$1 label=$2 plan=$3 rc
  if kept "$label" "$plan"; then echo "seq1191 $(now): $n is kept already"; return 0; fi
  bash "$D/chain1191.sh" "$n" "$label" "$plan" - 1 || true
  rc=$(cat "$D/$n.done" 2>/dev/null || echo none)
  echo "seq1191 $(now): $n ended, chain code $rc, record $(kept "$label" "$plan" && echo kept || echo missing)"
  case $rc in 99 | 11 | 12 | 13 | none) return 1 ;; esac
  return 0
}
stop() { echo "seq1191 $(now): stops after $1 (see $D/$1.results)"; echo "$1" > "$D/seq.stopped"; exit 0; }
rm -f "$D/seq.stopped" "$D/seq.ended"
trap 'echo "$(now)" > "$D/seq.ended"' EXIT
one a v1t ex4s-10-f8-a-s42 || stop a
one b v1t.oq ex4s-10-f8-a-s42 || stop b
one c v1t.b ex4s-10-f8-a-s42 || stop c
echo "seq1191 $(now): done, $(cat "$D"/*.ran 2>/dev/null | sort -u | grep -c . || true) jobs ran"
