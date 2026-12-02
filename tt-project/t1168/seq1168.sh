#!/bin/bash
# seq1168.sh: task #1168's one-clip jobs on blx04's broker, one chain after another (never two of ours in line at
# once), in the spec's order a, b, c, d, then the optional fifth when the four are kept and only four jobs ran
# (chain1168.sh's task cap is 5 jobs = at most 50 box-minutes). 10 s, 1344x768, hedgehog start frame ex4, full
# attention, 8 forwards, served tree 9cf21b09f31b:
#   a  v1tm025.oq  seed 44  ErosMax + Mystic 0.25, to_qkv alone (QKV hifi2, the other three named at speed values)
#   b  v1tm025     seed 42  the four on (nothing set, as served)
#   c  v1tm025.b   seed 42  the four off
#   d  v1t.oqx     seed 44  low-step ErosMax, to_qkv and ring attention off together
#   e  v1tm025.oq  seed 42  optional: to_qkv alone on the second seed
# A chain whose record is kept is not run again, so a relaunch after a reboot goes on where it stopped (the chain
# adopts a job that is still in the broker). A device fault, a box unhealthy for 8 h or a failed input check stops
# the sequence: nothing more is submitted.
# Launch: ttp detach seq --idle-ok "waits on the blx04 broker" -- bash tt-project/t1168/seq1168.sh
set -u
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t1168
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
kept() { [ -e "$R/out/$1/${1%%.*}-$2.json" ]; }
one() {  # one <name> <label> <plan>
  local n=$1 label=$2 plan=$3 rc
  if kept "$label" "$plan"; then echo "seq1168 $(now): $n is kept already"; return 0; fi
  bash "$D/chain1168.sh" "$n" "$label" "$plan" - 2 || true
  rc=$(cat "$D/$n.done" 2>/dev/null || echo none)
  echo "seq1168 $(now): $n ended, chain code $rc, record $(kept "$label" "$plan" && echo kept || echo missing)"
  case $rc in 99 | 11 | 12 | 13 | none) return 1 ;; esac
  return 0
}
stop() { echo "seq1168 $(now): stops after $1 (see $D/$1.results)"; echo "$1" > "$D/seq.stopped"; exit 0; }
rm -f "$D/seq.stopped" "$D/seq.ended"
trap 'echo "$(now)" > "$D/seq.ended"' EXIT
one a v1tm025.oq ex4s-10-f8-a-s44 || stop a
one b v1tm025 ex4s-10-f8-a-s42 || stop b
one c v1tm025.b ex4s-10-f8-a-s42 || stop c
one d v1t.oqx ex4s-10-f8-a-s44 || stop d
jobs=$(cat "$D"/*.ran 2>/dev/null | sort -u | grep -c . || true)
if kept v1tm025.oq ex4s-10-f8-a-s44 && kept v1tm025 ex4s-10-f8-a-s42 && kept v1tm025.b ex4s-10-f8-a-s42 \
  && kept v1t.oqx ex4s-10-f8-a-s44 && [ "$jobs" -le 4 ]; then
  one e v1tm025.oq ex4s-10-f8-a-s42 || stop e
else
  echo "seq1168 $(now): no fifth job ($jobs jobs ran; it needs the four kept in four jobs)"
fi
echo "seq1168 $(now): done, $(cat "$D"/*.ran 2>/dev/null | sort -u | grep -c . || true) jobs ran"
