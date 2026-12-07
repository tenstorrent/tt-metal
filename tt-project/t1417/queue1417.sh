#!/bin/bash
# Runs the arms listed in /home/smarton/fasth3/data/t1417/queue.txt one after another, never two at once (task 1417).
# A line: KEY SEED RECIPE UNET  (RECIPE: card = the old Eros card's two passes, cardv1 = the ErosMax v1.0 card's two passes,
# served4 = one pass at full size, Euler, simple grid, 4 forwards, r2v4 = the same with the ex4 picture as a reference and no
# start frame; lines starting with # are skipped). The out folder is ref/KEY. The list may be edited while this runs:
# the next arm is the first line whose out folder has neither done.json nor chain-failed.
# usage: [QUEUE1417_GATE_UNTIL=<epoch>] queue1417.sh [rc file of a chain to wait for first]
set -u
R=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1417
Q=$T/queue.txt
if [ -n "${1:-}" ]; then while [ ! -s "$1" ]; do sleep 60; done; fi
# Gate (coordinator's order of 23:02 PST 12-06): no render starts before the CPU wrapper takes FASTH3_CPU_THREAD_CAP, or
# before QUEUE1417_GATE_UNTIL (epoch seconds), whichever comes first; after that each piece picks its own thread count.
W=$R/tt-project/harness/bin/fasth3-cpu
if [ -n "${QUEUE1417_GATE_UNTIL:-}" ]; then
  while ! grep -q FASTH3_CPU_THREAD_CAP "$W" && [ "$(date +%s)" -lt "$QUEUE1417_GATE_UNTIL" ]; do sleep 15; done
  if grep -q FASTH3_CPU_THREAD_CAP "$W"; then g="thread-cap entry is in: 8 threads"; else g="no thread-cap entry by the deadline: 4 threads"; fi
  echo "$(date -u +%FT%TZ) gate passed, $g" >> "$T/queue.log"
fi
while :; do
  next=""
  while read -r key seed recipe unet rest; do
    case "$key" in ''|'#'*) continue ;; esac
    [ -e "$T/ref/$key/done.json" ] && continue
    [ -e "$T/ref/$key/chain-failed" ] && continue
    next="$key $seed $recipe $unet"; break
  done < "$Q"
  if [ -z "$next" ]; then echo "queue1417: nothing left"; exit 0; fi
  set -- $next
  out=$T/ref/$1
  mkdir -p "$out"
  case $3 in
    card) n1=8; n2=3; extra="" ;;
    served4) n1=0; n2=4; extra="--one-pass 4 --sampler euler" ;;
    # serving's reference-picture job (r2v): no start frame, the ex4 picture as the one reference, one pass, Euler, 4 forwards
    r2v4) n1=0; n2=4; extra="--one-pass 4 --sampler euler --ref-image /home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg" ;;
    # the ErosMax v1.0 card's workflow (H3_Turbo_2Pass_ErosMax_v1_simple_v4b.json): lcm, simple 8, then linear_quadratic 3 at 0.3
    cardv1) n1=8; n2=3; extra="--sampler lcm --p1-scheduler simple --p2-scheduler linear_quadratic" ;;
    *) echo "unknown recipe $3" > "$out/chain-failed"; continue ;;
  esac
  echo "$(date -u +%FT%TZ) start $1 (seed $2, $3)" >> "$T/queue.log"
  REF1417_KEY=$1 REF1417_SEED=$2 REF1417_OUT=$out REF1417_UNET=$4 REF1417_N1=$n1 REF1417_N2=$n2 REF1417_EXTRA=$extra \
    REF1417_PY=$R/tt-project/t1417/ref1417.py "$R/tt-project/t1417/refchain1417.sh"
  rc=$?
  echo "$(date -u +%FT%TZ) end $1 rc $rc" >> "$T/queue.log"
  [ "$rc" = 0 ] || echo "rc $rc" > "$out/chain-failed"
done
