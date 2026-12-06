#!/bin/bash
# Task 1412: the card's two-pass clip of old Eros on CPU, piece by piece (one forward a piece) through fasth3-cpu.
# Between pieces it lets another CPU step of this task take the turn: that step touches $T/cpu.want before its own
# fasth3-cpu call and removes it after. A piece is stopped (SIGTERM to its own pid) when the box has under 60 GB left.
# The 20-hour stop of the rule: after the first forward (and again after the first full-size forward, the first that
# is measured rather than scaled) the whole chain is projected; a projection past 20 h of wall time writes
# $OUT/STOP-20H.txt and ends the chain with exit 20. Later projections are only logged in pieces.log.
# exit: 0 the clip is whole; 20 the projection passed 20 h; 75 stopped for memory; another code: the piece's own,
# after two failures in a row.
set -u
R=/home/smarton/fasth3/tt-metal
T=/home/smarton/fasth3/data/t1412
OUT=${REF1412_OUT:-$T/ref/ex4-s44-f39-card-olderos}
mkdir -p "$OUT"
[ -s "$OUT/chain-start" ] || date +%s > "$OUT/chain-start"
n=0; bad=0; lowmem=0
project() {  # seconds of the whole chain from the kept forwards: elapsed + what is left at the last kept forward's pace
  "$R/python_env/bin/python" -I - "$OUT" "$(cat "$OUT/chain-start")" <<'PY'
import glob, json, os, sys, time
out, start = sys.argv[1], int(sys.argv[2])
sec = {t: [json.load(open(f))["seconds"] for f in sorted(glob.glob(f"{out}/{t}-fwd-*.json"))] for t in ("p1", "p2")}
p1, p2 = sec["p1"], sec["p2"]
if not p1:
    print("0 no forward yet"); sys.exit(0)
tok1, tok2 = 12 * 26 * 46, 12 * 48 * 84
per1 = sum(p1) / len(p1)
# pass 2 per forward: its own mean when one is kept, else pass 1's mean scaled by tokens to the power 1.3
# (task 1342: 2.25x the tokens took 2.2-2.4x the time; 1.3 leaves room for the quadratic part of dense attention)
per2 = sum(p2) / len(p2) if p2 else per1 * (tok2 / tok1) ** 1.3
left = (8 - len(p1)) * per1 + (3 - len(p2)) * per2 + 39 / 22 * 2757 + 600
total = time.time() - start + left
decides = (len(p1) == 1 and not p2) or len(p2) == 1
print(f"{int(total) if decides else 0} elapsed {int(time.time() - start)} s, p1 {len(p1)}/8 at {per1:.0f} s, p2 {len(p2)}/3 at {per2:.0f} s, left {left:.0f} s, whole chain {total / 3600:.1f} h")
PY
}
while :; do
  while [ -e "$T/cpu.want" ]; do sleep 15; done
  n=$((n + 1))
  if [ -e "$OUT/cond-p2.pt" ]; then need=110; else need=240; fi
  t0=$(date +%s)
  REF1412_OUT=$OUT REF1412_NEED_GB=$need "$R/tt-project/t1412/ref1412.sh" --max-forwards 1 >> "$OUT/run.log" 2>&1 &
  pid=$!
  stopped=0
  while kill -0 "$pid" 2>/dev/null; do
    avail=$(awk '/^MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt 60 ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q ref1412; then
      kill -TERM "$pid"; stopped=1
      echo "$(date -u +%FT%TZ) piece $n stopped: $avail GB available" >> "$OUT/pieces.log"
      break
    fi
    sleep 20
  done
  wait "$pid"; rc=$?
  echo "$(date -u +%FT%TZ) piece $n rc $rc in $(( $(date +%s) - t0 )) s" >> "$OUT/pieces.log"
  if [ "$stopped" = 1 ]; then echo "refchain1412: stopped for memory"; exit 75; fi
  case $rc in
    0) echo "refchain1412: clip whole after $n pieces"; exit 0 ;;
    7) bad=0; lowmem=0
       proj=$(project); echo "$(date -u +%FT%TZ) projection: ${proj#* }" >> "$OUT/pieces.log"
       if [ "${proj%% *}" -gt 72000 ]; then
         echo "projection past 20 h after piece $n: ${proj#* }" > "$OUT/STOP-20H.txt"
         echo "refchain1412: stopped by the 20-hour rule: ${proj#* }"; exit 20
       fi ;;
    75) lowmem=$((lowmem + 1)); if [ "$lowmem" -gt 24 ]; then echo "refchain1412: no memory for 2 h"; exit 75; fi; sleep 300 ;;
    *) bad=$((bad + 1)); if [ "$bad" -ge 2 ]; then echo "refchain1412: piece failed twice, rc $rc"; exit "$rc"; fi; sleep 30 ;;
  esac
done
