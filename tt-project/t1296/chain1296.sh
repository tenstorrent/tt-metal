#!/bin/bash
# chain1296.sh <probe|a|b|c> [threads]: task 1296's CPU-only chain. probe: the conditioning and the one timing run
# at 158 frames. a: 158 frames, then 124 (the 124-frame clip starts only if it still projects inside the 36 h cap).
# b: 158 frames only. c: forward 1 at 158 frames, latent compare only. Resumable: every stage skips what is on disk.
set -u
ROOT=/home/smarton/fasth3/tt-metal
D=$ROOT/tt-project/t1296
B=/home/smarton/fasth3/data/t1296
C=/home/smarton/fasth3/private/lx-ref-dark/cpu
FORM=$1; THREADS=${2:-4}
now() { TZ=America/Los_Angeles date '+%H:%M:%S PST'; }
note() { ( cd "$ROOT" && ttp note "$1" ) >> "$B/notes.log" 2>&1 || true; }
mkdir -p "$B/ref" || exit 2
if [ "$FORM" = probe ]; then
  "$D/ref1296.sh" text 158 4 || exit $?
  "$D/ref1296.sh" probe 158 4; exit $?
fi
[ -e "$B/chain-start" ] || date +%s > "$B/chain-start"
START=$(cat "$B/chain-start")
export DEADLINE=$((START + 36 * 3600))
MORE=""; [ "$FORM" = c ] && MORE="--stop-after-forward 1"
"$D/ref1296.sh" text 158 4 || exit $?
"$D/ref1296.sh" run 158 "$THREADS" $MORE; rc=$?
if [ $rc -ne 0 ]; then note "progress: task #1296 CPU reference: the 158-frame run ended with exit $rc at $(now)"; exit $rc; fi
note "progress: task #1296 CPU reference: 158-frame stage done at $(now): $(head -c 300 "$B/ref/ex4-158-s44/status.txt")"
if [ "$FORM" = a ]; then
  # the read of the 158-frame clip, before the control clip starts
  "$ROOT/tt-project/harness/bin/fasth3-cpu" "$D/post1296.sh" > "$B/post-158.log" 2>&1
  note "progress: task #1296 CPU reference, the 158-frame clip read at $(now): $(grep -m1 "^By the rule" "$C/TABLE-CPU.txt" | head -c 300)"
fi
if [ "$FORM" = a ]; then
  # the control clip starts only if, at the 158-frame clip's measured pace, it ends inside the cap
  SPENT=$(( $(date +%s) - START ))
  RATIO=$(awk '/^ratio_124_to_158/ { print $2 }' "$C/FEASIBILITY.txt")
  NEED=$(awk -v s="$SPENT" -v r="${RATIO:-0.8}" 'BEGIN { print int(s * r) }')
  if [ $((SPENT + NEED)) -gt $((36 * 3600)) ]; then
    echo "$(now) 124 frames not started: $SPENT s spent, about $NEED s more would pass the 36 h cap" | tee "$B/SKIPPED-124.txt"
  else
    "$D/ref1296.sh" text 124 4 && "$D/ref1296.sh" run 124 "$THREADS"; rc=$?
    [ $rc -ne 0 ] && echo "$(now) the 124-frame stage ended with exit $rc" | tee "$B/FAILED-124.txt"
  fi
fi
"$ROOT/tt-project/harness/bin/fasth3-cpu" "$D/post1296.sh" > "$B/post.log" 2>&1
echo "$(now) chain $FORM ended; post step exit $?"
exit 0
