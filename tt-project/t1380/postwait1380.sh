#!/bin/bash
# Task 1380: waits for the VBench dynamic_degree scores of the three further shapes (st31, st4, ero4)
# and posts each shape's notes the minute its 6 scores are in: the reply to sulphur, ROWS motion <shape>
# and ROWS sulphur-note <shape> (motionpost1380.py; its markers keep a shape from being sent twice).
# Started detached; no model run is needed for a shape that holds every rule line.
# Exit: 0 all three shapes posted; 5 a rule line misses on a shape (not sent: a model run words that
# note); 6 a note too long; 4 ttp failed three times; 3 the scoring list ended and a shape still lacks
# scores (relaunch only through fasth3-score --list); 7 the deadline (POSTWAIT_MAX_S, 3 h).
R=/home/smarton/fasth3/tt-metal
BT=/home/smarton/fasth3/private/blur-textonly
export PATH=$R/tt-project/harness/bin:$PATH
cd "$R" || exit 2
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
allposted() { for s in st31 st4 ero4; do [ -e "$BT/$s/sulphur-note-row.posted" ] || return 1; done; }
end=$(( $(date +%s) + ${POSTWAIT_MAX_S:-10800} ))
fails=0
last=
while :; do
  ttp detach --check "${LISTRC:-$R/tt-project/state/runs/4981/t1380b.rc}" >/dev/null 2>&1; list=$?
  out=$(python3 -I tt-project/t1380/motionpost1380.py --all --post 2>&1); rc=$?
  [ "$out" != "$last" ] && { echo "$(now) (exit $rc)"; echo "$out" | tail -n 12 | cut -c1-300; last=$out; }
  for s in st31 st4 ero4; do
    if [ -e "$BT/$s/sulphur-note-row.posted" ] && [ ! -e "$BT/$s/progress.reported" ]; then
      ttp progress report result --key "t1380-motion-$s" "ROWS motion $s and its reply to sulphur posted (note $(cut -d' ' -f1 "$BT/$s/sulphur-note.posted" 2>/dev/null))" > /dev/null 2>&1 && : > "$BT/$s/progress.reported"
    fi
  done
  if allposted; then echo "postwait1380: all three shapes posted $(now)"; exit 0; fi
  case $rc in
    0|3) fails=0 ;;
    4) fails=$((fails + 1)); [ "$fails" -ge 3 ] && { echo "postwait1380: ttp failed three times $(now)"; exit 4; } ;;
    *) echo "postwait1380: motionpost1380.py exit $rc $(now)"; exit "$rc" ;;
  esac
  if [ "$rc" != 4 ] && [ "$list" != 1 ]; then
    echo "postwait1380: the scoring list ended (check exit $list) and a shape still lacks scores $(now)"; exit 3
  fi
  [ "$(date +%s)" -ge "$end" ] && { echo "postwait1380: deadline $(now)"; exit 7; }
  sleep 60
done
