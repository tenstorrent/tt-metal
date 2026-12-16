#!/bin/bash
# Task 1940, on blx04: rows and progress between model runs (model-free). When a stage of the reference recipe run is
# home (brought by watchrec1940.sh) it runs pcc1940.py (device against reference), sends the row as a ROWS note and as
# progress on o948, once per stage: fwd2 (forward 2's denoised prediction), small (small pass end + learned upscale),
# final (the full-size forward's latents). With no row for 105 min it records progress with the run's last log line.
# After the small row it reads the first block line of the full-size forward into meas/p2-block.txt (probe stage rate).
#   ttp detach t1940-prog2 --step none --idle-ok "waits on the recipe run" -- bash tt-project/t1940/prog1940.sh
# DRY=1: prints what it would send and leaves after one round. State: /home/smarton/fasth3/data/t1940/meas/posted-<stage>,
# pcc-<stage>.txt; an empty /home/smarton/fasth3/data/t1940/prog.stop ends it.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp; PY=$ROOT/python_env/bin/python
L=/home/smarton/fasth3/data/t1940; R=$L/rec/s42; M=$L/meas; D=$L/c21/out/s42c/lat/base-s42-f243-jc1-c1
B=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-t1940; S=$ROOT/tt-project/state/runs
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "$(TZ=America/Los_Angeles date +'%m-%d %H:%M:%S PST') $*"; }
u() { sort -u "$1" 2> /dev/null | wc -l; }
mkdir -p "$M"; cd "$ROOT" || exit 4
t0=$(date +%s); last=${LAST_PROGRESS:-$t0}
send() { # stage text [note]
  local n; n=$(echo -n "$2" | wc -c)
  [ -z "${DRY:-}" ] || { say "DRY $1 ($n characters): $2"; return 0; }
  if [ -n "${3:-}" ]; then
    [ "$n" -lt 900 ] || { say "$1: note of $n characters not sent"; return 1; }
    "$TTP" note "$2" < /dev/null > "$M/note-$1.out" 2>&1; say "note $1 rc $? ($n characters)"
  fi
  "$TTP" obligation progress o948 "$2" --task 1940 < /dev/null > "$M/prog-$1.out" 2>&1; say "progress $1 rc $?"
  "$TTP" progress report result --key "t1940-$1-$(date +%H%M)" "$2" < /dev/null > /dev/null 2>&1 || true
  last=$(date +%s)
}
row() { # stage: pcc1940.py on what is home, then the note of that stage; 0 when sent
  tt-project/harness/bin/fasth3-cpu "$PY" -I tt-project/t1940/pcc1940.py "$R" "$D" > "$M/pcc-$1.tmp" 2>&1 < /dev/null
  mv -f "$M/pcc-$1.tmp" "$M/pcc-$1.txt"
  local t; t=$("$PY" -I tt-project/t1940/pccrows1940.py "$M/pcc-$1.txt" "$1") || { say "$1: no row yet: $(tail -n 1 "$M/pcc-$1.txt" | cut -c1-160)"; return 1; }
  send "$1" "$t" note || return 1
  [ -n "${DRY:-}" ] || touch "$M/posted-$1"
}
while :; do
  [ -e "$L/prog.stop" ] && { say "prog.stop: leaving"; exit 0; }
  [ "$(u "$L/c31ref/PULLED")" -ge 2 ] && { say "both decodes of the reference's latents are home: leaving"; exit 0; }
  [ $(($(date +%s) - t0)) -lt 54000 ] || { say "15 h: leaving"; exit 7; }
  if [ ! -e "$M/posted-final" ] && [ -s "$R/done-latents.json" ] && [ -s "$R/p2-latent-video.npy" ]; then row final
  elif [ ! -e "$M/posted-small" ] && [ -s "$R/p1-done.json" ] && [ -s "$R/p2-up-video.npy" ]; then row small
  elif [ ! -e "$M/posted-small" ] && [ ! -e "$M/posted-fwd2" ] && [ -s "$R/p1-x0-1-video.npy" ]; then row fwd2
  elif [ -n "${DRY:-}" ]; then row "${DRY_STAGE:-fwd1}"
  fi
  if [ -e "$M/posted-small" ] && [ ! -s "$M/p2-block.txt" ]; then # the first block line of the full-size forward: its rate
    b=$(timeout 100 "$TTP" lock --cpu $B -- $SSH $B "f=\$(ls -t $T/detach/rec-s42-r*.log | head -n 1); tr '\r' '\n' < \$f | grep -a 'p2 forward 1: block' | tail -n 1 | cut -c1-200" < /dev/null 2> /dev/null | tail -n 1)
    case $b in *"p2 forward 1: block"*) echo "$b" > "$M/p2-block.tmp"; mv -f "$M/p2-block.tmp" "$M/p2-block.txt"; say "full-size forward: $b" ;; esac
  fi
  if [ -n "${DRY:-}" ] || [ $(($(date +%s) - last)) -ge 6300 ]; then
    b=$(timeout 100 "$TTP" lock --cpu $B -- $SSH $B "f=\$(ls -t $T/detach/rec-s42-r*.log | head -n 1); echo \$(basename \$f): \$(tail -c 600 \$f | tr '\r' '\n' | grep . | tail -n 1 | cut -c1-200)" < /dev/null 2> /dev/null | tail -n 1)
    d=$(tail -n 1 "$S/7736/t1940-refdec.log" 2> /dev/null | cut -c1-260)
    send beat "task 1940, watcher on blx04 (no model run): the recipe in the authors' code on $B, last log line: ${b:-no answer from the box}; watcher of the decode of its latents on yyz2-c31u02, last line: ${d:-none}"
  fi
  [ -z "${DRY:-}" ] || exit 0
  sleep 120
done
