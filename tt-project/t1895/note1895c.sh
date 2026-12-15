#!/bin/bash
# note1895c.sh: on the project host, waits for the chain that makes the cohort clips again on yyz2-c21u08 (chain1895c.sh,
# detached as chain1895d in run 7675) to end, then sends ltx-rt-mac one ROWS note with the hash check of the three scenes
# and, only if all 12 clips are equal to the frozen ones and the note went out, touches remake/CHAIN-SEEN, so the task's
# probe wakes no model run for it. A scene that differs, a failed job or a refused note leaves CHAIN-SEEN absent: the
# probe wakes the task. DRY=1 prints the note and its length and sends nothing. Model-free; reads only.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; TTP=$R/tt-project/harness/bin/ttp
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance/remake; RC=$R/tt-project/state/runs/7675/chain1895d.rc
say() { echo "[note1895c $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*"; }
if [ -z "${DRY:-}" ]; then
  n=0
  while :; do
    timeout 40 $TTP detach --check $RC > /dev/null 2>&1; rc=$?
    [ $rc -ne 1 ] && [ $rc -ne 255 ] && [ $rc -ne 124 ] && break
    n=$((n + 1)); [ $n -gt 240 ] && { say "the chain has not ended after 2 h: leaving, no note"; exit 1; }
    sleep 30
  done
  say "the chain has ended (check rc $rc)"
fi
E='yuv=equal mp4=equal frames_sha256=equal audio_sha256=equal noise_sha256=equal latent_sha256=equal'
rows=""; all=1
for s in ex4 ex2 ex5; do
  if [ -s $A/$s.check ]; then k=$(grep -c "$E" $A/$s.check); rows="$rows $s $k of 4 equal;"; [ "$k" = 4 ] || all=0
  else rows="$rows $s not made again (no check);"; all=0; fi
done
if [ $all = 1 ]; then tail="All 12 are bit-equal, so the lossless rows of the author controls will use them. The frozen clips and records were not touched."
else tail="Not all are equal or made: we use no re-made clip of such a scene; you decide. Rows per clip: $A/<scene>.check on the project host."; fi
text="ROWS a-fl acceptance, lossless clips made again (no answer needed). The cohort clips whose lossless frames were only on the lost box were made again through the broker on yyz2-c21u08 (same tree bd5ff4ccf50e, same build a29b7b89691c, same noise). Hash check against the frozen records:${rows} equal means the sha256 of the lossless frames is the frozen frames_sha256, the mp4 is the frozen mp4, and the sound, noise and latent sha256 are the frozen ones. $tail No verdict of ours. [Authored by AI]"
say "note (${#text} characters): $text"
[ ${#text} -lt 900 ] || { say "the note is too long: not sent"; exit 1; }
[ -n "${DRY:-}" ] && exit 0
out=$(timeout 120 $TTP note --reply 72d013482ae29cd5 "$text" 2>&1); r=$?
say "ttp note rc $r: $(echo "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
[ $r = 0 ] || exit 1
[ $all = 1 ] && touch $A/CHAIN-SEEN && say "all equal and noted: CHAIN-SEEN set"
exit 0
