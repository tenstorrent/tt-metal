#!/bin/bash
# Task 1940, on blx04: the reference VAE decode of the reference recipe's own final latents (step 3's clip
# em4_ref_s42_cpu), with no model run between the recipe's end and the decode's start. Waits until the recipe run's
# latents are home (rec/s42/done-latents.json, brought by watchrec1940.sh), turns them into the rows xdec1940.py reads
# (lat2rows1940.py), stages them to yyz2-c31u02 as in/<name>.* (ref-s42) and then is the decode watcher (watch1940.sh) for
# them: tail 22 first (the end pose, clip ref_s42_tail22), then all 72 latent frames (clip em4_ref_s42_cpu).
#   ttp detach t1940-refdec --idle-ok "waits on the recipe run, then on the CPU box" -- bash tt-project/t1940/refdec1940.sh
# A try-out of the staging alone: R1940=<folder of latents> L1940=<state folder> NAME=<name> STAGE_ONLY=1.
# State: /home/smarton/fasth3/data/t1940/c31ref/{STARTS,PULLED,watch.stop}; an empty watch.stop ends it.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; TTP=$ROOT/tt-project/harness/bin/ttp; H=yyz2-c31u02; T=/mnt/raid/smarton/fasth3-t1940
R=${R1940:-/home/smarton/fasth3/data/t1940/rec/s42}; L=${L1940:-/home/smarton/fasth3/data/t1940/c31ref}; N=${NAME:-ref-s42}; PY=$ROOT/python_env/bin/python
SSH="ssh -o BatchMode=yes -o ConnectTimeout=12"
say() { echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST') $*"; }
mkdir -p "$L/stage/in"; cd "$ROOT" || exit 4
t0=$(date +%s); tries=0
while :; do
  [ -e "$L/watch.stop" ] && { say "watch.stop: leaving"; exit 0; }
  [ $(($(date +%s) - t0)) -lt 54000 ] || { say "15 h without the recipe's latents: leaving"; exit 7; }
  if [ -s "$R/done-latents.json" ] && [ -s "$R/p2-latent-video.npy" ]; then
    # a file still being copied fails the load: try again on the next round
    out=$(tt-project/harness/bin/fasth3-cpu "$PY" -I tt-project/t1940/lat2rows1940.py "$R/p2-latent-video.npy" \
      "$L/stage/in/$N.lat.npy" "$L/stage/in/$N.json" \
      "the fast recipe in the authors' code on CPU fp32 (ref1940.py on yyz2-c21u08, seed 42, the device's start noise), p2-latent-video.npy" 2>&1 | tail -n 1)
    case $out in "ROWS "*) say "$out"; break ;; esac
    tries=$((tries + 1)); say "rows not made (try $tries): $(echo "$out" | cut -c1-200)"
    [ $tries -lt 10 ] || { say "STOP: 10 tries"; exit 6; }
  fi
  sleep 120
done
(cd "$L/stage" && sha256sum in/$N.lat.npy in/$N.json > MANIFEST-ref.sha256)
tries=0
while :; do
  [ -e "$L/watch.stop" ] && { say "watch.stop: leaving"; exit 0; }
  timeout 900 "$TTP" lock --cpu $H -- "$TTP" copy -- rsync -a --partial -e "$SSH" "$L/stage/" "$H:$T/stage-ref/" < /dev/null > /dev/null 2>&1
  ok=$(timeout 200 "$TTP" lock --cpu $H -- $SSH $H "cd $T/stage-ref && sha256sum -c --quiet MANIFEST-ref.sha256 && cp -f in/$N.lat.npy in/$N.json $T/in/ && echo STAGED-REF ok" < /dev/null 2> /dev/null | tail -n 1)
  [ "$ok" = "STAGED-REF ok" ] && { say "staged to $H:$T/in/$N.*"; break; }
  tries=$((tries + 1)); say "stage try $tries failed: ${ok:-no answer}"
  [ $tries -lt 20 ] || { say "STOP: 20 stage tries"; exit 6; }
  sleep 150
done
[ -z "${STAGE_ONLY:-}" ] || { say "STAGE_ONLY: leaving before the decode"; exit 0; }
exec env NAME=$N CLIP=ref DN=refdec L1940="$L" TAILS="22 0" bash tt-project/t1940/watch1940.sh
