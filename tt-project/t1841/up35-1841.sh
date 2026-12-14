#!/bin/bash
# up35-1841.sh: on yyz2-d35u02, arm A of task 1841 (the authors' Flash code as released, the reference voice run,
# 6 forwards and the decode) beside arm B on yyz2-d30u08: the coordinator's 23:00 PST 12-13 update. Host CPUs only,
# no chip access, no token, files only under /mnt/raid/smarton/fasth3-t1841.
#  1. the Flash reference weights (8 files, 26 GB) from the public Hugging Face repo at the pinned revision, by curl
#     (as task 1793's pull1793.sh did on yyz2-d30u08), each checked by size and sha256 against our list;
#  2. the set-up of job1841.sh (venv, hash checks of the lane's MiniMax-H3 parts and of the weights, links);
#  3. the render, once no other render is pinned on CPUs 32-55 and 200 GB of memory are available (one look a
#     minute, at most 4 h).
# After a reboot or a stop: start it again, it goes on after the last saved forward. An owner pauses the render with
# an empty file named stop in this folder (it leaves between two forwards).
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[up35-1841 $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1841) ;; *) say "STOP: this rig runs only from /mnt/raid/smarton/fasth3-t1841, not $T"; exit 3 ;; esac
case $(hostname -s) in *d35u02) ;; *) say "STOP: this script is for yyz2-d35u02, not $(hostname -s)"; exit 3 ;; esac
L=/mnt/raid/smarton/fasth3-d35u02; Q=$T/q; F=$Q/flash
URL=https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/6834923e1a9ca4d15a2349a622b6677bea1404cb
mkdir -p $F/ref2va_bf16 $T/home $Q/in; cd $T
ln -sfn $T/in/voice $Q/in/voice
if [ ! -e $T/weights.ok ]; then
  free=$(df --output=avail -BG /mnt/raid | tail -n 1 | tr -cd 0-9)
  [ "${free:-0}" -ge 80 ] || { say "STOP: only ${free:-?} GB free on /mnt/raid: the weights (26 GB) and the render want 80"; exit 4; }
  while read -r sha size f; do
    [ -n "$f" ] || continue
    ok=0
    for try in 1 2 3; do
      if [ "$(stat -c %s $F/$f 2> /dev/null)" != "$size" ]; then
        env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home nice -n 19 ionice -c3 curl -q --fail --location --silent \
          --show-error --connect-timeout 30 --max-time 1500 --limit-rate 50M -C - -o $F/$f $URL/$f < /dev/null ||
          { say "$f: fetch try $try failed"; sleep 20; continue; }
      fi
      [ "$(stat -c %s $F/$f 2> /dev/null)" = "$size" ] && echo "$sha  $F/$f" | nice -n 19 sha256sum -c --quiet - && { ok=1; break; }
      say "$f: size or sha256 wrong on try $try: fetching it again"; rm -f $F/$f
    done
    [ $ok = 1 ] || { say "STOP: $f did not arrive whole in 3 tries"; exit 5; }
    say "$f is here, sha256 ok"
  done < $T/bin/FILES.ref2va_bf16
  touch $T/weights.ok; say "weights: $(grep -c . $T/bin/FILES.ref2va_bf16) files fetched and checked"
fi
n=0  # the noise files and the text state come from the project host over the shared copy queue: one look a minute, at most 3 h
until (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256 && nice -n 19 sha256sum -c --quiet SEED.sha256) > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -gt 180 ] && { say "STOP: after 3 h the staged files (noise, text state) are not whole"; echo 6 > $T/chain-a.rc; exit 6; }
  [ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): leaving"; exit 75; }
  sleep 60
done
say "the staged files are whole (waited $n min for them)"
export LANE=$L Q1793=$Q
bash $T/bin/job1841.sh setup; s=$?
[ $s = 0 ] || { say "STOP: the set-up ended $s"; echo $s > $T/chain-a.rc; exit $s; }
C=voice WAIT_LANE=240 bash $T/bin/job1841.sh; a=$?
echo $a > $T/chain-a.rc; say "arm A ended $a"
exit 0
