#!/bin/bash
# chain1895a.sh fetch | SCENE SEED: on a shared box, for task 1895's authors' reference renders.
#   fetch        (only where box.env says FETCH=1: yyz2-d26u08) the public Flash fl2va_bf16 weights (9 files, 27 GB)
#                from VideoRebirthAI/hyperflow-h3-flash at the pinned revision into w/fl2va_bf16: curl without a
#                token, nice 19, idle io, at most 50 MB/s, each file checked against our sha256 list
#                (recipe of tt-project/t1841/upd26-1841.sh)
#   SCENE SEED   the fetch if this box needs it, then waits (one look a minute, at most 3 h) until the staged files
#                and the scene's text state are whole, then job1895a.sh SCENE SEED. Its exit code: chain-SCENE-sSEED.rc
# Host CPUs only, no chip access, no token; every file of it lies under /mnt/raid/smarton/fasth3-t1895.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[chain1895a $(date -u +%FT%TZ)] $*"; }
case $T in /mnt/raid/smarton/fasth3-t1895) ;; *) say "STOP: this rig runs only from /mnt/raid/smarton/fasth3-t1895, not $T"; exit 3 ;; esac
. $T/box.env
URL=https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/6834923e1a9ca4d15a2349a622b6677bea1404cb
mkdir -p $T/home; cd $T
# get <url> <file> <sha256>: fetch one file (resumed, at most 50 MB/s, nice 19, idle io) until it hashes to our list
get() {
  local try free
  for try in 1 2 3; do
    [ -s "$2" ] && echo "$3  $2" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && return 0
    free=$(df --output=avail -BG /mnt/raid | tail -n 1 | tr -cd 0-9)
    [ "${free:-0}" -ge 100 ] || { say "STOP: ${free:-?} GB free on /mnt/raid: under 100, nothing more is fetched"; return 4; }
    mkdir -p "$(dirname "$2")"
    env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home nice -n 19 ionice -c3 curl -q --fail --location --silent \
      --show-error --connect-timeout 30 --max-time 1500 --limit-rate 50M -C - -o "$2" "$1" < /dev/null ||
      { say "$2: fetch try $try failed"; sleep 20; continue; }
    echo "$3  $2" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && return 0
    say "$2: sha256 wrong on try $try: fetching it again"; rm -f "$2"
  done
  say "STOP: $2 did not arrive whole in 3 tries"; return 5
}
exec 8> $T/fetch.lock; flock 8   # run 7447: two chains may start together, one fetches
if [ "${FETCH:-0}" = 1 ] && [ ! -e $T/weights.ok ]; then
  case $W in $T/w) ;; *) say "STOP: FETCH=1 but W=$W is not $T/w"; exit 3 ;; esac
  while read -r sha f; do
    [ -n "$f" ] || continue
    case $f in *hyperflow_h3_flash_int8.py) continue ;; esac   # the INT8 loader: not used, in none of our copies
    # SEEDW: a partial copy already on the box; a file of it is taken first and must hash like a fetched one
    [ -z "${SEEDW:-}" ] || [ -e $W/$f ] || [ ! -s $SEEDW/$f ] || { mkdir -p "$(dirname $W/$f)"; nice -n 19 cp $SEEDW/$f $W/$f; }
    get $URL/$f $W/$f $sha || { r=$?; echo $r > $T/fetch.rc; exit $r; }
    say "$f is here, sha256 ok"
  done < $T/bin/SHA256SUMS.fl2va_bf16
  touch $T/weights.ok; echo 0 > $T/fetch.rc; say "weights: fl2va_bf16 fetched and checked ($(du -sh $W/fl2va_bf16 | cut -f1))"
fi
flock -u 8; exec 8>&-
[ "${1:-}" = fetch ] && exit 0
S=${1:?fetch, or a scene}; K=${2:?seed}
n=0  # the text state comes from the project host (prep1895a.sh sends it when it is made)
until (cd $T && nice -n 19 sha256sum -c --quiet MANIFEST.sha256 && sha256sum -c --quiet SEED-$S.sha256) > /dev/null 2>&1; do
  n=$((n + 1)); [ $n -gt 180 ] && { say "STOP: after 3 h the staged files (text state of $S) are not whole"; echo 6 > $T/chain-$S-s$K.rc; exit 6; }
  [ -e $T/stop ] && [ ! -s $T/stop ] && { say "an empty stop file is here (an owner's pause): leaving"; exit 75; }
  sleep 60
done
say "the staged files are whole (waited $n min for them)"
bash $T/bin/job1895a.sh $S $K; a=$?
echo $a > $T/chain-$S-s$K.rc; say "render $S s$K ended $a"
exit $a
