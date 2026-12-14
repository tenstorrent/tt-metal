#!/bin/bash
# upd26-1841.sh: on yyz2-d26u08, arm A of task 1841 (the authors' Flash code as released, the reference voice run,
# 6 forwards and the decode). The coordinator's 23:58 PST 12-13 update names this box first ("Place arm A on
# yyz2-d26u08 by the rules of message id 5096"): no credentials on the box, venv and caches under the home folder
# (not /mnt/raid), nothing installed on the system. Host CPUs only, no chip access, no token; every file of it lies
# under /home/smarton/fasth3-t1841. The box had no FastH3 files at 00:25 PST 12-14, so this script fetches all it needs:
#  1. the MiniMax-H3 parts the rig reads (VAE, audio VAE, tokenizer, processor, schedulers: 21 files, 11 GB) from
#     the public Hugging Face repo MiniMaxAI/MiniMax-H3, by curl, each checked against our sha256 list;
#  2. the Flash reference weights (8 files, 26 GB) from the public repo VideoRebirthAI/hyperflow-h3-flash at the
#     pinned revision, each checked by size and sha256 against our list;
#  3. the set-up of job1841.sh (venv with uv under this folder, hash checks, links);
#  4. the render on CPUs 8-31 with 24 threads at nice 19, once no other FastH3 render is pinned there and 200 GB of
#     memory are available (one look a minute, at most 60 min).
# After a reboot or a stop: start it again, it goes on after the last saved forward. An owner pauses the render with
# an empty file named stop in this folder (it leaves between two forwards).
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[upd26-1841 $(date -u +%FT%TZ)] $*"; }
case $T in /home/smarton/fasth3-t1841) ;; *) say "STOP: this rig runs only from /home/smarton/fasth3-t1841, not $T"; exit 3 ;; esac
case $(hostname -s) in *d26u08) ;; *) say "STOP: this script is for yyz2-d26u08, not $(hostname -s)"; exit 3 ;; esac
L=$T/lane; M=$L/models/minimax-h3; Q=$T/q; F=$Q/flash
UH=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main
URL=https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/6834923e1a9ca4d15a2349a622b6677bea1404cb
mkdir -p $M $F/ref2va_bf16 $T/home $Q/in; cd $T
ln -sfn $T/in/voice $Q/in/voice
# get <url> <file> <sha256>: fetch one file (resumed, at most 50 MB/s, nice 19, idle io) until it hashes to our list
get() {
  local try free
  for try in 1 2 3; do
    [ -s "$2" ] && echo "$3  $2" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && return 0
    free=$(df --output=avail -BG /home | tail -n 1 | tr -cd 0-9)
    [ "${free:-0}" -ge 100 ] || { say "STOP: ${free:-?} GB free on /home: under 100, nothing more is fetched"; return 4; }
    mkdir -p "$(dirname "$2")"
    env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home nice -n 19 ionice -c3 curl -q --fail --location --silent \
      --show-error --connect-timeout 30 --max-time 1500 --limit-rate 50M -C - -o "$2" "$1" < /dev/null ||
      { say "$2: fetch try $try failed"; sleep 20; continue; }
    echo "$3  $2" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && return 0
    say "$2: sha256 wrong on try $try: fetching it again"; rm -f "$2"
  done
  say "STOP: $2 did not arrive whole in 3 tries"; return 5
}
if [ ! -e $T/weights.ok ]; then
  while read -r sha f; do
    [ -n "$f" ] || continue; f=${f#./}
    get $UH/$f $M/$f $sha || { r=$?; echo $r > $T/chain-a.rc; exit $r; }
  done < $T/bin/SHA256SUMS.h3-parts
  say "MiniMax-H3 parts: $(grep -c . $T/bin/SHA256SUMS.h3-parts) files fetched and checked"
  while read -r sha size f; do
    [ -n "$f" ] || continue
    get $URL/$f $F/$f $sha || { r=$?; echo $r > $T/chain-a.rc; exit $r; }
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
C=voice CPUS=8-31 THREADS=24 WAIT_LANE=60 bash $T/bin/job1841.sh; a=$?
echo $a > $T/chain-a.rc; say "arm A ended $a"
exit 0
