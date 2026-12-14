#!/bin/bash
# fetch1876.sh: on yyz2-d26u08, fetch the MiniMax-H3 base transformer (16 files, 62 GB fp32) for task 1876 from the
# public Hugging Face repo MiniMaxAI/MiniMax-H3 by curl (no token, no login), 2 files at once, each at most 50 MB/s,
# nice 19, idle io; every file checked against the project's sha256 list (bin/SHA256SUMS.tf1876). The fetch pattern
# is task 1841's upd26-1841.sh `get`. Optional: ADAPTER_URL=<url> fetches the adapter the same way.
# Ends 0 with model/transformer.ok written when all 16 files hash right. Re-run after a stop: it resumes.
set -uo pipefail
T=$(cd "$(dirname "$0")/.." && pwd)
say() { echo "[fetch1876 $(date -u +%FT%TZ)] $*"; }
case $T in /home/smarton/fasth3-t1876) ;; *) say "STOP: runs only from /home/smarton/fasth3-t1876, not $T"; exit 3 ;; esac
case $(hostname -s) in *d26u08) ;; *) say "STOP: this script is for yyz2-d26u08, not $(hostname -s)"; exit 3 ;; esac
UH=https://huggingface.co/MiniMaxAI/MiniMax-H3/resolve/main
M=$T/model; mkdir -p $M/transformer $T/home $T/lx
get() {
  local try free
  for try in 1 2 3; do
    [ -s "$2" ] && echo "$3  $2" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && return 0
    free=$(df --output=avail -BG /home | tail -n 1 | tr -cd 0-9)
    [ "${free:-0}" -ge 150 ] || { say "STOP: ${free:-?} GB free on /home: under 150, nothing more is fetched"; return 4; }
    mkdir -p "$(dirname "$2")"
    env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$T/home nice -n 19 ionice -c3 curl -q --fail --location --silent \
      --show-error --connect-timeout 30 --max-time 1500 --limit-rate 50M -C - -o "$2" "$1" < /dev/null ||
      { say "$2: fetch try $try failed"; sleep 20; continue; }
    echo "$3  $2" | nice -n 19 sha256sum -c --quiet - > /dev/null 2>&1 && return 0
    say "$2: sha256 wrong on try $try: fetching it again"; rm -f "$2"
  done
  say "STOP: $2 did not arrive whole in 3 tries"; return 5
}
lane() {  # lane <0|1>: every second line of the list
  local n=0 rc=0
  while read -r sha f; do
    [ -n "$f" ] || continue; f=${f#./}; n=$((n + 1))
    [ $((n % 2)) = "$1" ] || continue
    get $UH/$f $M/$f $sha || { rc=$?; break; }
    say "$f is here, sha256 ok"
  done < $T/bin/SHA256SUMS.tf1876
  return $rc
}
say "start: 16 transformer files, 2 lanes"
lane 0 & p0=$!
lane 1 & p1=$!
wait $p0; r0=$?; wait $p1; r1=$?
[ $r0 = 0 ] && [ $r1 = 0 ] || { say "STOP: lanes ended $r0 $r1"; exit 5; }
(cd $M && nice -n 19 sha256sum -c --quiet $T/bin/SHA256SUMS.tf1876) || { say "STOP: the final sha256 pass failed"; exit 6; }
touch $M/transformer.ok; say "transformer: 16 files fetched, sha256 ok, $(du -sh $M/transformer | cut -f1)"
exit 0
