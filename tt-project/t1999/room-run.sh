#!/bin/bash
# task 1999: the room-making on yyz2-c21u08 from the project host (coordinator's word of 13:26 PST 12-16).
#   room-run.sh check <abs path>...        read-only: the message-5106 checks (t1937/chk1937.sh) and named1999.sh
#   room-run.sh keep <abs path>            copy the folder's small result files (rows, logs, notes; under 4 MiB each)
#                                          to /home/smarton/fasth3/data/t1999/kept/<folder>/
#   room-run.sh rm <tag> <GiB> <path>...   remove, in order, until df shows <GiB> free; log removed-<tag>.log
# One ssh per step, 30 s connect timeout (the relayed route answers in 11-29 s). No retry loop.
set -u
cd "$(dirname "$0")" || exit 1
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30"
BOX=yyz2-c21u08
mode=${1:?check|keep|rm}; shift
case "$mode" in
  check)
    $SSH $BOX bash -s -- "$@" < ../t1937/chk1937.sh || exit $?
    $SSH $BOX bash -s -- "$@" < named1999.sh
    ;;
  keep)
    P=${1:?path}; d=/home/smarton/fasth3/data/t1999/kept/${P##*/}
    [[ "$P" =~ ^/mnt/raid/smarton/fasth3-[A-Za-z0-9._/-]+$ ]] || { echo "bad path"; exit 2; }
    mkdir -p "$d" || exit 1
    rsync -a -m --max-size=4m -e "$SSH" --include='*/' --include='*.jsonl' --include='*.log' --include='*.md' \
      --include='*.tsv' --include='*.csv' --include='*.json' --include='*.txt' --include='*.rc' --include='rc' \
      --exclude='*' "$BOX:$P/" "$d/"; rc=$?
    echo "KEEP $P -> $d rc=$rc files=$(find "$d" -type f | wc -l)"
    exit $rc
    ;;
  rm)
    tag=${1:?tag}; gib=${2:?target GiB}; shift 2
    [ "$#" -ge 1 ] || { echo "no path"; exit 2; }
    {
      echo "== $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S PST') batch $tag, target $gib GiB: $*"
      $SSH $BOX bash -s -- "$gib" "$@" < rm1999.sh
      echo "== rc=$? $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
    } 2>&1 | tee -a "removed-$tag.log"
    ;;
  *) echo "usage: room-run.sh check|keep|rm ..."; exit 2;;
esac
