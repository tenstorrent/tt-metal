#!/bin/bash
# task 2026, on the project host: check | keep | rm for folders of done FastH3 tasks on yyz2-c21u08.
#   run2026.sh check <abs path>...         read-only check (chk2026.sh) on the box
#   run2026.sh keep  <abs path>...         copy the small rows, logs and notes to /home/smarton/fasth3/data/c21u08-kept/<folder>/
#   run2026.sh rm <target GiB> <path>...   removal (rm2026.sh) on the box, in the order given, until the target is free
# One ssh login per call (about 11 s on this box); no sudo, no broker, no lock: only FastH3's own folders.
set -u
cd "$(dirname "$0")" || exit 2
BOX=yyz2-c21u08
L=/mnt/raid/smarton/fasth3-c21u08
KEPT=/home/smarton/fasth3/data/c21u08-kept
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30"
cmd=${1:?check|keep|rm}; shift
onbox() { { printf 'set --'; printf ' %q' "$@"; echo; cat "$S"; } | timeout "${TMO:-280}" $SSH "$BOX" bash -s; }
case "$cmd" in
  check) S=chk2026.sh onbox "$@";;
  rm)    S=rm2026.sh onbox "$@";;
  keep)
    for P in "$@"; do
      case "$P" in "$L"/*) ;; *) echo "KEEP REFUSE $P"; continue;; esac
      d=$KEPT/${P#"$L"/}
      mkdir -p "$d"
      timeout "${TMO:-280}" rsync -a -m --max-size=4m -e "$SSH" --exclude='tree-*/' --include='*/' --include='*.jsonl' --include='*.log' --include='*.md' \
        --include='*.tsv' --include='*.csv' --include='*.json' --include='*.txt' --include='*.rc' --include='rc' --exclude='*' \
        "$BOX:$P/" "$d/"
      echo "KEEP $P rc=$? files=$(find "$d" -type f | wc -l) kib=$(find "$d" -type f -printf '%s\n' | awk '{s+=$1} END {printf "%d", s/1024}') -> $d"
    done;;
  *) echo "usage: $0 check|keep|rm ..."; exit 2;;
esac
