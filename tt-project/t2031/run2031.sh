#!/bin/bash
# task 2031, on the project host: check | keep | go for rm2031.sh on yyz2-c21u08 (one ssh login per call).
#   run2031.sh check <target MiB>   read-only: what rm2031.sh would do
#   run2031.sh keep                 copy the small rows, logs and notes of /mnt/raid/smarton/fasth3-t1932 to c21u08-kept/
#   run2031.sh go <target MiB>      the removal
# go refuses unless the sha256 lists of both sides (sha-box.txt, sha-host.txt) are equal file by file.
set -u
cd "$(dirname "$0")" || exit 2
BOX=yyz2-c21u08; KEPT=/home/smarton/fasth3/data/c21u08-kept
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30"
cmd=${1:?check|keep|go}; want=${2:-235520}
onbox() { { printf 'set -- %q %q\n' "$1" "$want"; cat rm2031.sh; } | timeout 280 $SSH "$BOX" bash -s; }
case "$cmd" in
  check) onbox check;;
  go)
    [ "$(grep -c -E '^[0-9a-f]{64}  [0-9]+  ' sha-box.txt)" -eq 23 ] && diff -q <(grep -v SHA_DONE sha-box.txt) <(grep -v SHA_DONE sha-host.txt) > /dev/null ||
      { echo "GO REFUSE sha256 lists differ or are not complete"; exit 3; }
    onbox go;;
  keep)
    mkdir -p "$KEPT/fasth3-t1932"
    timeout 280 rsync -a -m --max-size=4m -e "$SSH" --include='*/' --include='*.jsonl' --include='*.log' --include='*.md' --include='*.tsv' \
      --include='*.csv' --include='*.json' --include='*.txt' --include='*.rc' --include='rc' --include='*.sh' --include='*.py' --include='*.env' --exclude='*' \
      "$BOX:/mnt/raid/smarton/fasth3-t1932/" "$KEPT/fasth3-t1932/"
    echo "KEEP rc=$? files=$(find "$KEPT/fasth3-t1932" -type f | wc -l) kib=$(find "$KEPT/fasth3-t1932" -type f -printf '%s\n' | awk '{s+=$1} END {printf "%d", s/1024}')";;
  *) echo "usage: $0 check|keep|go [target MiB]"; exit 2;;
esac
