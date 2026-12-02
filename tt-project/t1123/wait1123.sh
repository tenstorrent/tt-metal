#!/bin/bash
# wait1123.sh <rows already read> <the sequence's .rc file>   (read only, model-free: the task's retry_when)
# Exit 0 (wake the task) when clips/index.jsonl has more rows than were read, when the sequence ended (its .rc file is
# there), or when chains/seq.log got no line for 30 minutes (seq1123s.sh writes one at least every 15, so a silent
# log is a stuck or dead sequence). Exit 1 while none of these holds. It prints one line naming the wait.
D=$(cd "$(dirname "$0")" && pwd); I=/home/smarton/fasth3/private/lightx2v-10eros/clips/index.jsonl
read=${1:?rows already read}; rc=${2:?the sequence rc file}
n=$(grep -c . "$I" 2> /dev/null); n=${n:-0}
[ "$n" -le "$read" ] || { echo "task 1123: $n rows in the clip index, $read read: new clips to read"; exit 0; }
[ ! -e "$rc" ] || { echo "task 1123: the sequence ended (code $(head -c 20 "$rc" | tr -d '\n'))"; exit 0; }
age=$(($(date +%s) - $(stat -c %Y "$D/chains/seq.log" 2> /dev/null || echo 0)))
[ "$age" -lt 1800 ] || { echo "task 1123: no sequence log line for $((age / 60)) minutes"; exit 0; }
echo "task 1123 waits: $n rows in the clip index ($read read), the sequence's last log line is $((age / 60)) min old"
exit 1
