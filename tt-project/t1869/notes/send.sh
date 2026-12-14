#!/bin/bash
# send.sh <file> [--to ltx-rt-mac]; file name is <n>.<note id>.txt; sends once, logs to sent.txt
f="$1"; shift
id=$(basename "$f" .txt); id=${id##*.}
[ -e "$f.sent" ] && { echo "already sent: $f"; exit 3; }
now=$(TZ=America/Los_Angeles date +'%H:%M')
text=$(sed "s/HH:MM PST/$now PST/" "$f")
n=$(printf %s "$text" | wc -m)
[ "$n" -le 1000 ] || { echo "too long: $n"; exit 4; }
out=$(ttp note "$@" --reply "$id" "$text" 2>&1); rc=$?
printf '%s\n' "$text" > "$f.sent"
echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST %m-%d') file=$f reply_to=$id chars=$n rc=$rc out=$(printf %s "$out" | tr '\n' ' ' | cut -c1-400)" | tee -a sent.txt
