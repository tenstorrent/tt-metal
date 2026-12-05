#!/bin/bash
# Task 1349: put a kernel cache back at data/t1275/jit (removed at 08:16 PST 12-05): run1292.sh, run1305.sh and
# run1306.sh stop at their input check without it. Reflink copy of task 1316's cache (same build, t1140-land).
set -u
S=/home/smarton/fasth3/data/t1316/jit; T=/home/smarton/fasth3/data/t1275/jit
[ -d "$S" ] || { echo "no seed $S"; exit 2; }
[ -e "$T" ] && { echo "$T exists, nothing done"; exit 0; }
[ -e "$T.new1349" ] && { echo "$T.new1349 exists: a half copy of an earlier run, look first"; exit 3; }
cp -a --reflink=always "$S" "$T.new1349" && mv "$T.new1349" "$T" && echo "reseeded $T from $S" && exit 0
echo "reflink copy failed"; exit 4
