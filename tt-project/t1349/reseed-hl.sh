#!/bin/bash
# Task 1349: swap the reflink copy at data/t1275/jit (made 08:25 PST by reseed.sh, 10.4 G on du's count) for a
# hard-link copy of task 1316's cache, as prep1324.sh does: du counts hard-linked files once, so the folder's
# reading does not carry the cache twice. The reflink copy is moved aside, not removed here.
set -u
S=/home/smarton/fasth3/data/t1316/jit; T=/home/smarton/fasth3/data/t1275/jit
[ -d "$S" ] && [ -d "$T" ] || { echo "seed or target missing"; exit 2; }
[ -e "$T.hl1349" ] || [ -e "$T.rl1349" ] && { echo "left-overs of an earlier run, look first"; exit 3; }
cp -al "$S" "$T.hl1349" || { echo "hard-link copy failed"; exit 4; }
mv "$T" "$T.rl1349" && mv "$T.hl1349" "$T" && echo "swapped: $T is hard links to $S; old copy at $T.rl1349" && exit 0
echo "swap failed"; exit 5
