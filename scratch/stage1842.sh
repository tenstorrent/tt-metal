#!/bin/bash
# t1842: copy a staged tree to yyz2-d30u08 as hard links against a tree already there, and check its changed files.
# Use: stage1842.sh <tree folder name> <tree on the box to link against>
set -u
N=$1; BASE=$2
S=/home/smarton/fasth3/data/flash-ref-overhead/stage; T=/mnt/raid/smarton/fasth3-d30u08; BOX=yyz2-d30u08
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
rsync -a --timeout=120 -e "$SSH" --link-dest=$T/$BASE $S/$N/ $BOX:$T/$N/ || { echo "copy failed"; exit 3; }
rsync -a --timeout=60 -e "$SSH" $S/$N.changed.sha256 $BOX:$T/$N.changed.sha256 || { echo "list copy failed"; exit 3; }
$SSH $BOX "cd $T/$N && sha256sum -c --quiet ../$N.changed.sha256 && echo sha-ok && find . -type f | wc -l && cat COMMIT && df -h $T | tail -1"
