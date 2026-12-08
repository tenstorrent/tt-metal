#!/bin/bash
# prep1482.sh: stages the device job's inputs under /home/smarton/fasth3/data/t1482 as reflink copies of task
# 1449's (same btrfs volume, so no new space until a file changes). CPU only; run it through harness/bin/fasth3-cpu.
set -euo pipefail
S=/home/smarton/fasth3/data/t1449; R=/home/smarton/fasth3/data/t1482; DATA=/home/smarton/fasth3/data
mkdir -p $R/tmp $R/frames
for d in tree-b531da7f5201 dit_cache jit; do
  if [ ! -e $R/$d ]; then rm -rf $R/$d.part; cp -a --reflink=auto $S/$d $R/$d.part; mv $R/$d.part $R/$d; fi
done
find $R/dit_cache -name '*.lock' -delete
[ -z "$(find $R/dit_cache $R/jit -xtype l -print -quit)" ] || { echo "PREP1482 broken link under dit_cache or jit"; exit 3; }
cp -a --reflink=auto $S/cases.json $R/cases.json
cp -a --reflink=auto $S/frames/. $R/frames/
[ "$(cat $R/tree-b531da7f5201/COMMIT)" = "$(head -c 40 "$(dirname "$0")/HEAD.sha")" ] || { echo "PREP1482 tree commit differs"; exit 3; }
# The pan clip's last picture is taken only from a folder whose first picture is byte for byte the as-served pan
# clip's, and only when every such copy on disk is the same file: a different last picture would change the pair.
first=$(sha256sum < $S/frames/ex2-first.png); last=
for t in t1460 t1472; do
  f=$DATA/$t/frames/ex2-last.png; [ -f $f ] || continue
  [ "$(sha256sum < $DATA/$t/frames/ex2-first.png)" = "$first" ] || { echo "PREP1482 $t: ex2-first.png differs from task 1449's"; exit 3; }
  h=$(sha256sum < $f); [ -z "$last" ] || [ "$h" = "$last" ] || { echo "PREP1482 $t: ex2-last.png differs between tasks"; exit 3; }
  [ -n "$last" ] || cp -a --reflink=auto $f $R/frames/ex2-last.png; last=$h
done
[ -n "$last" ] || { echo "PREP1482 no ex2-last.png found"; exit 3; }
echo "PREP1482 ok: $(ls $R | tr '\n' ' '); frames: $(ls $R/frames | tr '\n' ' '); ex2-last sha256 ${last:0:16}"
