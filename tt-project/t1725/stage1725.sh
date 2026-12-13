#!/bin/bash
# t1725, blx04 side: put the two trees (ltx-rt tip, the head) and the drivers on yyz2-d30u08. Disk only, no device, no
# build and no render there. Trees go by rsync with --link-dest against task 1709's tree on the box (by checksum), so
# only the files that differ travel. Writes only under /mnt/raid/smarton/fasth3-d30u08/t1725.
#   stage1725.sh <base commit 12 hex> <head commit 12 hex>
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1725; X=$W/tt-project/t1725; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1725; D=/home/smarton/fasth3/data/t1725/box
S="ssh -o BatchMode=yes -o ConnectTimeout=15"; BASE=${1:?base}; HEAD=${2:?head}
mkdir -p $D/export $D/jobs
timeout 40 $S $BOX "mkdir -p $Q/in $Q/jobs $Q/out $Q/stop $Q/tmp/cwd" || { echo "stage1725: no ssh to $BOX"; exit 255; }
for c in $BASE $HEAD; do
  E=$D/export/tree-$c
  if [ ! -e $E/COMMIT ]; then
    rm -rf $E.new; mkdir -p $E.new
    $P/harness/bin/fasth3-cpu bash -c "git -C $W archive $c models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $E.new" || { echo "stage1725: export of $c failed"; exit 3; }
    echo $c > $E.new/COMMIT; mv $E.new $E
  fi
  if ! timeout 40 $S $BOX "test -e $Q/tree-$c/COMMIT"; then
    timeout 60 $S $BOX "rm -rf $Q/tree-$c.new"
    timeout 280 rsync -rlc --bwlimit=4000 --rsync-path="nice -n 19 ionice -c3 rsync" -e "$S" \
      --link-dest=$T/t1709/tree-731af3ffe2de --link-dest=$Q/tree-$BASE $E/ $BOX:$Q/tree-$c.new/ || { echo "stage1725: rsync of $c failed ($?)"; exit 4; }
    timeout 40 $S $BOX "mv $Q/tree-$c.new $Q/tree-$c" || exit 4
  fi
  echo "tree-$c: $(timeout 60 $S $BOX "cat $Q/tree-$c/COMMIT; find $Q/tree-$c -type f | wc -l; find $Q/tree-$c -type f -links 1 | wc -l" | tr '\n' ' ') (COMMIT, files, files not linked)"
done
timeout 120 rsync -c --bwlimit=4000 -e "$S" $X/drive1725.py $X/job1725.sh $X/runbox1725.sh $BOX:$Q/ || exit 4
timeout 60 rsync -c --bwlimit=4000 -e "$S" /home/smarton/fasth3/data/t1722/in/ref-a65.wav $BOX:$Q/in/ || exit 4
IN="in/t1663/first.jpg in/t1663/last.jpg in/t1663/prompt.txt t1707/in/ref-a5.wav t1707/in/ref-a8.wav t1725/in/ref-a65.wav t1725/drive1725.py t1725/job1725.sh t1725/runbox1725.sh"
timeout 60 $S $BOX "chmod +x $Q/job1725.sh $Q/runbox1725.sh; cd $T && sha256sum $IN | cut -c1-16" > $D/jobs/stage.box 2>&1
(cd /home/smarton/fasth3/data && sha256sum t1663/stage/in/t1663/first.jpg t1663/stage/in/t1663/last.jpg t1663/stage/in/t1663/prompt.txt \
  /home/smarton/fasth3/private/audio-ref/t1707/in/ref-a5.wav /home/smarton/fasth3/private/audio-ref/t1707/in/ref-a8.wav \
  t1722/in/ref-a65.wav $X/drive1725.py $X/job1725.sh $X/runbox1725.sh | cut -c1-16) > $D/jobs/stage.here 2>&1
if cmp -s $D/jobs/stage.box $D/jobs/stage.here; then echo "inputs and drivers: 9 files, sha256 equal here and on the box"; else echo "stage1725: sha256 DIFFER"; paste $D/jobs/stage.box $D/jobs/stage.here; exit 5; fi
timeout 60 rsync -c --bwlimit=4000 -e "$S" $BOX:$T/t1709/out/cuta/results.jsonl $D/t1709-cuta.jsonl || echo "stage1725: task 1709's rows not fetched"
echo "STAGED $BASE $HEAD"
