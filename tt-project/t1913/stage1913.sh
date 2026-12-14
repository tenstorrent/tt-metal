#!/bin/bash
# Task 1913: stages the landing head's Python tree and the job kit on yyz2-d30u08 (CPU only, no device).
# The tree is `git archive 866e64f2e43c` of the worktree, hard-linked on the box against task 1909's tree
# (same Python: the tip's own commit 91b739f8f40b changes C++ only). The five-case inputs and drive1842.py are
# copied on the box from task 1909's kit, the clip inputs from task 1891's (read only there); their sums are
# checked against our local copies where we hold one. Run from anywhere; it may be run again.
set -eu
C=866e64f2e43c
R=/home/smarton/fasth3/tt-metal
WT=$R/tt-project/worktrees/t1913
K=$R/tt-project/t1913
L=/home/smarton/fasth3/data/t1913
BX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1913
BUILD=$T/build-91b739f8f40b
FULL=$(git -C $WT rev-parse $C)
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(nice -n 19 rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
mkdir -p $L
rm -rf $L/tree-$C.new $L/tree-$C
mkdir $L/tree-$C.new
git -C $WT archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $L/tree-$C.new
echo $FULL > $L/tree-$C.new/COMMIT
mv $L/tree-$C.new $L/tree-$C
(cd $L/tree-$C && find models/tt_dit -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum) > $L/tree-$C.sha256
"${SSH[@]}" $BX "mkdir -p $Q/bin $Q/in/clip $Q/out $Q/home $Q/cwd $Q/rc"
"${RS[@]}" -c --link-dest=$T/tree-bd1364aa100a $L/tree-$C/ $BX:$T/tree-$C/
"${RS[@]}" -c $R/tt-project/t1909/drive1909.py $K/drive1891.py $K/box/flash1913.sh $BX:$Q/bin/
"${RS[@]}" -c $L/tree-$C.sha256 $BX:$Q/
s() { sha256sum < "$1" | cut -c1-64; }
{
  echo "$(s $R/tt-project/t1909/drive1909.py)  $Q/bin/drive1909.py"
  echo "$(s $R/tt-project/t1842/drive1842.py)  $Q/bin/drive1842.py"
  echo "$(s $K/drive1891.py)  $Q/bin/drive1891.py"
  echo "$(s $K/box/flash1913.sh)  $Q/bin/flash1913.sh"
  echo "$(s /home/smarton/fasth3/data/t1886/edge/edge0a/par.pt)  $Q/in/edge.pt"
  echo "$(s /home/smarton/fasth3/data/t1886/par/par0/par.pt)  $Q/in/par.pt"
} > $L/flash1913.local.sha256
"${RS[@]}" -c $L/flash1913.local.sha256 $BX:$Q/
"${SSH[@]}" $BX "set -e
  cp -p $T/t1909/bin/drive1842.py $Q/bin/drive1842.py
  cp -p $T/t1909/in/edge.pt $Q/in/edge.pt
  cp -p $T/t1909/in/par.pt $Q/in/par.pt
  for f in male0.wav first.jpg last.jpg prompt.txt; do cp -p $T/t1891/in/\$f $Q/in/clip/\$f; done
  chmod +x $Q/bin/*.sh
  test -d $BUILD/build_Release/lib -a -d $BUILD/ttnn -a -d $BUILD/tools -a -e $T/DONE-build-91b739f8f40b
  echo TT_METAL_HOME=$BUILD > $Q/job.env
  sha256sum -c --quiet $Q/flash1913.local.sha256
  { cat $Q/flash1913.local.sha256; sha256sum $Q/in/clip/male0.wav $Q/in/clip/first.jpg $Q/in/clip/last.jpg $Q/in/clip/prompt.txt; } > $Q/flash1913.sha256
  cat $T/tree-$C/COMMIT
  (cd $T/tree-$C && sha256sum -c --quiet $Q/tree-$C.sha256) && sha256sum -c --quiet $Q/flash1913.sha256 && echo STAGED-OK
  echo \"differs from tree-bd1364aa100a: \$(diff -rq $T/tree-$C $T/tree-bd1364aa100a | cut -c1-200 | tr '\n' ';')\"
  echo \"hard links in the encoder file: \$(stat -c %h $T/tree-$C/models/tt_dit/models/audio_vae/minimax_h3/encoder_minimax_h3_audio.py)\"
  cat $Q/flash1913.sha256"
"${SSH[@]}" $BX "cat $Q/flash1913.sha256" > $K/flash1913.sha256
cp $L/tree-$C.sha256 $K/tree-$C.sha256
echo "staged $FULL on $BX"
