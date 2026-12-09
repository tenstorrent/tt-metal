#!/bin/bash
# t1597: the ltx-rt tip on f201 beside the first tree: blx04's build of the tip's build key and the tip's Python
# tree, as new folders (build-<key>, tree-<12 hex>), then the import check with every device hidden. CPU and network
# only, at nice 19; it writes only under /home/smarton/fasth3-f201 and opens no chip. Ends with TIP_OK and the file
# DONE-tip on the box (its line: tree folder, build folder, commit).
# Usage: ttp detach tip1597 --idle-ok "waits on copies to f201" -- tt-project/t1597/tip1597.sh [<commit>]
set -eo pipefail
G=/home/smarton/fasth3/tt-metal; P=$G/tt-project; D=/home/smarton/fasth3/data/t1597
BOX=f201; T=/home/smarton/fasth3-f201
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30"
RS=(nice -n 19 rsync -a --partial --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
C=$(git -C $G rev-parse --verify "${1:-origin/ltx-rt}^{commit}")
set -- $($P/harness/bin/fasth3-build --key $C); K=$1; B0=/home/smarton/fasth3/data/builds/$K
case $K in ''|*[!0-9a-f]*) echo "tip: no build key for $C"; exit 3 ;; esac
[ -s $B0/ttnn/ttnn/_ttnn.so ] && [ -d $B0/build_Release/lib ] && flock -n $B0.lock true || { echo "tip: no finished build of key $K on blx04 ($B0)"; exit 3; }
git -C $G diff --quiet $K $C -- ttnn tt_metal || { echo "tip: $C changes ttnn or tt_metal against key $K"; exit 3; }
W=$D/tree-${C:0:12}
if [ ! -e $W/COMMIT ]; then
  rm -rf $W.new; mkdir -p $W.new
  git -C $G archive $C models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C $W.new
  echo $C > $W.new/COMMIT; mv $W.new $W
fi
"${RS[@]}" $W $BOX:$T/
say "tree-${C:0:12} on the box: $($SSH $BOX "cat $T/tree-${C:0:12}/COMMIT")"
"${RS[@]}" -z --link-dest=../build-f1d42f712847 --exclude=/.git --exclude=/.cpmcache --exclude=/tech_reports --exclude=/docs \
  --exclude=/tt-train --exclude=/models --exclude=/tests --exclude=/tt-project --exclude=/build_Release/_deps \
  --exclude=/build_Release/CMakeFiles --exclude='__pycache__' $B0/ $BOX:$T/build-$K/
say "build-$K on the box: $($SSH $BOX "cd $T/build-$K && ls ttnn/ttnn/_ttnn.so && du -sh . | cut -f1" | tr '\n' ' ')"
BB=$T/build-$K; WW=$T/tree-${C:0:12}; L=$T/tmp/check-tip
$SSH $BOX "mkdir -p $L/jit && nice -n 19 ionice -c3 taskset -c 56-63 env -i PATH=$T/venv/bin:/usr/local/bin:/usr/bin:/bin HOME=$T/home TMPDIR=$T/tmp LANG=C.UTF-8 TT_VISIBLE_DEVICES= W=$WW B=$BB LD_LIBRARY_PATH=$BB/build_Release/lib TT_METAL_HOME=$BB HF_HUB_OFFLINE=1 TT_METAL_CACHE=$L/jit $T/venv/bin/python -I -B $T/bin/imp.py > $L/imp.log 2>&1; rc=\$?; grep -a IMPORT_OK $L/imp.log | cut -c1-200 || tail -n 12 $L/imp.log | cut -c1-240; [ \$rc = 0 ] && grep -aq IMPORT_OK $L/imp.log && echo 'tree-${C:0:12} build-$K $C' > $T/DONE-tip; exit \$rc"
say "TIP_OK tree-${C:0:12} build-$K: $($SSH $BOX "cat $T/DONE-tip")"
