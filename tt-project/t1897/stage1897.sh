#!/bin/bash
# tt-project/t1897/stage1897.sh: stages task 1897's fixture on yyz2-d30u08 (no device is opened): the kit under
# <lane>/t1897 (bin/fix1897.py, bin/arm1897.sh, job.env) and the tree of the branch commit under <lane>/t1897/tree
# (hard links against tree-bd5ff4ccf50e), then checks the sums on the box and collects the driver there
# (pytest --collect-only, devices hidden, nice 19). Ends with the line STAGED-OK. After devstage1870.sh.
set -eu
cd /home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1897
FULL=$(sed -n 's/^FULL=//p' tt-project/t1897/arm1897.sh)
BASE=$T/tree-bd5ff4ccf50e
P=/home/smarton/fasth3/data/t1897/stage
K=$P/t1897
WT=$P/tree-${FULL:0:12}
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"
RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
[[ $FULL =~ ^[0-9a-f]{40}$ ]] || { echo "stage1897: no commit in arm1897.sh"; exit 2; }
[ "$($SSH $BOX hostname -s)" = bh-glx-803-d30u08 ] || { echo "stage1897: no route to $BOX"; exit 75; }
rm -rf "$K"
mkdir -p "$K/bin" "$K/cwd" "$K/home" "$K/out" "$K/rc"
cp tt-project/t1897/fix1897.py tt-project/t1897/arm1897.sh "$K/bin/"
echo "TT_METAL_HOME=$T/build-a29b7b89691c" > "$K/job.env"
(cd "$K" && find bin job.env -type f | sort | xargs sha256sum > DEV.sha256)
if [ ! -e "$WT/COMMIT" ]; then
  rm -rf "$WT.new"
  mkdir -p "$WT.new"
  git archive "$FULL" models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C "$WT.new"
  echo "$FULL" > "$WT.new/COMMIT"
  mv "$WT.new" "$WT"
fi
TS=$($SSH $BOX "stat -c %Y $BASE/pytest.ini")
[[ $TS =~ ^[0-9]+$ ]] || { echo "stage1897: no base tree $BASE on the box"; exit 3; }
find "$WT" -exec touch -h -d "@$TS" {} +
echo "kit: $(wc -l < "$K/DEV.sha256") files; tree: $(find "$WT" -type f | wc -l) files"
timeout 280 ttp copy -- rsync -a --partial --timeout=120 -e "$RS" "$K/" "$BOX:$Q/"
echo "kit copied"
timeout 900 ttp copy -- rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -c \
  --link-dest="$BASE" --stats -e "$RS" "$WT/" "$BOX:$Q/tree/" | grep -E "files transferred|Total transferred file size" || true
echo "tree copied"
for f in models/tt_dit/models/transformers/minimax_h3/sol_prepass.py models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py; do
  want=$(git show "$FULL:$f" | sha256sum | cut -c1-64)
  got=$($SSH $BOX "sha256sum $Q/tree/$f" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "stage1897: $f on the box is not the commit's"; exit 4; }
done
[ "$($SSH $BOX "cat $Q/tree/COMMIT")" = "$FULL" ] || { echo "stage1897: COMMIT on the box"; exit 4; }
$SSH $BOX "cd $Q && sha256sum -c --quiet DEV.sha256" || { echo "stage1897: the kit on the box differs"; exit 4; }
echo "sums on the box: ok"
rc=0
timeout 400 ttp lock --cpu $BOX -- timeout 330 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "bash $Q/bin/arm1897.sh collect" || rc=$?
[ $rc = 0 ] || { echo "stage1897: collect rc $rc"; exit 5; }
echo STAGED-OK
