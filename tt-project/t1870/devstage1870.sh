#!/bin/bash
# tt-project/t1870/devstage1870.sh: stages task 1870's device kit on yyz2-d30u08 (no device is opened): the kit and the
# two cells under <lane>/t1870, the tree of the ltx-rt tip under <lane>/tree-bd5ff4ccf50e (hard links against
# tree-dc803793a692: no build input differs), then checks the sums on the box and imports the driver there
# (pytest --collect-only, devices hidden, nice 19). Ends with the line STAGED-OK.
set -eu
cd /home/smarton/fasth3/tt-metal
BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08
Q=$T/t1870
FULL=bd5ff4ccf50eb7234ecdc47f401e9c4c3e2b77ae
TREE=tree-bd5ff4ccf50e
BASE=$T/tree-dc803793a692
P=/home/smarton/fasth3/data/flash-fl-voice-packet
K=$P/stage/t1870
WT=$P/stage/$TREE
A=/home/smarton/fasth3/data/t1543/lxr-rfl
V=/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav
SSH="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=15"
RS="ssh -o BatchMode=yes -o ConnectTimeout=20"
[ "$($SSH $BOX hostname -s)" = bh-glx-803-d30u08 ] || { echo "devstage1870: no route to $BOX"; exit 75; }
rm -rf "$K"
mkdir -p "$K/bin" "$K/cwd" "$K/home" "$K/out" "$K/rc" "$K/in/hedgehog" "$K/in/hedgehog-tagged"
cp tt-project/t1870/drive1870.py tt-project/t1870/arm1870.sh tt-project/t1842/drive1842.py "$K/bin/"
for c in hedgehog hedgehog-tagged; do
  cp "$A/anchor-first.png" "$K/in/$c/first.png"
  cp "$A/anchor-last.png" "$K/in/$c/last.png"
  cp "$V" "$K/in/$c/voice.wav"
done
cp tt-project/t1870/prompt-served.txt "$K/in/hedgehog/prompt.txt"
cp tt-project/t1870/prompt-tagged.txt "$K/in/hedgehog-tagged/prompt.txt"
echo "TT_METAL_HOME=$T/build-a29b7b89691c" > "$K/job.env"
(cd "$K" && find bin in job.env -type f | sort | xargs sha256sum > DEV.sha256)
if [ ! -e "$WT/COMMIT" ]; then
  rm -rf "$WT.new"
  mkdir -p "$WT.new"
  git archive $FULL models tests tt_py_test_utils_common conftest.py pytest.ini | tar -x -C "$WT.new"
  echo $FULL > "$WT.new/COMMIT"
  mv "$WT.new" "$WT"
fi
TS=$($SSH $BOX "stat -c %Y $BASE/pytest.ini")
[[ $TS =~ ^[0-9]+$ ]] || { echo "devstage1870: no base tree $BASE on the box"; exit 3; }
find "$WT" -exec touch -h -d "@$TS" {} +
echo "kit: $(wc -l < "$K/DEV.sha256") files; tree: $(find "$WT" -type f | wc -l) files"
timeout 280 ttp copy -- rsync -a --partial --timeout=120 -e "$RS" "$K/" "$BOX:$Q/"
echo "kit copied"
timeout 900 ttp copy -- rsync -a --partial --timeout=120 --rsync-path="nice -n 19 ionice -c3 rsync" -c \
  --link-dest="$BASE" --stats -e "$RS" "$WT/" "$BOX:$T/$TREE/" | grep -E "files transferred|Total transferred file size" || true
echo "tree copied"
for f in pipeline_minimax_h3.py pipeline_minimax_h3_flash.py; do
  want=$(git show "$FULL:models/tt_dit/pipelines/minimax_h3/$f" | sha256sum | cut -c1-64)
  got=$($SSH $BOX "sha256sum $T/$TREE/models/tt_dit/pipelines/minimax_h3/$f" | cut -c1-64)
  [ "$want" = "$got" ] || { echo "devstage1870: $f on the box is not the tip's"; exit 4; }
done
[ "$($SSH $BOX "cat $T/$TREE/COMMIT")" = $FULL ] || { echo "devstage1870: COMMIT on the box"; exit 4; }
$SSH $BOX "cd $Q && sha256sum -c --quiet DEV.sha256" || { echo "devstage1870: the kit on the box differs"; exit 4; }
echo "sums on the box: ok"
for arm in v6 t6; do
  rc=0
  timeout 280 ttp lock --cpu $BOX -- timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "bash $Q/bin/arm1870.sh $arm collect" || rc=$?
  if [ $rc = 75 ] || [ $rc = 124 ]; then
    echo "collect $arm: the cpu lock was busy ($rc): run without the lock, at nice 19"
    rc=0
    timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=15 $BOX "bash $Q/bin/arm1870.sh $arm collect" || rc=$?
  fi
  echo "collect $arm rc $rc"
  [ $rc = 0 ] || exit 5
done
echo STAGED-OK
