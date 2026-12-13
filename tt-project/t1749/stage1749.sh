#!/bin/bash
# stage1749.sh: stages task 1749's lane folder on yyz2-d30u08 (files only, no device): the driver (a byte copy
# of task 1744's), two trees as hard-link copies of the staged f262f850d736 tree with the files under models/
# that differ sent as new files (the ltx-rt tip b81e9c0ca24f and the tree the fleet serves, 54bc1bd94258; both
# run on the staged build a29b7b89691c, which is the served tree's own build key), the voice set, the job
# script; then the card file's header compare and its re-hash at nice 19. Safe to run again.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1749
V=/home/smarton/fasth3/private/voice-ref/set; BASE=f262f850d736; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
X=$(mktemp -d /tmp/t1749-stage.XXXXXX); trap 'rm -rf $X' EXIT
PIPE=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
timeout 60 $S $BOX "set -e; mkdir -p $Q/in $Q/out; cp $T/t1744/drive1744.py $Q/drive1749.py.new; mv $Q/drive1749.py.new $Q/drive1749.py" || { echo "stage: folder failed"; exit 4; }
tree() {  # <12 characters of the commit>
  local c=$1 x=$X/$1 f; mkdir -p $x/tree
  git -C $R diff --name-status $BASE $c -- models conftest.py pytest.ini tests tt_py_test_utils_common > $x/status
  grep -v -E '^[MAD]	' $x/status | grep -q . && { echo "stage $c: a status this script does not handle"; return 3; }
  for f in $(grep -E '^[MA]	' $x/status | cut -f2); do mkdir -p $x/tree/$(dirname $f); git -C $R show $c:$f > $x/tree/$f || return 3; done
  git -C $R rev-parse $c > $x/tree/COMMIT
  grep -E '^D	' $x/status | cut -f2 > $x/gone
  timeout 120 $S $BOX "set -e; [ -e $Q/tree-$c/COMMIT ] || { rm -rf $Q/tree-$c.new; cp -al $T/t1744/tree-$BASE $Q/tree-$c.new; rm -f $Q/tree-$c.new/COMMIT; mv $Q/tree-$c.new $Q/tree-$c; }" || { echo "stage $c: tree copy failed"; return 4; }
  [ -s $x/gone ] && { timeout 60 $S $BOX "cd $Q/tree-$c && xargs -r rm -f --" < $x/gone || return 4; }
  rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $x/tree/ $BOX:$Q/tree-$c/ || { echo "stage $c: files failed"; return 4; }
  ( cd $x/tree && find . -type f ! -name COMMIT | sed 's|^\./||' | sort | xargs sha256sum; cd $R && echo "$(git show $c:$PIPE | sha256sum | cut -c1-64)  $PIPE" ) > $x/want
  timeout 120 $S $BOX "cd $Q/tree-$c && sha256sum $(cut -c67- $x/want | tr '\n' ' ')" > $x/got 2>&1
  diff $x/got $x/want > /dev/null || { echo "stage $c: sha mismatch"; diff $x/got $x/want | head -n 6 | cut -c1-200; return 5; }
  echo "stage $c: $(grep -c . $x/want) files match git ($(grep -c -E '^[MA]' $x/status) sent, $(grep -c . $x/gone) removed); COMMIT $(timeout 25 $S $BOX "cut -c1-12 $Q/tree-$c/COMMIT; ls $Q/tree-$c | tr '\n' ' '" | tr '\n' ' ')"
}
tree b81e9c0ca24f || exit $?
tree 54bc1bd94258 || exit $?
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $V/first.jpg $V/last.jpg $V/prompt.txt $V/voiceA-ref.wav $V/voiceB-ref.wav $V/voiceA-2nd.wav $BOX:$Q/in/ || { echo "stage: inputs failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $P/t1749/job1749.sh $P/t1749/hdr1749.py $BOX:$Q/ || { echo "stage: scripts failed"; exit 4; }
C=$T/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
timeout 90 $S $BOX "sha256sum $Q/drive1749.py $T/t1744/tree-$BASE/$PIPE | cut -c1-16 | tr '\n' ' '; stat -c '%h links' $T/t1744/tree-$BASE/$PIPE; ls $Q/in | tr '\n' ' '; echo; nice -n 19 $T/venv/bin/python -I $Q/hdr1749.py $C $T/models/v1/v1t.safetensors > $Q/card.hdr.new 2>&1; mv $Q/card.hdr.new $Q/card.hdr; head -c 1200 $Q/card.hdr; [ -s $Q/card.sha256 ] || { setsid nohup bash -c 'nice -n 19 sha256sum $C > $Q/card.sha256.new && mv $Q/card.sha256.new $Q/card.sha256' < /dev/null > /dev/null 2>&1 & echo; echo hash started; }"
