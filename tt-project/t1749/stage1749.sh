#!/bin/bash
# stage1749.sh: stages task 1749's lane folder on yyz2-d30u08 (files only, no device): the driver (a byte copy
# of task 1744's), the ltx-rt tip tree b81e9c0ca24f as a hard-link copy of the staged f262f850d736 tree with the
# three files that differ sent as new files, the voice set, the job script; then starts the card file's re-hash
# and header compare at nice 19. Safe to run again.
set -uo pipefail
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1749
V=/home/smarton/fasth3/private/voice-ref/set; TIP=b81e9c0ca24f; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
X=$(mktemp -d /tmp/t1749-stage.XXXXXX); trap 'rm -rf $X' EXIT
FILES=$(git -C $R diff --name-only f262f850d736 $TIP); [ "$(echo "$FILES" | grep -c .)" = 3 ] || { echo "stage: not 3 files: $FILES"; exit 3; }
for f in $FILES; do mkdir -p $X/tree/$(dirname $f); git -C $R show $TIP:$f > $X/tree/$f || exit 3; done
git -C $R rev-parse $TIP > $X/tree/COMMIT
timeout 120 $S $BOX "set -e; mkdir -p $Q/in $Q/out $Q/cwd; [ -e $Q/tree-$TIP/COMMIT ] || { rm -rf $Q/tree-$TIP.new; cp -al $T/t1744/tree-f262f850d736 $Q/tree-$TIP.new; rm -f $Q/tree-$TIP.new/COMMIT; mv $Q/tree-$TIP.new $Q/tree-$TIP; }; cp $T/t1744/drive1744.py $Q/drive1749.py.new; mv $Q/drive1749.py.new $Q/drive1749.py" || { echo "stage: tree copy failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $X/tree/ $BOX:$Q/tree-$TIP/ || { echo "stage: tree files failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $V/first.jpg $V/last.jpg $V/prompt.txt $V/voiceA-ref.wav $V/voiceB-ref.wav $V/voiceA-2nd.wav $BOX:$Q/in/ || { echo "stage: inputs failed"; exit 4; }
rsync -a --timeout=120 -e "ssh -o BatchMode=yes" $P/t1749/job1749.sh $P/t1749/hdr1749.py $BOX:$Q/ || { echo "stage: scripts failed"; exit 4; }
( cd $R && for f in $FILES models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py; do echo "$(git show $TIP:$f | sha256sum | cut -c1-64)  $f"; done ) > $X/want
timeout 120 $S $BOX "cd $Q/tree-$TIP && sha256sum $(echo $FILES | tr '\n' ' ') models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py; cat COMMIT; sha256sum $Q/drive1749.py | cut -c1-16; stat -c '%h links %n' $T/t1744/tree-f262f850d736/models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py; sha256sum $T/t1744/tree-f262f850d736/models/tt_dit/models/transformers/minimax_h3/transformer_minimax_h3.py | cut -c1-16; ls $Q/in | tr '\n' ' '" > $X/got 2>&1
head -n 4 $X/got | diff - $X/want > /dev/null && echo "stage: the tip's files match git (4 of 4)" || { echo "stage: sha mismatch"; cat $X/got $X/want | cut -c1-200; exit 5; }
tail -n +5 $X/got | cut -c1-200
C=$T/models/card/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
timeout 60 $S $BOX "nice -n 19 $T/venv/bin/python -I $Q/hdr1749.py $C $T/models/v1/v1t.safetensors > $Q/card.hdr.new 2>&1; mv $Q/card.hdr.new $Q/card.hdr; head -c 900 $Q/card.hdr; [ -s $Q/card.sha256 ] || { setsid nohup bash -c 'nice -n 19 sha256sum $C > $Q/card.sha256.new && mv $Q/card.sha256.new $Q/card.sha256' < /dev/null > /dev/null 2>&1 & echo; echo hash started; }"
