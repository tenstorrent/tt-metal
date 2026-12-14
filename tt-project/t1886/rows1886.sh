#!/bin/bash
# rows1886.sh (task 1886): the before / after rows of one cell, once both sides are rendered on yyz2-d30u08.
# CPU only, no device. Use (from blx04):  bash tt-project/t1886/rows1886.sh <ref|fl|lx|eros>
#   1 box    rows1886.py box on the box's CPUs (ttp lock --cpu, nice 19, 8 threads, < 4 min a call, repeated while pairs are
#            left): picture PSNR / luma, sound stats, seconds / sequence / trace rows -> $T/t1886/rows/<name>/
#   2 pull   that folder (JSON + 16 kHz sound, a few MB) -> /home/smarton/fasth3/data/t1886/<name>/
#   3 ecapa  voice likeness on blx04 under fasth3-cpu IF $ECAPA_PY (python with torch + speechbrain) and $ECAPA_DIR
#            (the spkrec-ecapa-voxceleb files) exist; else a STUB that marks the column as not computed
#   4 table  prints the rows, writes /home/smarton/fasth3/data/t1886/rows-<name>.json
# Sides: $T/t1886/out/before/<cell> and $T/t1886/out/after/<cell> (results.jsonl in it, or one folder per arm one level
# down), each with its `done` file. Env: BEFORE= AFTER= (other side folders on the box), FIRST= LAST= VOICE= (the job's
# pictures and reference voice on the box; "-" = none; rows that name their own win), NAME= (label of the rows, default
# the cell), FORCE=1 (do not ask for `done`), STEPS=box,pull,ecapa,table.
set -u
CELL=${1:?cell: ref fl lx eros}
C=/home/smarton/fasth3/tt-metal/tt-project/t1886; TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
CPU=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu
BOX=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1886/rows; D=/home/smarton/fasth3/data/t1886
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
case $CELL in
  ref)  I=/mnt/raid/smarton/fasth3-t1793/in/voice; F=$I/first.png; L=$I/last.png; V=$I/voice.wav ;;  # job1842.sh's T1809_IN
  fl)   I=$T/t1870/in/hedgehog; F=$I/first.png; L=$I/last.png; V=$I/voice.wav ;;
  lx)   I=$T/t1749/in; F=$I/first.jpg; L=$I/last.jpg; V=- ;;  # the voice of each clip is in its row (ref_audio_file)
  eros) F=-; L=-; V=- ;;                                       # the row names its pictures and its voice
  *) echo "rows1886: cell is one of ref fl lx eros"; exit 2 ;;
esac
NAME=${NAME:-$CELL}; BEFORE=${BEFORE:-$T/t1886/out/before/$CELL}; AFTER=${AFTER:-$T/t1886/out/after/$CELL}
F=${FIRST:-$F}; L=${LAST:-$L}; V=${VOICE:-$V}; STEPS=,${STEPS:-box,pull,ecapa,table},
ECAPA_PY=${ECAPA_PY:-$D/ecapa/venv/bin/python}; ECAPA_DIR=${ECAPA_DIR:-$D/ecapa/dl-ecapa}
say() { echo "rows1886 $(TZ=America/Los_Angeles date '+%H:%M:%S') PST: $*"; }
mkdir -p $D/$NAME
if [[ $STEPS == *,box,* ]]; then
  [ "$($SSH $BOX hostname -s 2> /dev/null)" = bh-glx-803-d30u08 ] || { say "the box did not answer"; exit 75; }
  if [ "${FORCE:-}" != 1 ]; then
    for S in $BEFORE $AFTER; do
      $SSH $BOX "ls $S/done $S/*/done 2> /dev/null | grep -q ." || { say "no done file under $S: that side is not finished (FORCE=1 to measure anyway)"; exit 3; }
    done
  fi
  $SSH $BOX "mkdir -p $Q/bin $Q/home $Q/$NAME" || exit 75
  timeout 900 $TTP copy -- rsync -a --partial --timeout=120 -e "$SSH" $C/rows1886.py $BOX:$Q/bin/ || { say "copy to the box failed"; exit 75; }
  for n in 1 2 3 4 5 6 7 8; do
    $TTP lock --cpu $BOX -- $SSH $BOX "cd $Q && env -i PATH=$T/venv/bin:/usr/bin:/bin HOME=$Q/home LANG=C.UTF-8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
      nice -n 19 timeout 230 $T/venv/bin/python -I -u $Q/bin/rows1886.py box $CELL $BEFORE $AFTER $Q/$NAME $F $L $V 190" 2>&1 | cut -c1-400
    rc=${PIPESTATUS[0]}
    [ $rc = 4 ] || break
  done
  [ $rc = 0 ] || { say "box step rc $rc"; exit $rc; }
fi
if [[ $STEPS == *,pull,* ]]; then
  timeout 900 $TTP copy -- rsync -a --partial --timeout=120 -e "$SSH" --delete --exclude=ecapa.json --exclude=ecapa-run $BOX:$Q/$NAME/ $D/$NAME/ || { say "pull failed"; exit 75; }
fi
if [[ $STEPS == *,ecapa,* ]]; then
  if [ -x $ECAPA_PY ] && [ -s $ECAPA_DIR/hyperparams.yaml ] && [ -s $ECAPA_DIR/embedding_model.ckpt ]; then
    HF_HUB_OFFLINE=1 FASTH3_CPU_THREADS=4 $CPU $ECAPA_PY -I $C/rows1886.py ecapa $D/$NAME $ECAPA_DIR 2>&1 | grep -v "^ecapa before\|^ecapa after" | tail -n 4
    [ ${PIPESTATUS[0]} = 0 ] || { say "ecapa step failed"; exit 1; }
  else
    python3 -I $C/rows1886.py ecapa-stub $D/$NAME "no python with speechbrain at $ECAPA_PY or no model files in $ECAPA_DIR on blx04"
  fi
fi
if [[ $STEPS == *,table,* ]]; then
  python3 -I $C/rows1886.py table $CELL $D/$NAME $D/rows-$NAME.json || exit 1
fi
