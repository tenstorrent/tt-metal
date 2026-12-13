#!/bin/bash
# read1756.sh <man|woman>: picture and sound-quality rows of one picture's two labels, read on yyz2-d30u08's host CPUs
# (nice 19, box venv, python -I), then the background-stability pairs and the seed-44 sheets; rows and sheets come back.
# Run as: ttp detach --step none --idle-ok "cpu read on the lane host" t1756read-<pic> -- bash read1756.sh <pic>
PIC=${1:?man|woman}; P=/home/smarton/fasth3/tt-metal/tt-project; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756; D=/home/smarton/fasth3/data/voice-cardfile
if [ "$2" != --held ]; then exec ttp lock --cpu --timeout 900 $BOX -- bash $P/t1756/read1756.sh $PIC --held; fi
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
rsync -a --timeout=120 -e "$S" $P/t1756/read1756.py $BOX:$Q/ || { echo "read $PIC: script copy failed"; exit 1; }
$S $BOX "cd $Q/cwd && PY='nice -n 19 $T/venv/bin/python -I $Q/read1756.py' && TOOLS=$Q/tree-3dba04a274bc/models/tt_dit/tests/models/ltx/tools && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 && mkdir -p $Q/read &&
  for L in v1t card; do \$PY clips \$TOOLS $Q/out/$PIC-\$L $Q/in-$PIC/first.jpg $Q/in-$PIC/last.jpg $PIC $Q/read/pic-$PIC-\$L.jsonl $Q/read/stills-$PIC-\$L > $Q/read/pic-$PIC-\$L.log 2>&1 || echo \"clips $PIC-\$L failed: \$(tail -n 2 $Q/read/pic-$PIC-\$L.log | tr '\n' ' ')\"; done;
  \$PY sheet $Q/read/stills-$PIC-v1t $Q/read/stills-$PIC-card $Q/read/sheets-$PIC > $Q/read/sheet-$PIC.log 2>&1 || echo \"sheet $PIC failed\";
  \$PY bg \$TOOLS $Q/out/$PIC-v1t $Q/out/$PIC-card $Q/read/bg-$PIC.jsonl > $Q/read/bg-$PIC.log 2>&1 || echo \"bg $PIC failed: \$(tail -n 2 $Q/read/bg-$PIC.log | tr '\n' ' ')\";
  wc -l $Q/read/pic-$PIC-v1t.jsonl $Q/read/pic-$PIC-card.jsonl $Q/read/bg-$PIC.jsonl | tr '\n' ' '"
rc=$?
mkdir -p $D/read
rsync -a --timeout=120 -e "$S" --exclude 'stills-*' $BOX:$Q/read/ $D/read/ || { echo "read $PIC: bring-back failed"; exit 1; }
echo; echo "READ END $PIC rc=$rc $(date '+%H:%M:%S %Z')"
exit $rc
