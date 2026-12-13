#!/bin/bash
# spk1756.sh <man|woman>: speaker similarity (ECAPA cosine) and WER of one picture's two labels with task 1735's
# measure, on yyz2-c31u02 at nice 19 (never on blx04); rows come back as $D/out/<label>/measures.jsonl.
# Run as: ttp detach --step none --idle-ok "cpu measure on yyz2-c31u02" t1756spk-<pic> -- bash spk1756.sh <pic>
PIC=${1:?man|woman}; H=yyz2-c31u02; R=/mnt/raid/smarton/fasth3-t1735; R6=/mnt/raid/smarton/fasth3-t1756
D=/home/smarton/fasth3/data/voice-cardfile; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
rc=0
for L in $PIC-v1t $PIC-card; do
  [ -d $D/out/$L/wav ] || { echo "$L: no sound here"; rc=1; continue; }
  $S $H "mkdir -p $R6/clips/$L/wav $R6/work" || exit 1
  rsync -a --timeout=120 -e "$S" $D/out/$L/wav/ $H:$R6/clips/$L/wav/ || exit 1
  $S $H "cd $R6/work && export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 && flock -n $R6/work/measure-$L.lock nice -n 19 $R/venv/bin/python -I $R/scripts/measure1735.py clips $R/set $R/dl-ecapa $R/dl-whisper $R6/work $R6/clips/$L $R6/work/measures-$L.jsonl >> $R6/work/measure-$L.log 2>&1" || { echo "$L: measure failed: $($S $H "tail -n 2 $R6/work/measure-$L.log" | tr '\n' ' ' | cut -c1-300)"; rc=1; }
  rsync -a --timeout=120 -e "$S" $H:$R6/work/measures-$L.jsonl $D/out/$L/measures.jsonl || rc=1
done
echo "SPK END $PIC rc=$rc $(date '+%H:%M:%S %Z') $(wc -l $D/out/$PIC-v1t/measures.jsonl $D/out/$PIC-card/measures.jsonl 2>/dev/null | tr '\n' ' ')"
exit $rc
