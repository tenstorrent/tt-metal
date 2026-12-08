#!/bin/bash
# post1517r.sh: the rows after job 3 (label flasho1517refp: arm O as job 141, with the prompt rows of the float32
# reference put on the device in place of the device encode's). One step at a time through fasth3-cpu; safe to run again.
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1517; O=$R/out/flasho1517refp
REF=/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42; PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CPU=$P/harness/bin/fasth3-cpu; C=flashO-ex4s-n107-f6-a-s42
D=$O/fwd/$C; mkdir -p $R/rows
grep -a "T1517 " $O/run.log 2>/dev/null | tail -8 | cut -c1-1500 > $R/rows/refp-log.txt; cat $R/rows/refp-log.txt
[ -f "$D/f05-va.npy" ] || { echo "no complete dump under $D"; exit 1; }
$CPU $PY -I $P/t1517/cmp1517.py dev "$D" $REF $R/rows/refp-vs-ref.jsonl > $R/rows/refp-vs-ref.txt 2>&1; echo "rows rc=$? $R/rows/refp-vs-ref.txt"
$CPU $PY -I $P/t1517/ana1517.py "$D" $REF $R/bf16-f0 0 > $R/rows/refp-v-where.txt 2>&1; echo "where rc=$? $R/rows/refp-v-where.txt"
$CPU $PY -I $P/t1517/src1517.py "$D" $REF $R/bf16-f0/text-state.pt > $R/rows/refp-sources.txt 2>&1; echo "sources rc=$? $R/rows/refp-sources.txt"
$CPU $PY -I $P/t1517/src1517c.py $R/bf16-f0/text-state.pt "$D/f00-p.npy" > $R/rows/refp-prompt-runs.txt 2>&1; echo "prompt rows rc=$? $R/rows/refp-prompt-runs.txt"
if [ -f $O/frames/$C.yuv ]; then
  $CPU $PY -I $P/t1446/bgshift1446.py $R/rows/refp-bgshift.json $REF/frames R=$O/frames/$C.yuv O141=$R/out/flasho1517/frames/$C.yuv > $R/rows/refp-bgshift.txt 2>&1
  echo "sway rc=$? $R/rows/refp-bgshift.json"
else echo "no yuv of the clip under $O/frames"; fi
exit 0
