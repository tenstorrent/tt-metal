#!/bin/bash
# post1517h.sh: the rows after job 2 (label flasho1517h4all: arm O with every transformer compute config at HiFi4,
# approx mode off). One step at a time through fasth3-cpu; safe to run again.
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1517; O=$R/out/flasho1517h4all
REF=/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42; PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
CPU=$P/harness/bin/fasth3-cpu; C=flashO-ex4s-n107-f6-a-s42
D=$O/fwd/$C; mkdir -p $R/rows
grep -a "T1517 " $O/run.log 2>/dev/null | tail -4 | cut -c1-1500 > $R/rows/h4all-log.txt; cat $R/rows/h4all-log.txt
[ -f "$D/f05-va.npy" ] || { echo "no complete dump under $D"; exit 1; }
$CPU $PY -I $P/t1517/cmp1517.py dev "$D" $REF $R/rows/h4all-vs-ref.jsonl > $R/rows/h4all-vs-ref.txt 2>&1; echo "rows rc=$? $R/rows/h4all-vs-ref.txt"
$CPU $PY -I $P/t1517/ana1517.py "$D" $REF $R/bf16-f0 0 > $R/rows/h4all-v-where.txt 2>&1; echo "where rc=$? $R/rows/h4all-v-where.txt"
$CPU $PY -I $P/t1517/src1517.py "$D" $REF $R/bf16-f0/text-state.pt > $R/rows/h4all-sources.txt 2>&1; echo "sources rc=$? $R/rows/h4all-sources.txt"
if [ -f $O/frames/$C.yuv ]; then
  $CPU $PY -I $P/t1446/bgshift1446.py $R/rows/h4all-bgshift.json $REF/frames H=$O/frames/$C.yuv O141=$R/out/flasho1517/frames/$C.yuv > $R/rows/h4all-bgshift.txt 2>&1
  echo "sway rc=$? $R/rows/h4all-bgshift.json"
else echo "no yuv of the clip under $O/frames"; fi
exit 0
