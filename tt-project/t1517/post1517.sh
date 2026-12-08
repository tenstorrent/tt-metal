#!/bin/bash
# post1517.sh: the compare rows after the dump job (seconds of numpy on 1 thread at nice 19). Safe to run again.
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1517
REF=/home/smarton/fasth3/data/t1446/ref-yyz2-c28u02-s42; PY=/home/smarton/fasth3/data/t1124/venv-ref/bin/python
D=$(ls -d $R/out/flasho1517/fwd/*s42 2>/dev/null | head -1)
mkdir -p $R/rows; export OMP_NUM_THREADS=1
if [ -n "$D" ] && [ -f "$D/f05-va.npy" ]; then
  nice -n 19 $PY -I $P/t1517/cmp1517.py dev "$D" $REF $R/rows/dev-vs-ref.jsonl > $R/rows/dev-vs-ref.txt 2>&1; echo "dev rows rc=$? ($R/rows/dev-vs-ref.jsonl)"
else echo "no complete dump under $R/out/flasho1517/fwd"; D=; fi
for K in 0 1 2 3 4 5; do
  [ -f $R/bf16-f$K/forward0$K.pt ] || continue
  nice -n 19 $PY -I $P/t1517/cmp1517.py bf16 $R/bf16-f$K $REF $K $R/rows/bf16-f$K.jsonl $D > $R/rows/bf16-f$K.txt 2>&1; echo "bf16 forward $K rows rc=$? ($R/rows/bf16-f$K.jsonl)"
done
exit 0
