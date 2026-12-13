#!/bin/bash
# boxluma1760.sh <label> ...: the luma fit against the start picture (read1760.py luma) for the clips of each label
# under $T/t1756/out on yyz2-d30u08, on the box's host CPUs at nice 19 under the box's shared lock (CPU-only), rows
# back to $D/read/luma-<label>.jsonl. A label is <man|woman|pier>-<arm>; its picture is the part before the first '-'.
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=/home/smarton/fasth3/data/voice-cardfile; BOX=yyz2-d30u08
T=/mnt/raid/smarton/fasth3-d30u08; Q=$T/t1756; S="ssh -o BatchMode=yes -o ConnectTimeout=12"
if [ "${1:-}" != --held ]; then exec ttp lock --cpu --timeout 900 $BOX -- $P/t1760/boxluma1760.sh --held "$@"; fi
shift; mkdir -p $D/read; R=0
for L in "$@"; do
  case $L in *[!A-Za-z0-9_-]*) echo "label chars: $L"; exit 2 ;; esac
  PIC=${L%%-*}
  timeout 280 $S $BOX "mkdir -p $Q/read && cd $Q/read && nice -n 19 $T/venv/bin/python -I $Q/read1760.py luma $Q/tree-3dba04a274bc/models/tt_dit/tests/models/ltx/tools $Q/out/$L $Q/in-$PIC/first.jpg $PIC $Q/read/luma-$L.jsonl > $Q/read/luma-$L.log 2>&1; echo rc \$?; tail -n 2 $Q/read/luma-$L.log | cut -c1-200" 2>&1 | tail -n 3
  timeout 40 $S $BOX "cat $Q/read/luma-$L.jsonl" > $D/read/luma-$L.jsonl.new 2> /dev/null && mv $D/read/luma-$L.jsonl.new $D/read/luma-$L.jsonl || R=1
  echo "$L: $(grep -c . $D/read/luma-$L.jsonl 2> /dev/null) rows"
done
exit $R
