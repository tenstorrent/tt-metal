#!/bin/bash
# after342.sh: the mechanical steps once blx04 job 342 (label lx.e, head 10709937cb22) has ended: its table with the
# per-clip proof lines of rule (B2), the weight cache misses of its set-up, its clips and pairs (CPU only).
# Writes /home/smarton/fasth3/data/t1189/tmp/after342.txt; safe to run twice.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1189
S=/home/smarton/fasth3/private/lightx2v-text-fwd1/settle; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
cd $R/tmp || exit 1
{
  echo "after342.sh $(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M PST')"
  cat $P/t1189/joba2.results 2>/dev/null || echo "no joba2.results"
  if [ -s $R/out/lx.e/errs.jsonl ]; then
    $PY -I $P/t1189/table1189.py $R/out/lx.e
    echo "weight cache misses in setup.jsonl: $(grep -c 'weight cache miss' $R/out/lx.e/setup.jsonl 2>/dev/null)"
    $P/harness/bin/fasth3-cpu $PY -I $P/t1189/pairs1189.py $S $R/out/lx.e
  else
    echo "no errs.jsonl under lx.e"
  fi
  L=$(ls -t /var/log/tt-device-broker/*_342.log 2>/dev/null | head -1)
  if [ -n "$L" ]; then
    echo "broker log $L, first error line:"; grep -anE 'error|Error|FAILED|Traceback|refus' "$L" | head -1 | cut -c1-300
    echo "last 20 lines:"; tail -20 "$L" | cut -c1-300
  fi
} > after342.txt.tmp 2>&1
mv after342.txt.tmp after342.txt
