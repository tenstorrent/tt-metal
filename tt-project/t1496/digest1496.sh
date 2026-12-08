#!/bin/bash
# Task 1496 / 1501: short digest of one finished block (CPU only, seconds to minutes; touches no device).
#   bash tt-project/t1496/digest1496.sh <label> [reducer options, e.g. --first]
# Prints the job's exit code, the last progress rows, the sizes of its files, the T1496 row count and the head of
# the reducer's tables (the whole text goes to out/<label>/reduce.<job>.txt).
R=/home/smarton/fasth3/tt-metal
T=$R/tt-project/t1496
L=${1:?label}; shift
O=/home/smarton/fasth3/data/t1496/out/$L
echo "== chain files: $(ls $T | grep -E '\.(done|ran|state|refused)$' | tr '\n' ' ')"
for f in $T/*.done; do [ -e "$f" ] && echo "$(basename $f): $(head -c 200 $f | tr '\n' ' ')"; done
echo "== $O"; ls -la --time-style=+%H:%M $O 2>&1 | awk '{print $5, $6, $7}' | tr '\n' ';' | cut -c1-600; echo
echo "== progress (last 6 rows)"; tail -6 $O/progress.jsonl 2>/dev/null | cut -c1-330
echo "== run.log: first error line, then the last 8 lines"
grep -m1 -nE 'error|Error|FAILED|Traceback|refus|TIMEOUT|timed out' $O/run.log 2>/dev/null | cut -c1-300
tail -8 $O/run.log 2>/dev/null | cut -c1-300
Z=$(ls $O/zones.*.csv 2>/dev/null | tail -1)
[ -z "$Z" ] && { echo "== no zone CSV in $O"; exit 3; }
J=$(basename $Z | cut -d. -f2)
echo "== $Z: $(wc -l < $Z) lines, T1496A rows $(grep -c 'T1496A' $Z), host load $(cut -d' ' -f1-3 /proc/loadavg)"
$R/tt-project/harness/bin/fasth3-cpu $R/python_env/bin/python -I $T/reduce1496.py $O $J "$@" > $O/reduce.$J.stdout 2>&1
echo "== reducer rc $? (whole text: $O/reduce.$J.txt)"; cut -c1-400 $O/reduce.$J.stdout | head -${DIGEST_LINES:-70}
