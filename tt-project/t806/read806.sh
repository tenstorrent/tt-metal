#!/bin/bash
# t806: once the resubmitted profile run ended (chain806.sh): fetch it and print FF up's zone table (sum806.py) for
# the wake that judges it. Writes no hand-off. Safe to run twice.
#   read806.sh       exit 0 = the table is in $O/table-after.md; 1 = no table (the tail of the run's logs is printed)
R=/home/smarton/fasth3/tt-metal; O=/home/smarton/fasth3/data/t806; X=/home/smarton/fasth3/data/exabox; T=$R/tt-project/harness/bin/ttp
cd $R || exit 1
run=$(cat $O/run.txt 2>/dev/null); [ -n "$run" ] || { echo "[t806] no run recorded"; exit 1; }
$T lock --task 806 --timeout 900 exabox -- env FH_LOCKED=1 timeout 420 tt-project/exabox/submit.sh fetch "$run" > $O/fetch.log 2>&1
echo "[t806] fetch $run rc=$?"
grep -h "JOB\|RUN_RC\|exit" $X/$run/run.log 2>/dev/null | tail -n 8
if python3 tt-project/t806/sum806.py $X/$run > $O/table-after.md.tmp 2> $O/table.err; then
  mv $O/table-after.md.tmp $O/table-after.md; cat $O/table-after.md; exit 0
fi
echo "[t806] no table: $(tail -n 2 $O/table.err)"
for f in $X/$run/job-*.out; do [ -e "$f" ] && { echo "== $f"; grep -h "^\[t791\]\|T791_EXIT\|TT_THROW\|TT_FATAL\|error: " "$f" | cut -c1-300 | tail -n 12; }; done
exit 1
