#!/bin/bash
# t1913: fetch the rows of tag land1 from yyz2-d30u08 (read only on the box) and print a short verdict.
# Usage (cwd = project root): tt-project/t1913/collect-land1.sh
set -u
BOX=yyz2-d30u08; O=/mnt/raid/smarton/fasth3-d30u08/t1913/out/land1; D=tt-project/t1913
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "ls $O | tr '\n' ' '; echo; cat /mnt/raid/smarton/fasth3-d30u08/t1913/rc/land1 2>/dev/null; echo; ls $O/clip 2>/dev/null | tr '\n' ' '; echo" || exit 1
timeout 60 nice -n 19 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $BOX:$O/loc.jsonl $D/land1.loc.jsonl || exit 1
timeout 60 nice -n 19 rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=12" $BOX:$O/clip/rows.jsonl $D/land1.clip-rows.jsonl 2>/dev/null || echo "no clip rows"
# verdict: the compare lines (AB, OWN, SAVED) of this job against job 317's (tt-project/t1909/proj1.loc.jsonl), by task 1909's reader.
# The "before" lines are unequal by design (the old 1D program at 60800 / 60801 samples); every "after" line must read equal.
python3 tt-project/t1909/rows1909.py $D/land1.loc.jsonl | grep -E "^(AB|OWN|SAVED)" > $D/land1.compare.txt
python3 tt-project/t1909/rows1909.py tt-project/t1909/proj1.loc.jsonl | grep -E "^(AB|OWN|SAVED)" > $D/job317.compare.txt
echo "case_done $(grep -c '"kind": "case_done"' $D/land1.loc.jsonl)  compare lines $(wc -l < $D/land1.compare.txt) of $(wc -l < $D/job317.compare.txt)"
if cmp -s $D/land1.compare.txt $D/job317.compare.txt; then echo "COMPARE identical to job 317"; else echo "COMPARE differs:"; diff $D/land1.compare.txt $D/job317.compare.txt | head -12 | cut -c1-220; fi
echo "after-lines not equal: $(grep -E ' after ' $D/land1.compare.txt | grep -vc ': equal$')"
grep -E '"skipped"|"kind": "prov_end"' $D/land1.loc.jsonl | cut -c1-260
