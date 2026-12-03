#!/bin/bash
# wait1197.sh <deadline epoch> [lx|hf ...]   (read only, model-free: task #1197's retry_when, run from the project root)
# Exit 0 (wake the task) when the look of every row named (default: lx hf) is made or skipped
# (t1123/chains/look-v1nm025<row>.rc), when neither detached job of run 4512 runs any more by `ttp detach --check`
# (ended, failed or gone, e.g. after a reboot: a dead driver never reads as running), or at the deadline.
# Exit 1 while none holds. One line names the wait.
P=/home/smarton/fasth3/tt-metal/tt-project; C=$P/t1123/chains; R=$P/state/runs/4512
dl=${1:?deadline epoch}; shift; rows=${*:-lx hf}; now=$(date +%s)
st() { [ -e "$1" ] && echo "$(head -c 60 "$1" | tr -d '\n')" || echo none; }
line="look lx: $(st $C/look-v1nm025lx.rc), look hf: $(st $C/look-v1nm025hf.rc), rows: lx $(cat $C/v1nm025lx.done 2> /dev/null || echo running), hf $(cat $C/v1nm025hf.done 2> /dev/null || echo running)"
all=1; for r in $rows; do [ -e $C/look-v1nm025$r.rc ] || all=0; done
[ $all = 0 ] || { echo "task 1197: the look of row(s) $rows is there ($line)"; exit 0; }
live=0
for j in seq1197d look1197d; do
  ttp detach --check $R/$j.rc > /dev/null 2>&1; [ $? != 1 ] || live=1
done
[ $live = 1 ] || { echo "task 1197: neither detached job of the two rows runs any more ($line)"; exit 0; }
[ $now -lt $dl ] || { echo "task 1197: the deadline passed ($line)"; exit 0; }
echo "task 1197 waits on blx04's broker for row(s) $rows: $line"
exit 1
