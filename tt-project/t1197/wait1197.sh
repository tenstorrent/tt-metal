#!/bin/bash
# wait1197.sh <deadline epoch>   (read only, model-free: task #1197's retry_when, run from the project root)
# Exit 0 (wake the task) when the looks of both rows are made or skipped (t1123/chains/look-v1nm025{lx,hf}.rc), when
# one is there for 40 minutes without the other, when every detached job of the two rows ended, or at the deadline.
# Exit 1 while none holds. One line names the wait.
P=/home/smarton/fasth3/tt-metal/tt-project; C=$P/t1123/chains; R=$P/state/runs
dl=${1:?deadline epoch}; now=$(date +%s)
lx=$C/look-v1nm025lx.rc; hf=$C/look-v1nm025hf.rc
st() { [ -e "$1" ] && echo "$(head -c 60 "$1" | tr -d '\n')" || echo none; }
line="look lx: $(st $lx), look hf: $(st $hf), rows: lx $(cat $C/v1nm025lx.done 2> /dev/null || echo running), hf $(cat $C/v1nm025hf.done 2> /dev/null || echo running)"
[ ! -e $lx ] || [ ! -e $hf ] || { echo "task 1197: both looks are there ($line)"; exit 0; }
for f in $lx $hf; do
  [ ! -e $f ] || [ $((now - $(stat -c %Y $f))) -lt 2400 ] || { echo "task 1197: one look is 40 minutes old without the other ($line)"; exit 0; }
done
if [ -e $R/4389/chain1197lx.rc ] && [ -e $R/4389/look1197lx.rc ] && [ -e $R/4380/seq1197.rc ] && [ -e $R/4380/look1197.rc ]; then
  echo "task 1197: every detached job of the two rows ended ($line)"; exit 0; fi
[ $now -lt $dl ] || { echo "task 1197: the deadline passed ($line)"; exit 0; }
echo "task 1197 waits on blx04's broker: $line"
exit 1
