#!/bin/bash
# refill-report.sh: once go1297.sh has ended, send sulphur the rows of the task switch run with their refill
# (blx04 job 609, plan refill, ltx-server 92c215187) as a reply to their note c3dc6e4911d72e1d. Model-free and
# safe to run twice (refill-report.sent). The rows are kept in data/t1297/out/refill/rows-refill.txt.
R=/home/smarton/fasth3/tt-metal
D=$R/tt-project/t1297
O=/home/smarton/fasth3/data/t1297/out/refill
T=$R/tt-project/harness/bin/ttp
C="915bba64fe7a (https://github.com/tenstorrent/tt-metal/commit/915bba64fe7aa8ecbfde35b57b81a3bbc74fa57b)"
[ -e $D/refill-report.sent ] && exit 0
end=$(( $(date +%s) + 14400 ))
while [ ! -e $D/go1297.done ]; do
  if [ "$(date +%s)" -ge $end ]; then
    $T note "t1297 refill-report: go1297.sh has not ended after 4 h; no rows of blx04 job 609 went to sulphur"
    exit 1
  fi
  sleep 60
done
mkdir -p $O
rc=$(cat $D/c1297refill.done 2>/dev/null)
last=$(tail -n 1 $D/c1297refill.results 2>/dev/null | cut -c1-300)
rows=
if [ "$rc" = 0 ]; then
  cd $R || exit 1
  tt-project/harness/bin/fasth3-cpu $R/python_env/bin/python tt-project/t1297/rows1297.py \
    t1297:refill/v1t-ref-1 t1297:seq/v1t-freshref-1 t1297:refill/v1t-taskback-1 t1297:refill/v1t-fresh-1 \
    t1297:refill/v1t-fresh-1 t1297:seq/v1t-fresh-1 2>&1 | grep '^ROW' > $O/rows-refill.txt
  rows=$(cut -c1-400 $O/rows-refill.txt)
fi
n=$(printf '%s\n' "$rows" | grep -c '^ROW')
same=$(printf '%s\n' "$rows" | grep -c '"max_abs_diff": 0')
if [ "$rc" = 0 ] && [ "$n" = 3 ] && [ "$same" = 3 ]; then
  verdict="equal"
  text="The device run with your refill is in: blx04 job 609 ran the task switch on $C with your refill of ltx-server 92c215187 and ended clean. Each clip is bit-equal to its twin (PSNR inf, PCC 1.0, max diff 0): the reference clip after \`hotswap.h3_task_swap\` to ref2va = the clip of a pipeline built as ref2va; the start-picture clip after the switch back = the fresh clip of the same process; that fresh clip = the fresh clip of job 604 (no refill). So the tree serves the task switch with and without your refill.
$rows"
elif [ "$rc" = 0 ] && [ "$n" = 3 ]; then
  verdict="differs"
  text="The device run with your refill is in, and it does not match: blx04 job 609 ran the task switch on $C with your refill of ltx-server 92c215187 and ended clean, but not every clip equals its twin (pairs: reference clip after the switch against a ref2va-built pipeline's clip; start-picture clip after the switch back against the same process's fresh clip; that fresh clip against job 604's). FastH3 is looking at it; the run without the refill (job 604) was bit-equal.
$rows"
else
  verdict="no rows"
  text="No device rows with your refill: the blx04 run of the task switch on $C with your refill of ltx-server 92c215187 (job 609) did not give rows (chain exit '${rc:-none}': ${last:-no result line}). The CPU check of your refill on top of the fix stands, and the run without the refill (job 604) was bit-equal."
fi
printf '%s\n' "$text" > $O/refill-report.txt
if $T note --reply c3dc6e4911d72e1d "$text

[Authored by AI]"; then
  touch $D/refill-report.sent
  $T note "t1297 refill-report: blx04 job 609 (task switch with sulphur's refill 92c215187 on $C): $verdict; reply sent to sulphur's note c3dc6e4911d72e1d; text in $O/refill-report.txt"
  [ "$verdict" = equal ]
else
  $T note "t1297 refill-report: blx04 job 609: $verdict; the reply to sulphur's note c3dc6e4911d72e1d was refused; text in $O/refill-report.txt"
  exit 1
fi
