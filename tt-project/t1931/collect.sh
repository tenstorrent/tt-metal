#!/bin/bash
# t1931 collect.sh: once the route to yyz2-d30u08 answers, read broker job 494 (tag two) into the task folder:
# the job's code (send.sh collect, which books the box-hours row), the job log's tail, the compare of the arms and
# rows.jsonl. Run by the wake itself (`bash tt-project/t1931/collect.sh`), not as an on_pass_cmd (it writes no hand-off); safe
# to run twice (collect runs only while broker/two.job is there). Reads only; sends no job. Always exits 3.
R=/home/smarton/fasth3/tt-metal; Q=$R/tt-project/t1931; H=$R/tt-project/harness
T=/mnt/raid/smarton/fasth3-d30u08; O=$T/t1931/out/two; PY=$T/venv/bin/python; C=$T/t1931/bin/cmp1931.py
cd $R || exit 3
out=$Q/collect-two.txt
{
  echo "=== collect $(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')"
  if [ -e $Q/broker/two.job ]; then
    timeout 120 $H/templates/broker-box/send.sh collect yyz2-d30u08 1931 two "t1931 job two: 2+2 voice clip, split off, on, off again"
    echo "collect rc $?"
  else echo "collect: done before: $(head -n 1 $Q/broker/two.rec 2> /dev/null)"; fi
  timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cd $O 2> /dev/null || { echo NO_OUT_DIR; exit 0; }
    echo '--- rc file'; cat $T/t1931/rc/two 2> /dev/null
    echo '--- ls'; ls | grep -v '^t-' | head -n 40
    echo '--- job.log, last 70 lines'; tail -n 70 job.log | cut -c1-300
    for p in 'off on' 'off off2' 'on off2'; do echo \"--- cmp \$p\"; nice -n 19 $PY $C $O \$p 2>&1 | cut -c1-420 | tail -n 70; done
    echo '--- end'"
  echo "ssh rc $?"
} >> $out 2>&1
timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "cat $O/rows.jsonl" > $Q/rows-two.jsonl.new 2> /dev/null
if [ -s $Q/rows-two.jsonl.new ]; then mv $Q/rows-two.jsonl.new $Q/rows-two.jsonl; else rm -f $Q/rows-two.jsonl.new; fi
P=; for f in collect-two.txt rows-two.jsonl broker/two.rec broker/two.job broker/two.job.last broker/two.probe broker/two.occ; do
  if [ -e $Q/$f ] || git -C $R ls-files --error-unmatch -- tt-project/t1931/$f > /dev/null 2>&1; then P="$P tt-project/t1931/$f"; fi
done
$H/bin/tp-commit "tt-project: t1931 collect of job two (model-free, after the route came back)" $P > /dev/null 2>&1
tail -n 45 $out | cut -c1-300
exit 3
