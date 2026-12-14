#!/usr/bin/env bash
# t1913: on_pass_cmd of the wait on broker job 335 (the clip part of tag land1, sent 13:49 PST 12-14).
# Collects the rows (read only on the box) into land1.after-clip.txt and commits the changed records of this task.
set -u
cd /home/smarton/fasth3/tt-metal || exit 2
D=tt-project/t1913
RUN=tt-project/state/runs/7509
O=/mnt/raid/smarton/fasth3-d30u08/t1913/out/land1
{
echo "== after-clip $(TZ=America/Los_Angeles date '+%F %T PST')"
echo "job3 rc: $(cat $RUN/t1913-job3.rc 2>/dev/null)"
cat $D/broker/land1.rec 2>/dev/null
echo "-- collect"
timeout 120 $D/collect-land1.sh 2>&1 | tail -n 25 | cut -c1-400
echo "-- clip rows"
cut -c1-600 $D/land1.clip-rows.jsonl 2>/dev/null | tail -n 12
echo "-- detached job log, last 25 lines"
tail -n 25 $RUN/t1913-job3.log 2>/dev/null | cut -c1-300
echo "-- newest run log on the box: first error line, then the last 20 lines"
timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 yyz2-d30u08 "f=\$(ls -t $O/run-*.log | head -1); echo \$f; grep -n -m1 -E 'error|Error|FAILED|Traceback|refus' \$f | cut -c1-300; tail -n 20 \$f | cut -c1-300; echo; echo rc-file: \$(cat /mnt/raid/smarton/fasth3-d30u08/t1913/rc/land1 2>/dev/null)" 2>&1
echo "-- box hours"
tt-project/harness/bin/fasth3-box-hours report 2>/dev/null | grep 1913 | tail -n 4 | cut -c1-200
} > $D/land1.after-clip.txt 2>&1
paths=$(git status --porcelain -- $D | awk '{print $2}')
[ -z "$paths" ] || tt-project/harness/bin/tp-commit "tt-project: t1913 records after job 335 (the clip)" $paths >> $RUN/t1913-after-clip.log 2>&1
exit 0
