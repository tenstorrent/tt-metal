#!/bin/bash
# t1658 probes: read-only, model-free, under a minute. Exit 0 = the wait is over, 1 = not yet (also when ssh fails).
#   wait1658.sh f201    f201's staged body is the ported one already, or f201's gate says GO (pass1658.sh f201 then restages)
#   wait1658.sh lanes   on yyz2-c21u08 and on yyz2-d30u08 a job that ran files with the stop path has ended
#   wait1658.sh lane <alias> <folder>   prints that lane's first such log: "<tag> gate=N body=N passed=N"
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
LANES="yyz2-c21u08:/mnt/raid/smarton/fasth3-c21u08 yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08"
lane() {  # the oldest ended flash.log with the gate line
  timeout 25 $SSH $1 "cd $2/jobs 2> /dev/null || exit 1; for f in \$(ls -tr */flash.log 2> /dev/null | xargs -r grep -l 'T1205 gate: no stop' 2> /dev/null); do
    grep -qE '^=+ .*[0-9]+ (passed|failed|error|skipped)' \$f || continue
    echo \"\${f%/flash.log} gate=\$(grep -c 'T1205 gate: no stop, the device opens next' \$f) body=\$(grep -c 'T1205 body ends: the fixture closes the device' \$f) passed=\$(grep -cE '^=+ 1 passed' \$f)\"; exit 0; done; exit 1" < /dev/null 2> /dev/null
}
case ${1:?f201, lanes or lane} in
  f201) new=$(sha256sum < $P/t1597/job1597.sh | cut -c1-64)
    cur=$(timeout 25 $SSH f201 "sha256sum < /home/smarton/fasth3-f201/bin/job1597.sh" < /dev/null 2> /dev/null | cut -c1-64)
    [ -n "$cur" ] && [ "$cur" = "$new" ] && { echo "f201: the staged body is the ported one"; exit 0; }
    g=$(timeout 30 bash $P/t1597/gate1597.sh check 2>&1 | tail -n 1); case $g in GO*) echo "f201: its gate says GO"; exit 0 ;; esac
    echo "f201: waiting for its gate (another owner holds the box or its broker is busy)" ;;
  lane) lane $2 $3; exit $? ;;
  lanes) k=0; for hf in $LANES; do lane ${hf%%:*} ${hf#*:} > /dev/null && k=$((k + 1)); done
    [ $k = 2 ] && { echo "lanes: both have an ended job with the T1205 gate line"; exit 0; }
    echo "lanes: waiting for an ended job with the T1205 gate line on yyz2-c21u08 and yyz2-d30u08" ;;
esac
false || exit 1
