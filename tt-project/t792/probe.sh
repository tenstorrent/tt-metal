#!/bin/bash
# t792 wake probe (read-only, model-free): exit 0 once the exabox run ended and the blx04 chain s3 is done, held by
# sulphur's hold, or past the cap; 1 while waiting. Prints one line naming the wait.
P=/home/smarton/fasth3/tt-metal/tt-project
RUN=$(cat $P/t792/exabox.run 2>/dev/null)
if [ -z "$RUN" ]; then
  [ -e $P/state/runs/3030/sub792d.rc ] && { echo "exabox submit driver ended without a run (rc $(cat $P/state/runs/3030/sub792d.rc))"; exit 0; }
  echo "waiting: exabox submit retries while another job of ours uses tree t764tip"; exit 1
fi
timeout 45 $P/exabox/submit.sh status $RUN > /dev/null 2>&1; rc=$?
[ $rc = 0 ] || { echo "waiting: exabox run $RUN (status rc $rc)"; exit 1; }
[ -e $P/t792/s3.done ] && { echo "exabox run $RUN and the blx04 chain s3 ended"; exit 0; }
[ -e /home/smarton/sulphur/ltx-server/tt-project/state/holds/blx04.test-hold ] && { echo "exabox run $RUN ended; blx04 chain s3 waits on sulphur's hold"; exit 0; }
[ "$(date +%s)" -ge ${T792_CAP:-1795795200} ] && { echo "exabox run $RUN ended; blx04 chain s3 past its cap"; exit 0; }
echo "waiting: blx04 chain s3 (exabox run $RUN ended)"; exit 1
