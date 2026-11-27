#!/bin/bash
# t806: retry_when of the FF up zone profile run. Read-only.
#   wait806.sh <run folder of the detached submit>
# Exit 0 = the wait is over (the exabox run ended, or the submit ended without a run), 1 = not yet, 255 = exabox alias down.
D=${1:?run folder of the detached submit}
cd /home/smarton/fasth3/tt-metal || exit 1
run=$(sed -n 's/^run=//p' "$D/t806-submit.log" 2>/dev/null | tail -1)
if [ -z "$run" ]; then
  if [ -f "$D/t806-submit.rc" ]; then echo "t806: the submit ended without a run (rc $(cat "$D/t806-submit.rc")): wake"; exit 0; fi
  echo "t806: the submit still waits (exabox lock or tree sync)"; exit 1
fi
tt-project/exabox/submit.sh status "$run" > /dev/null 2>&1; rc=$?
echo "t806: exabox run $run status rc=$rc (0 ended, 1 running, 255 alias down)"
exit $rc
