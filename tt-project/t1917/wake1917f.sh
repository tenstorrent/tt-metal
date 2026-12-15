#!/bin/bash
# wake1917f.sh (run 7674): the wait of task 1917 for Quad's free note on yyz2-c31u02, which only the coordinator can
# pass on (it wakes the task with a spec update). This probe starts nothing and connects to nothing: it only ends the
# wait at 13:30 PST 12-15, when the task owes a ROWS note with a new time if the box is still not free.
if [ "$(date +%s)" -ge 1797370200 ]; then echo "t1917: 13:30 PST 12-15 is over: wake to post the new time or restart"; exit 0; fi
echo "t1917: waiting for the coordinator to pass on Quad's free note for yyz2-c31u02 (wake at 13:30 PST 12-15 at the latest)"; exit 1
