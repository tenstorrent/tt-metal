#!/bin/bash
# probe1239.sh: the retry_when of task #1239's wait (read-only, seconds). 0 once the detached step go1239 (arm A's
# chain, then arm M's) has ended, whatever its outcome; 1 while it runs or waits on the blx04 broker or on disk room.
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
R=${T1239_RUNDIR:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/4522}; D=/home/smarton/fasth3/tt-metal/tt-project/t1239
STEP=${1:-go1239}
$T detach --check $R/$STEP.rc > /dev/null 2>&1; m=$?
if [ $m != 1 ]; then echo "t1239: the step $STEP ended (check rc $m): $(cat $D/go1239.done 2>/dev/null)"; exit 0; fi
echo "t1239: waiting on $STEP: $(tail -1 $D/c1239m.log 2>/dev/null || tail -1 $D/c1239a.log 2>/dev/null | cut -c1-160)"; exit 1
