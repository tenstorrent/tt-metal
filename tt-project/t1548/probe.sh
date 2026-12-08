#!/bin/bash
# Task 1548's wait: exit 0 once the outage record of the box (first argument) has a covers value or is gone, 1 while
# it has none. Read-only: it reads the record, never the box.
H=/home/smarton/fasth3/tt-metal/tt-project/harness
A=${1:-yyz2-d26u02}
out=$("$H/bin/ttp" machines outage "$A" 2>&1) || { echo "t1548 waits: the outage record of $A cannot be read"; exit 1; }
case "$out" in
    *"known outage"*"covers:"*) echo "t1548: the outage record of $A has a covers value"; exit 0 ;;
    *"known outage"*) echo "t1548 waits: the outage record of $A has no covers value (sulphur's record)"; exit 1 ;;
    "") echo "t1548: no outage record of $A"; exit 0 ;;
    *) echo "t1548 waits: the outage record of $A cannot be read"; exit 1 ;;
esac
