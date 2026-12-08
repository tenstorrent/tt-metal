#!/bin/bash
# retry_when of task 1542 (set by run 5867). Read-only, model-free, under a minute. Exit 0 when
#  - the render chain bean1542 ended (fetched, FAILED or DEADLINE), or
#  - the outage guard on yyz2-d26u02 no longer stands while the stopped job there is not yet confirmed gone
#    (the marker off-d26u02 is written once a process list showed it gone); else 1 with one fixed line.
R=/home/smarton/fasth3/tt-metal
TTP=$R/tt-project/harness/bin/ttp
RC=${RC1542:-$R/tt-project/state/runs/5867/bean1542.rc}
OFF=/home/smarton/fasth3/data/t1542/off-d26u02
if timeout 40 "$TTP" detach --check "$RC" > /dev/null 2>&1; then echo "task 1542: the chain bean1542 ended: $(ls /home/smarton/fasth3/data/t1542/started 2> /dev/null | tr '\n' ' ')"; exit 0; fi
if [ ! -e "$OFF" ]; then
  if o=$(timeout 30 "$TTP" machines outage --json 2> /dev/null) && [ -n "$o" ] && ! printf '%s' "$o" | grep -q '"yyz2-d26u02"'; then
    echo "task 1542: the outage guard on yyz2-d26u02 is gone: read the process list there and end the stopped job by pid"; exit 0
  fi
fi
echo "task 1542: waits on the render chain bean1542 (hosts yyz2-d30u08, yyz2-c31u02)$([ -e "$OFF" ] || echo ' and on the outage guard of yyz2-d26u02')"
exit 1
