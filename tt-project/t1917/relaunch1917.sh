#!/bin/bash
# task 1917: move a running cpu1917.sh run to another video shift without losing its saved blocks.
# relaunch1917.sh <detach rc file of the running run> <env file with the run's settings>
# It writes T/stop, waits until the running run has left (it leaves after its next saved block or forward, exit 75),
# removes the stop file and starts the same run again with the settings of the env file (VSHIFT among them).
# Forward 1 starts from pure noise at sigma 1.0 under every shift, so its saved blocks and its forward00.pt are kept.
set -u
RC=${1:?rc file}; ENVF=${2:?env file}
set -a; . "$ENVF"; set +a
: "${T:?}"
touch $T/stop
while [ ! -e "$RC" ]; do sleep 10; done
echo "relaunch1917: the first run left with code $(cat $RC) at $(date -u +%FT%TZ)"
[ "$(cat $RC)" = 75 ] || { echo "relaunch1917: not a pause (75): no restart"; rm -f $T/stop; exit 3; }
rm -f $T/stop
exec bash $T/bin/cpu1917.sh
