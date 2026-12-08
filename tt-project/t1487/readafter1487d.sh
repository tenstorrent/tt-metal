#!/bin/bash
# readafter1487d.sh <rc file of the device chain>: waits for the chain to end, then runs the read. Launched detached.
D=$(cd "$(dirname "$0")" && pwd)
while [ ! -e "$1" ]; do sleep 30; done
echo "chain rc $(cat "$1")"; cat $D/dev1487.results
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $D/read1487d.sh
