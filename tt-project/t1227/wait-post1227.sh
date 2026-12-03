#!/bin/bash
# wait-post1227.sh <chain name>: waits for the chain's end marker (<name>.done, written by chain1227.sh when it exits),
# then runs the CPU steps of post1227.sh once, through fasth3-cpu. Launch:
#   ttp detach --step none --idle-ok "waits on the blx04 broker chain" post -- bash wait-post1227.sh lxd
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:?chain name}; n=0
until [ -e $D/$N.done ]; do n=$((n + 1)); [ $n -le 720 ] || { echo "wait-post1227: $N.done not there after 6 h"; exit 4; }; sleep 30; done
echo "chain $N ended with $(cat $D/$N.done): $(tail -1 $D/$N.results 2>/dev/null)"
exec /home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-cpu bash $D/post1227.sh
