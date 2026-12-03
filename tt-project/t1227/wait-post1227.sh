#!/bin/bash
# wait-post1227.sh <chain name> [<post script, default post1227.sh>]: waits for the chain's end marker (<name>.done, written by chain1227.sh when it exits),
# then commits the chain's records in the task folder (tp-commit, only those paths) and runs the CPU steps of
# post1227.sh once, through fasth3-cpu. Launch:
#   ttp detach --step none --idle-ok "waits on the blx04 broker chain" post -- bash wait-post1227.sh lxd
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); N=${1:?chain name}; n=0; P=/home/smarton/fasth3/tt-metal
until [ -e $D/$N.done ]; do n=$((n + 1)); [ $n -le 720 ] || { echo "wait-post1227: $N.done not there after 6 h"; exit 4; }; sleep 30; done
echo "chain $N ended with $(cat $D/$N.done): $(tail -1 $D/$N.results 2>/dev/null)"
# the records are committed first: the CPU steps can wait hours for the task's fasth3-cpu place (cpuq1227.sh holds it)
paths=; for f in state log results ran done safety_stop; do [ ! -e $D/$N.$f ] || paths="$paths tt-project/t1227/$N.$f"; done
[ ! -e $D/spec-$N.txt ] || paths="$paths tt-project/t1227/spec-$N.txt"
(cd $P && tt-project/harness/bin/tp-commit "tt-project: t1227 chain $N's records" $paths) || echo "wait-post1227: tp-commit failed"
rc=0; $P/tt-project/harness/bin/fasth3-cpu bash $D/${2:-post1227.sh} || rc=$?
exit $rc
