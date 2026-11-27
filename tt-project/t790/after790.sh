#!/bin/bash
# t790: once the FastH3 chain (batch.plan) has ended, run eros.plan through the same chain driver (one blx04 job at
# a time, preemptable). Its post790.sh then covers both models. Writes eros.done like any chain790.sh plan.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); C=/home/smarton/fasth3/data/t790/chain
for i in $(seq 720); do [ -e $C/batch.done ] && break; sleep 30; done
[ -e $C/batch.done ] || { echo "[after790] the batch chain did not end within 6 h"; echo 9 > $C/eros.done; exit 9; }
echo "[after790] batch chain ended (rc $(cat $C/batch.done)); starting eros.plan"
exec bash $D/chain790.sh $D/eros.plan
