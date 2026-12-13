#!/bin/bash
# t1786: waits for the chain's rc file (the device jobs are over), then reads cell video on the box's CPUs under the
# cpu lock (read1786.sh). Use: after1786.sh <run dir of the chain>
R=/home/smarton/fasth3/tt-metal; RUN=${1:?run dir}
for i in $(seq 1 120); do [ -e $RUN/chain1786.rc ] && break; sleep 15 & wait $!; done
[ -e $RUN/chain1786.rc ] || { echo "after1786: no chain rc in 30 min"; exit 75; }
echo "after1786: chain rc $(cat $RUN/chain1786.rc) at $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
exec $R/tt-project/harness/bin/ttp lock --cpu --timeout 1500 yyz2-d30u08 -- bash $R/tt-project/t1786/read1786.sh video
