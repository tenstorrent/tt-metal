#!/bin/bash
# after1125b.sh <chain name> <label>
# CPU readings of a twin chain of task #1125 run under another label (v1t.rb: the four speed defaults switched back;
# v1t.rd: HiFi4): waits for the chain's .done file, then cmp1125.py and stat1125.py on its clips.
# Output: /home/smarton/fasth3/private/turbo-sampler/reference/{cmp,stat}-<chain name>.txt
# Launch: ttp detach --idle-ok "waits on the twin chain" aft-<chain name> -- bash after1125b.sh <chain name> <label>
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1125; D=$P/t1125
S=/home/smarton/fasth3/private/turbo-sampler/reference; PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
N=${1:?chain name}; LABEL=${2:?label}
mkdir -p $S $R/tmp; cd $R/tmp || exit 3
while [ ! -e $D/$N.done ]; do sleep 30; done
$P/harness/bin/fasth3-cpu $PY -I $D/cmp1125.py $R/out/$LABEL $S/cmp-$N.txt > $S/cmp-$N.log 2>&1 || echo "cmp rc=$?" >> $S/cmp-$N.log
$P/harness/bin/fasth3-cpu $PY -I $D/stat1125.py $R/out/$LABEL $S/stat-$N.txt > $S/stat-$N.log 2>&1 || echo "stat rc=$?" >> $S/stat-$N.log
echo "[after $N] $(date '+%F %T') ended"
