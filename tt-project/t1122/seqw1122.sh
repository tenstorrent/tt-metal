#!/bin/bash
# seqw1122.sh: the one as-served cell of the ErosMax low-step file (v1t.safetensors) that job 130 did not render: start frame,
# 10 s, where serving sends no request switch and the tree default runs sparse forwards. Job 130's clip of that name
# (v1t-ex4s-10-f6-a-s44) got H3_SOL_DENSE_JOB=1 from the driver (fault fixed in a888e71e17d0) and equals arm c. A new set at
# seed 45, both arms from the same start noise, so no kept record is touched. Waits until the variant chains of seqv1122.sh have
# ended, so at most one variant job of this task waits in blx04's broker at a time. Job-id notify (sub1122.sh) and job-end notify
# (arm1122.sh) as for the other chains. Launch: ttp detach --idle-ok "waits on the blx04 broker" seqw -- bash seqw1122.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
cd $D || exit 1
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') seqw: $*"; }
end=$(($(date +%s) + 36000))
until [ -e $D/j11.done ] || [ -e $P/state/runs/4121/seqv.rc ]; do
  [ "$(date +%s)" -ge $end ] && { say "the variant chains did not end within 10 h; nothing submitted"; exit 1; }
  sleep 30
done
n=j12; label=v1t
plan=ex4s-10-f6-a-s45,ex4s-10-f6-c-s45
opt=ex4s-10-f8-a-s45,ex4s-10-f8-c-s45
names=$(echo "$plan,$opt" | tr ',' '\n' | sed "s/^/$label-/" | tr '\n' ' ')
bash $D/arm1122.sh $n $label $names > $D/arm.$n.log 2>&1 &
bash $D/sub1122.sh $n $n.1 "the ErosMax low-step file (v1t.safetensors) as served against full attention on the hedgehog start frame at 10 s, seed 45, 6 forwards first (the cell job 130 rendered with a wrong switch)" > $D/sub.$n.log 2>&1 &
say "start chain $n ($label)"
bash $D/chain1122.sh $n $label $plan $opt 2 > $D/$n.chain.out 2>&1
say "chain $n ended: $(cat $D/$n.done 2>/dev/null)"
