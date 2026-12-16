#!/bin/bash
# Task 1946, order o973: after stage-c21-files.sh, copy the kit (stage.sh), send the one leaf-build broker job (about 270 s, through
# chain1946c.sh and templates/broker-box/send.sh: tt-buddy's broker, -t 600, preemptable), then write the staging file and the ROWS line.
# Run on blx04 under ttp detach; no device of its own, no direct run.
cd /home/smarton/fasth3/tt-metal || exit 2
K=tt-project/t1946/c21; D=/home/smarton/fasth3/data/t1946; BOX=yyz2-c21u08; T=/mnt/raid/smarton/fasth3-c21u08
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "$(TZ=America/Los_Angeles date +'%H:%M:%S PST') $*"; }
RC=${1:?rc file of stage-c21-files}
while [ ! -e "$RC" ]; do sleep 10; done
[ "$(cat $RC)" = 0 ] || { say "file staging rc $(cat $RC): stop"; exit 3; }
bash $K/stage.sh || { say "stage.sh failed"; exit 3; }
free=$($SSH $BOX "df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9"); say "free $free G before the leaf build"
[ "$free" -ge 150 ] || { say "under 150 G: leaf build not sent"; exit 75; }
bash $K/chain1946c.sh t1946s "leaf:bash,$T/t1946/bin/job1946c.sh,stage,build,-:6:leaf build (o973 staging)"; rc=$?
say "chain rc $rc"
free=$($SSH $BOX "df -BG --output=avail /mnt/raid | tail -n 1 | tr -dc 0-9")
LEAF=$T/cache/dit/minimax-h3/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
chk=$($SSH $BOX "bash $T/t1946/bin/job1946c.sh stage check - 2>&1 | tail -n 4" | tr '\n' '|')
say "check: $chk"
ttp note "ROWS staged c21u08 $(TZ=America/Los_Angeles date +%H:%M) PST: chain rc $rc, weights at $T/t1946/in/v1t.safetensors (hard link of /mnt/raid/smarton/fasth3-t1936/v1t.safetensors, 40222982712 B, sha256 equal), leaf $LEAF, tree at $T/tree-c43101b15110, $free G free; check: $chk" > /dev/null 2>&1
echo "$rc $free" > $D/c21-stage-all.done
exit $rc
