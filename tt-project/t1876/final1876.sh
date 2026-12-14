#!/bin/bash
# final1876.sh NAME WAITFILE: wait for WAITFILE on yyz2-d26u08 (one look a minute), then refresh the authors' fp32
# subset there, compare all arms into logs/NAME.md + .json, bring them to blx04 tables/ and apply the rule.
# No device, no box lock; 2 threads at nice 19 on yyz2-d26u08.
set -u
NAME=$1; WAITFILE=$2
H=yyz2-d26u08; W=/home/smarton/fasth3-t1876
D=/home/smarton/fasth3/data/lightx2v-block-read
T=/home/smarton/fasth3/tt-metal/tt-project/t1876
S="ssh -o BatchMode=yes -o ConnectTimeout=12"
P='nice -n 19 taskset -c 40-41 env -i PATH=/usr/bin:/bin HOME=$PWD/home OMP_NUM_THREADS=2 venv/bin/python -I -B'
say() { echo "[final1876 $NAME $(TZ=America/Los_Angeles date +%H:%M:%S) PST] $*"; }
end=$(( $(date +%s) + ${FINAL_WAIT_S:-10800} ))
until timeout 40 $S $H "test -e $W/$WAITFILE" 2>/dev/null; do
  [ "$(date +%s)" -ge $end ] && { say "gave up waiting for $WAITFILE"; exit 3; }
  sleep 60
done
say "$WAITFILE is there"
timeout 2400 $S $H "cd $W && $P bin/sub1876.py out-fp32/blocks-f1 sub-fp32 > logs/sub-fp32-$NAME.log 2>&1; a=\$?; fed=; [ -e sub-dev-fed/block00.pt ] && fed='--ours-fed sub-dev-fed'; $P bin/cmpsub1876.py --ours sub-dev-f1-ptext --fp32 sub-fp32 --bf16 sub-bf16 \$fed --out logs/$NAME.md > logs/$NAME.log 2>&1; b=\$?; tail -1 logs/sub-fp32-$NAME.log | cut -c1-200; echo remote rc \$a \$b" 2>&1 | grep -v "mux_client\|ControlSocket"
mkdir -p $D/tables
timeout 900 ttp copy -- rsync -a --include="$NAME.md" --include="$NAME.json" --exclude='*' $H:$W/logs/ $D/tables/ 2>&1 | grep -v "mux_client\|ControlSocket" | tail -2
c=$?
[ -s $D/tables/$NAME.json ] || { say "no table arrived (copy rc $c)"; exit 4; }
/home/smarton/fasth3/tt-metal/python_env/bin/python -I -B $T/rule1876.py $D/tables/$NAME.json > $D/tables/$NAME.rule.json.tmp && mv $D/tables/$NAME.rule.json.tmp $D/tables/$NAME.rule.json
say "rule: $(cut -c1-600 $D/tables/$NAME.rule.json)"
