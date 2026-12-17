#!/bin/bash
# Task 2069, model-free: waits for the hold1 chain (step 2d), runs the 2d post script (rows, pictures, listening
# copies), then sends the step 2c kernel-zone job (kz2c-job.sh) through the blx04 broker and reduces it.
# Launch (from the worktree root): ttp detach after2d --idle-ok "waits on the blx04 broker" -- bash <this file>
set -o pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
Q=/home/smarton/fasth3/data/t2069; D=$Q/kit; P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/harness/bin; TTP=$H/ttp
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; O=$Q/out/hold1; PRIV=/home/smarton/fasth3/private/t2069
now() { TZ=America/Los_Angeles date +%H:%M:%S; }
END=$(( $(date +%s) + 3 * 3600 ))
while [ ! -e $Q/chain2069.done ]; do
  [ "$(date +%s)" -lt $END ] || { echo "after2d: the hold1 chain did not end in 3 h"; touch $Q/post2d.done; exit 4; }
  sleep 20
done
if [ ! -e $O/complete-hold1 ]; then
  echo "after2d: hold1 is not complete: $(tail -n 1 $Q/chain2069-steps.log)"; touch $Q/post2d.done; exit 5
fi
# ---- step 2d: rows, pictures, listening copies (CPU)
mkdir -p $PRIV/hold $PRIV/hold-look $PRIV/hold-listen
cp -p $O/*-s4[234].mp4 $O/*-s4[234].wav $PRIV/hold/
$H/fasth3-cpu $PY $S/post2d.py $O --arms hold,full,control --seeds 42,43,44 --key hold --ref full --control control \
  --look $PRIV/hold-look --listen $PRIV/hold-listen > $Q/post2d.log 2>&1
echo "after2d: $(now) PST post2d rc=$? ($Q/post2d.log)" | tee -a $Q/chain2069-steps.log
touch $Q/post2d.done
# ---- step 2c: the kernel-zone job, after step 2d's job (one FastH3 job at a time on blx04), no due line
source $P/harness/templates/chain/chainlib.sh
CHAIN_SSH=; CHAIN_BOX=blx04; CHAIN_TASK=2069; CHAIN_LOG=$Q/chain-kz2c.log
CHAIN_SUBMIT_WAIT=30; CHAIN_SUBMIT_TRIES=600; CHAIN_STATE=$Q/chain-kz2c.state
REASON="the staged tree a1a289ce44fa, its build, the marked kernels and forward 4's plan file are on the project host, and the split is set beside the 27.33 ms a call that job 442 measured on this box"
unset FASTH3_BLX04_DUE; export FASTH3_BLX04_TASK=2069 FASTH3_BLX04_REASON="$REASON"
for f in kz2c-job.sh kz2c_drv.py; do
  cmp -s $S/$f $D/$f || { cp -f $S/$f $D/$f.new.$$ && mv -f $D/$f.new.$$ $D/$f; } || { echo "after2d: copy of $f failed"; exit 3; }
done
K2=$Q/out/kz2c
for t in 1 2 3 4; do
  [ -e $K2/complete-kz2c ] && break
  [ -e $K2/failed-kz2c ] && break
  SPEC=$D/job-kz2c-$t.spec
  printf '%s\n' "ID=kz2c-t2069-$t" TASK=t2069 "CONFIG=kz2c-t2069-$t" TIMEOUT=600 WORKDIR=$Q ENV=$D/env2069.yaml \
    "CMD=bash $D/kz2c-job.sh 570" "# blx04 reason: $REASON" > $SPEC.new && mv -f $SPEC.new $SPEC
  chain_job kz2c.$t $D/blx04-submit.sh $SPEC || true
  ok=${CHAIN_JOB_EXIT:-6}
  echo "$(now) PST kz2c try $t: job ${CHAIN_JOB_ID:-none} exit $ok" | tee -a $Q/chain2069-steps.log
  $TTP note "t2069 blx04 job kz2c (step 2c) try $t: broker job ${CHAIN_JOB_ID:-none} exit $ok, out $K2" >/dev/null 2>&1 || true
  [ "$ok" = 7 ] || break
done
if [ -e $K2/complete-kz2c ]; then
  $H/fasth3-cpu $PY $P/t840/reduce840.py $K2/prof > $K2/prof/reduce.log 2>&1
  $H/fasth3-cpu $PY $P/t840/table840.py $K2/prof --unprof $K2/plain/results.jsonl --json $K2/prof/table.json \
    --chips 10240 > $K2/prof/table.txt 2> $K2/prof/table.err
  echo "after2d: $(now) PST kz2c reduced rc=$? ($K2/prof/table.txt)" | tee -a $Q/chain2069-steps.log
fi
touch $Q/after2d.done
