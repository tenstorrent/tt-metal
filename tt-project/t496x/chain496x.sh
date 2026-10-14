#!/bin/bash
# #496 exabox chain, run ON exabox-login (ttp detach --remote exabox-login): stage the push head source, build it
# (one no-device job), then the one LTX-2.3 e2e smoke job (<= 2 tries), all through submit496.sh, which refuses
# while any job of ours (#482's included) is queued or running. Rerun after a reboot or kill: chainlib adopts
# recorded jobs. Marker chain496x.done (exit code).
set -eo pipefail
T=/data/smarton/fasth3/t496
source $T/chainlib.sh
M=$T/chain496x.done; rm -f $M
CHAIN_STATE=$T/chain496x.state; CHAIN_LOG=$T/chain496x.log; CHAIN_BACKEND=slurm; CHAIN_SSH=
CHAIN_SUBMIT_TRIES=${CHAIN_SUBMIT_TRIES:-200}
trap 'echo $? > "$M"' EXIT
# sacct is disabled on exabox, so use squeue while the job is listed, then the job's own rc file (as chain482x).
_chain_status() {
  local id=$1 st rc
  st=$(squeue -h -j "$id" -o %T 2>/dev/null) || { [ -f $T/job-$id.rc ] || return 255; }
  [ -n "$st" ] && { echo active; return 0; }
  sleep 5
  rc=$(sed -n 's/^JOB_RC=\([0-9]*\).*/\1/p' $T/job-$id.rc 2>/dev/null)
  if [ -n "$rc" ]; then echo "ended DONE $rc"; else echo unknown; fi
}
# wait for the stage started by hand in run 1887 (pid 3586198 on exabox-login), never run two at once
while grep -qs stage496 /proc/3586198/cmdline; do sleep 60; done
if ! grep -q '^STAGE496_RC=0' $T/stage496.done 2>/dev/null; then bash $T/stage496.sh >> $CHAIN_LOG 2>&1; fi
_chain_log "stage ok: $(git -C $T/src rev-parse HEAD)"
if [ ! -f $T/src/ttnn/ttnn/_ttnn.so ]; then
  TLIM=00:25:00 chain_job b1 bash $T/submit496.sh $T/build496.sbatch || true
  [ -f $T/src/ttnn/ttnn/_ttnn.so ] || { _chain_log "build failed"; exit 10; }
fi
pass() { grep -q '^T496_EXIT=0' $T/out-$1/run.log 2>/dev/null; }
for t in 1 2; do
  TLIM=00:25:00 chain_job smoke.$t bash $T/submit496.sh $T/run496x.sbatch || true
  [ -n "$CHAIN_JOB_ID" ] && pass $CHAIN_JOB_ID && { _chain_log "smoke passed: job $CHAIN_JOB_ID"; exit 0; }
  _chain_log "smoke.$t did not pass (job ${CHAIN_JOB_ID:-none})"
done
exit 13
