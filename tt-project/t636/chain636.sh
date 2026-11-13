#!/bin/bash
# t636 chain on blx04: wait for the t636 release build (bounded), check the test id collects, then one broker
# job at a time (on, off), then the CPU compare. Launch: ttp detach chain636 -- bash <this file> (relaunch unchanged after a reboot).
# r4 (07:08 PST update): CHAIN_BRC=<new build rc> CHAIN_ROUND=r4 CHAIN_MODES=on CHAIN_CMP=$R/r4cmp compares the new on arm with r3 on (out_r3on).
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=/home/smarton/fasth3/data/t636; W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t636
BRC=${CHAIN_BRC:-/home/smarton/fasth3/tt-metal/tt-project/state/runs/2456/build636.rc}
source /home/smarton/fasth3/tt-metal/tt-project/harness/templates/chain/chainlib.sh
M=$D/chain636.done; rm -f "$M"
CHAIN_STATE=${CHAIN_STATE:-$D/chain636.state}; CHAIN_LOG=$D/chain636.log; CHAIN_SSH=
SUB=$D/blx04-submit.sh
FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > "$M"' EXIT
for i in $(seq 1 240); do [ -e $BRC ] && break; sleep 30; done
[ "$(cat $BRC 2>/dev/null)" = 0 ] || { echo "build not ok: $(cat $BRC 2>/dev/null)" >> $CHAIN_LOG; ttp progress report failure --key t636-build "build rc $(cat $BRC 2>/dev/null)" || true; exit 7; }
[ -e $R/T636_COMMIT ] || git -C $W rev-parse HEAD > $R/T636_COMMIT
( source /home/smarton/fasth3/tt-metal/python_env/bin/activate; cd $W
  TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools LD_LIBRARY_PATH=$W/build_Release/lib timeout 300 python -m pytest -c $W/pytest.ini --rootdir=$W \
    --collect-only -q -p no:cacheprovider models/tt_dit/tests/models/minimax_h3/test_pipeline_turbo_minimax_h3.py \
    -k "test_turbo_end_to_end and 4x8 and 5s and not 15s and not 4x8_line and not 4x8_WH and not 4x32" ) | grep -q "/ 1 selected" \
  >> $CHAIN_LOG 2>&1 || { echo "collect failed" >> $CHAIN_LOG; exit 8; }
echo "stage done commit=$(cat $R/T636_COMMIT)" >> $CHAIN_LOG
for m in ${CHAIN_MODES:-on off}; do
  ok=0
  for t in $(seq 1 ${CHAIN_TRIES:-3}); do  # preemption past 600 s while another job waits: retry
    if chain_job ${CHAIN_ROUND:+$CHAIN_ROUND.}$m.$t $SUB "$D/spec-$m.txt"; then ok=1; break; fi
  done
  echo "$m ok=$ok job=$CHAIN_JOB_ID status=$CHAIN_JOB_STATUS exit=$CHAIN_JOB_EXIT" >> $D/chain636.results
  k=failure; [ $ok = 1 ] && k=result
  ttp progress report $k --key t636-$m "$m ok=$ok job=$CHAIN_JOB_ID exit=$CHAIN_JOB_EXIT" || true
  [ $ok = 1 ] || { FAIL=$((FAIL + 1)); break; }
done
[ $FAIL = 0 ] && { /home/smarton/fasth3/tt-metal/python_env/bin/python $D/compare636.py ${CHAIN_CMP:-$R} > $D/compare636${CHAIN_ROUND:+.$CHAIN_ROUND}.txt 2>&1 || FAIL=$((FAIL + 1)); }
exit $FAIL
