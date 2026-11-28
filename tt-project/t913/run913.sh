#!/bin/bash
# t913 blx04 job, one python process per step:
#   run913.sh sweep            op-level matmul blocking sweep (resumes from sweep.jsonl)
#   run913.sh arms[-tag] <arm>... (results in out/arms[-tag])  full decodes at 10 s and 6 s, one process per arm: off (matmul switch off),
#                              on (defaults), neighbor, gather (stitch modes, matmul switch off); the first arm named
#                              is the reference, so every arm differs from it in one thing
# Ends itself before the broker's 600 s limit. Exit 0: all steps done; 7: out of time or preempted, progress kept
# (rerun resumes); else a failure to read in run.log.
set -o pipefail
R=/home/smarton/fasth3/data/t913; D=/home/smarton/fasth3/tt-metal/tt-project/t913
W=$R/tree; B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764
T0=$(date +%s); END=$((T0 + 570))
RUN=${1:?sweep|arms[-tag]}; MODE=${RUN%%-*}; shift
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_t913_drive.py
cmp -s $D/test_t913_drive.py $DRV || { echo "[t913] driver in the snapshot is stale: run prep913.sh"; exit 3; }
git -C $B diff --quiet dd353bb06b04 -- ttnn tt_metal || { echo "[t913] built tree $B differs from dd353bb06b04"; exit 3; }
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
for v in $(env | sed -n 's/^\(\(H3\|MINIMAX_H3\|LTX\|T913\)_[A-Z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
OUT=$R/out/$RUN; mkdir -p $OUT/home $R/tmp $TT_METAL_CACHE; cd $OUT || exit 3
export T913_OUT=$OUT T913_COMMIT=$(cat $W/COMMIT) T913_DEADLINE=$((END - 15))
echo "[t913] $RUN $* commit $T913_COMMIT start $(TZ=America/Los_Angeles date '+%F %H:%M:%S PST') load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a run.log
RC=0
step() { # step <done marker> <test name> [VAR=value...]
  local mark=$1 test=$2; shift 2
  [ -e "$mark" ] && return 0
  local left=$((END - $(date +%s)))
  [ $left -ge 90 ] || { echo "[t913] $test: $left s left, not started" | tee -a run.log; RC=7; return 1; }
  ( export HOME=$OUT/home "$@"
    env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T913|PYTHONPATH)' | sort >> run.log
    timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
      --timeout=$((left - 10)) "$DRV" -k $test 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); local prc=$?
  cat run.last.log >> run.log
  if [ -e "$mark" ]; then return 0; fi
  if [ $prc = 0 ] || [ $prc = 124 ] || [ $prc = 137 ] || grep -q 'Timeout >\|KeyboardInterrupt' run.last.log; then RC=7
  else echo "[t913] $test failed rc=$prc" | tee -a run.log; RC=$prc; fi
  return 1
}
case $MODE in
  sweep) step $OUT/sweep.done test_t913_sweep ;;
  arms)
    REF=$1
    for arm in "$@"; do
      case $arm in
        off) sw=MINIMAX_H3_VAE_MM_BLOCKING=0; st=strips ;;
        on) sw=T913_NOP=1; st=strips ;;
        neighbor|gather) sw=MINIMAX_H3_VAE_MM_BLOCKING=0; st=$arm ;;
        *) echo "[t913] unknown arm $arm"; exit 2 ;;
      esac
      step $OUT/done.$arm.c9 test_t913_arm T913_ARM=$arm T913_STITCH=$st T913_REF=$REF $sw || break
    done ;;
  *) echo "[t913] unknown mode $MODE"; exit 2 ;;
esac
echo "[t913] end rc=$RC $(TZ=America/Los_Angeles date '+%H:%M:%S PST') after $(( $(date +%s) - T0 )) s" | tee -a run.log
echo "T913_EXIT=$RC"; exit $RC
