#!/bin/bash
# t1060 blx04 broker job (from t1048's run1048.sh): bug hunt row 2. One model load of HyperFlow (hf) or LightX2V v1.3
# (lx) from a plain tt-metal main build, then the hedgehog slow-camera clips of drive_t1060.py (10 s, 1344x768, text
# jobs with sound, seeds 42 and 43), or, while main's own weight cache is cold, one weights job (see the driver).
#   run1060.sh <commit> <hf|lx> [budget seconds, default 570 | check]
#   check: the input checks only, on the host, no device (run before every submit; exit 0 = ready).
# Code, python and binaries: the main worktree tt-project/worktrees/t1060-main, built by build1060.sh at <commit>.
# No ltx-rt switch is set: main runs at its own defaults, as its own Turbo test runs it. Converted weights and the
# kernel cache: this task's own folders (/home/smarton/fasth3/data/t1060/dit_cache, jit); main converts all of them.
# Output: /home/smarton/fasth3/data/t1060/out/<sha12>-<label>/ (prep.jsonl, setup.jsonl, results.jsonl, progress.jsonl,
# frames/, noise/, the clips); job logs in its batch/. Ends itself before the broker's 600 s limit. Disk is checked by
# device-lint, not here.
# Exit 0: both clips of the label are on disk; 7: a weights job ended, out of time or preempted, a rerun goes on; else failed.
set -o pipefail
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1060; D=$(cd "$(dirname "$0")" && pwd)
W=$P/worktrees/t1060-main
die() { echo "[t1060] $*"; echo "T1060_EXIT=3"; exit 3; }
CHECK=0; [ "$BUDGET" = check ] && { CHECK=1; BUDGET=570; }
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
case $LABEL in
  hf) LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_hyperflow_8step_v1.0.safetensors ;;
  lx) LORA=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors ;;
  *) die "label $LABEL: hf or lx" ;;
esac
T0=$(date +%s); END=$((T0 + BUDGET))
[ "$(cat $D/build1060.done 2>/dev/null)" = 0 ] || die "the main build has not ended clean ($D/build1060.done)"
BUILD=$(cat $D/COMMIT.build 2>/dev/null)
[ "$BUILD" = "$SHA" ] || die "the build is of '$BUILD', not $SHA"
[ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
[ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal | head -1)" ] || die "$W has edits in models, ttnn or tt_metal"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | sed -n 's/^\(\(H3\|MINIMAX_H3\|TT_DIT\|LTX_EXPORT\)_[A-Za-z0-9_]*\)=.*/\1/p'); do unset $v; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache
NEED="$LORA $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/cases.json $D/drive_t1060.py"
for s in transformer text_encoder vae audio_vae; do NEED="$NEED $MINIMAX_H3_MODEL_PATH/$s"; done
for f in $NEED; do [ -r $f ] || die "missing $f"; done
for d in $R/tmp $R/out $R/jit $R/dit_cache; do [ -d $d ] && [ -w $d ] || die "$d is missing or not writable"; done
O=$R/out/${SHA:0:12}-$LABEL
if [ $CHECK = 1 ]; then echo "[t1060] inputs ok for $LABEL at $SHA (out: $O)"; exit 0; fi
mkdir -p $O; rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || exit 3
export HOME=$OUT/home T1060_ROOT=$O T1060_CASES=$D/cases.json T1060_LABEL=$LABEL T1060_SHA=$SHA
export T1060_DEADLINE=$((END - 30)) T1060_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1060_job.py
cp $D/drive_t1060.py $DRV; trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "[t1060] job=$T1060_JOB label=$LABEL host=$(hostname) code=$SHA tree=$W $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX_H3_|H3_|LTX_|T1060_|TT_DIT_|TT_METAL_|HF_HUB_OFFLINE=|PYTHONPATH=)' | grep -viE '^[^=]*(TOKEN|SECRET|PASSWORD|KEY)' | sort >> run.log
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1060 2>&1 | tee run.last.log | tee -a run.log; prc=${PIPESTATUS[0]}
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
gens=$(ls $O/*.mp4 2>/dev/null | grep -vc tmp)
echo "[t1060] rc=$prc passed=$ok clips=$gens done=$([ -e $O/done ] && echo yes || echo no) ready=$([ -e $O/weights.ready ] && echo yes || echo no) stopped=$([ -e $O/stopped ] && cat $O/stopped || echo no) job_s=$(($(date +%s) - T0))" | tee -a run.log
[ -s $O/prep.jsonl ] && tail -2 $O/prep.jsonl | cut -c1-400
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1060_EXIT=0"; exit 0; fi
if [ $ok = 1 ] || [ "$prc" = 124 ] || [ "$prc" = 130 ] || [ "$prc" = 143 ]; then echo "T1060_EXIT=7"; exit 7; fi
echo "T1060_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
echo "T1060_EXIT=${prc/#0/6}"; exit ${prc/#0/6}
