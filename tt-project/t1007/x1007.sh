#!/bin/bash
# t1007 exabox job (model: tt-project/exabox/jobs/h3-batch.sh): one plan (a cell: both arms, 3 seeds) of 15 s Mystic
# clips in one model load, on the 0.75-fused Mystic file staged by xcopy1007.sh. Run by tt-project/exabox/submit.sh on
# the node, in the run folder, with FH_OUT, FH_TREE_DIR, FH_DEADLINE, FH_BIN.
# Needs --with drive_t1007.py fasth3_ab.py fixtures.tgz <label>.plan and --env T1007_LABEL=<label>.
# Exit 0: the plan is done; 75: out of time with clips, kernels or converted weights gained (a repeat resumes);
# else failed. Clips and rows: out/<cell>/ in the run folder.
set -o pipefail
. "$FH_BIN/fh-h3-env.sh"; W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t1007] tree or weights not ready"; exit 3; }
F=${FH_BIN%/bin}; M=$F/models/10eros-max-mystic/v1tm.safetensors; LABEL=${T1007_LABEL:?}
[ -s $M.sha256ok ] && [ "$(stat -c %s $M)" = 40222982784 ] || { echo "[t1007] the Mystic file is not staged and checked at $M"; exit 4; }
export H3_TRANSFORMER_FILE=$M H3_TRANSFORMER_LAYOUT=comfy_pruned
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $FH_OUT/out $TMPDIR; export TMPDIR HOME=$FH_OUT/home
cd $FH_OUT || exit 3
for f in drive_t1007.py fasth3_ab.py fixtures.tgz $LABEL.plan; do [ -r $f ] || { echo "[t1007] no $f in the run folder"; exit 3; }; done
tar -xzf fixtures.tgz && sed "s#/home/smarton/fasth3/data/t1007/fixtures#$FH_OUT/fixtures#g" fixtures/cases.json > cases.json || exit 3
O=$FH_OUT/out; rm -f $O/stopped $O/done_$LABEL
export T1007_ROOT=$O T1007_PLAN=$(cat $LABEL.plan) T1007_CASES=$FH_OUT/cases.json T1007_DIR=$FH_OUT T1007_LABEL=$LABEL
export T1007_EXPORT=1 T1007_TRACE_PROOF=0 T1007_DEADLINE=$((FH_DEADLINE - 100)) T1007_JOB=x${SLURM_JOB_ID:-0}
# not named test_*.py: pytest runs a file named on its command line, and no other run of that folder collects it
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_t1007_x${SLURM_JOB_ID:-$$}.py
cp drive_t1007.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
size() { timeout 60 du -sm "$1" 2>/dev/null | awk '{s = $1} END {print s + 0}'; }
clips() { ls $O/*/*.mp4 2>/dev/null | grep -vc '\.tmp\.mp4' || true; }
k0=$(size $TT_METAL_CACHE); c0=$(size $TT_DIT_CACHE_DIR/minimax-h3); n0=$(clips)
left=$((FH_DEADLINE - $(date +%s)))
echo "[t1007] label=$LABEL plan=$T1007_PLAN job=$T1007_JOB host=$(hostname) left=${left}s $(date -u '+%F %T') UTC" | tee -a run.log
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T1007|PYTHONPATH)' | sort >> run.log
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t1007 2>&1 | tee run.last.log; prc=${PIPESTATUS[0]}
cat run.last.log >> run.log
ok=0; [ "$prc" = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE "^=+ .*(failed|error|skipped)" run.last.log && ok=1
k1=$(size $TT_METAL_CACHE); c1=$(size $TT_DIT_CACHE_DIR/minimax-h3); n1=$(clips)
echo "[t1007] $LABEL rc=$prc passed=$ok done=$([ -e $O/done_$LABEL ] && echo yes || echo no) clips $n0 -> $n1 kernels $k0 -> $k1 M converted $c0 -> $c1 M" | tee -a run.log
if [ $ok = 1 ] && [ -e $O/done_$LABEL ]; then echo "T1007_EXIT=0"; exit 0; fi
if [ "$n1" -gt "$n0" ] || [ $((k1 - k0)) -gt 50 ] || [ $((c1 - c0)) -gt 1000 ]; then echo "T1007_EXIT=75 (progress kept; a repeat resumes)"; exit 75; fi
echo "T1007_PYTEST_FAIL rc=$prc: $(grep -m1 -E 'Error|FAILED|Timeout|Traceback' run.last.log | cut -c1-200)" | tee -a run.log
[ "$prc" != 0 ] || prc=6; [ "$prc" != 75 ] || prc=76; echo "T1007_EXIT=$prc"; exit $prc
