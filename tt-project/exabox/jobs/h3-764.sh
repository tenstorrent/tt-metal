#!/bin/bash
# h3-764.sh: exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# 10Eros-Max as sulphur serves it, driven by t764's test_t764_drive.py (pass it with --with): 1344x768,
# 9 steps = 8 forwards, seed 0, LoFi, one cold gen then T764_REPS timed gens per arm. The same flags as blx04's
# tt-project/t764/run764.sh, so numbers compare. Settings (submit.sh --env K=V): T764_FRAMES (158 = 6 s,
# 243 = 10 s), T764_REPS (2), T764_ARMS (dense; "dense,sol" for both in one process order).
# The first runs on a node type fill the converted-weight cache ($F/dit_cache/eros) and the kernel cache. A job
# that runs out of time before the clip while the cache grew exits 75: submit.sh --repeat N runs it again.
# Log: h3-<job id>.log in the run folder (also the job's whole output in job-<job id>.out).
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[h3-764] tree or weights not ready"; exit 3; }
export T764_FRAMES=${T764_FRAMES:-158} T764_REPS=${T764_REPS:-2} T764_ARMS=${T764_ARMS:-dense}
export T764_MASK_DIR=$FH_OUT/masks T764_DEADLINE=$FH_DEADLINE T764_OUT=$FH_OUT/mp4
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
[ -r $FH_OUT/test_t764_drive.py ] || { echo "[h3-764] no test_t764_drive.py in the run folder (submit with --with tt-project/t764/test_t764_drive.py)"; exit 3; }
cp $FH_OUT/test_t764_drive.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=h3-${SLURM_JOB_ID:-$$}.log; mkdir -p $TT_DIT_CACHE_DIR $TT_METAL_CACHE
caches() { timeout 20 du -sm $TT_DIT_CACHE_DIR $TT_METAL_CACHE 2>/dev/null | awk '{s += $1} END {print s + 0}'; }  # weight + kernel cache, M
c0=$(caches)
left=$((FH_DEADLINE - $(date +%s)))
echo "[h3-764] frames=$T764_FRAMES arms=$T764_ARMS reps=$T764_REPS host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, caches ${c0} M" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|T764|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_t764_eros 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
echo "[h3-764] frames $T764_FRAMES rc=$prc aiclk=$(fh_aiclk)" | tee -a $LOG
if command -v ffmpeg > /dev/null; then for mp4 in mp4/*.mp4; do [ -e "$mp4" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done; fi
md5sum mp4/*.mp4 2>/dev/null | tee -a $LOG
grep -E 'denoise breakdown|t764 gen wall' $LOG | sed 's/^.*| *//' | tail -12
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG; then echo "H3_764_EXIT=0"; exit 0; fi
c1=$(caches); rc=${prc/#0/6}
if [ "$(date +%s)" -ge $((FH_DEADLINE - 75)) ] && [ "$c1" -gt $((c0 + 100)) ]; then rc=75; fi  # out of time, and the caches grew
echo "[h3-764] did not pass (pytest rc $prc; caches ${c0} M -> ${c1} M)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again')" | tee -a $LOG
echo "H3_764_EXIT=$rc"; exit $rc
