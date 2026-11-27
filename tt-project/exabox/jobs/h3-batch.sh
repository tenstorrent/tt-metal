#!/bin/bash
# h3-batch.sh: the batched exabox device job (runs on the node inside fh-job.sbatch; submit it with
# tt-project/exabox/submit.sh ... --with tt-project/exabox/jobs/test_fh_batch.py). One model load, then many
# cells: 10Eros-Max as sulphur serves it, 1344x768, 9 steps. Per arm one cold generation, then one timed
# generation per seed and repeat. Settings (submit.sh --env K=V): FH_BATCH_ARMS (dense; also sol, sol@<tau>),
# FH_BATCH_SEEDS (0,1,2), FH_BATCH_REPS (1), FH_BATCH_FRAMES (158 = 6 s, 243 = 10 s), FH_BATCH_STEPS (9),
# FH_BATCH_CLIPS (1 = write <arm>_f<frames>_s<seed>.mp4), FH_BATCH_DRIVER (another driver file passed with
# --with; it must keep the rows file and the "fh-batch plan done: N of M" line), FH_SHARE_KERNELS (fh-h3-env.sh).
# Results: batch-rows.jsonl in the run folder, one line per finished cell with its stage times; clips in mp4/.
# Exit 0 = every cell done. Exit 75 = out of time with cells or kernels gained: submit.sh --repeat N runs the
# job again and the driver skips the cells already in the rows file. A job that finished no cell and compiled no
# kernels exits with pytest's code, so the repeat stops there. Log: h3-<job id>.log in the run folder.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[h3-batch] tree or weights not ready"; exit 3; }
export FH_BATCH_ARMS=${FH_BATCH_ARMS:-dense} FH_BATCH_SEEDS=${FH_BATCH_SEEDS:-0,1,2} FH_BATCH_REPS=${FH_BATCH_REPS:-1}
export FH_BATCH_FRAMES=${FH_BATCH_FRAMES:-158} FH_BATCH_STEPS=${FH_BATCH_STEPS:-9} FH_BATCH_CLIPS=${FH_BATCH_CLIPS:-1} FH_OUT FH_DEADLINE
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR; export TMPDIR HOME=$FH_OUT/home
DRV=$W/models/tt_dit/tests/models/minimax_h3/test_fh${SLURM_JOB_ID:-$$}_drive.py
SRC=$FH_OUT/${FH_BATCH_DRIVER:-test_fh_batch.py}
[ -r $SRC ] || { echo "[h3-batch] no $SRC in the run folder (submit with --with tt-project/exabox/jobs/test_fh_batch.py)"; exit 3; }
cp $SRC $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
cd $FH_OUT || exit 3
LOG=h3-${SLURM_JOB_ID:-$$}.log
rows() { cat batch-rows.jsonl 2>/dev/null | grep -c .; true; }
# kernel cache size in M, read for real. A du cut after 30 s on a cold file server printed 0, so "0 M -> 3161 M"
# passed for growth when nothing had changed (jobs 240329, 240668). The read before the job now runs beside
# the model load with no time cut; a size that could not be read is "?" and is never taken for growth.
kern() { du -sm $TT_METAL_CACHE 2>/dev/null | awk '{s = $1} END {print s + 0}'; }
K0F=$(mktemp); r0=$(rows); ( kern > $K0F.part && mv $K0F.part $K0F ) & KPID=$!
left=$((FH_DEADLINE - $(date +%s)))
echo "[h3-batch] arms=$FH_BATCH_ARMS seeds=$FH_BATCH_SEEDS reps=$FH_BATCH_REPS frames=$FH_BATCH_FRAMES host=$(hostname -s) commit=$(git -C $W rev-parse HEAD) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $left s, rows $r0, kernel cache $TT_METAL_CACHE" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|LTX_|FH_BATCH|FH_SHARE|PYTHONPATH)' | sort >> $LOG
# pytest's own timeout fires first so the device closes in the test's teardown; the hard stop is the backstop
timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 60)) "$DRV" -k test_fh_batch 2>&1 | tee -a $LOG; prc=${PIPESTATUS[0]}
echo "[h3-batch] pytest rc=$prc aiclk=$(fh_aiclk)" | tee -a $LOG
if command -v ffmpeg > /dev/null; then for mp4 in mp4/*.mp4; do [ -e "$mp4" ] && [ ! -e "${mp4%.mp4}_t3s.png" ] && ffmpeg -loglevel error -y -ss 3 -i "$mp4" -frames:v 1 "${mp4%.mp4}_t3s.png"; done; fi
md5sum mp4/*.mp4 2>/dev/null | tee -a $LOG
grep -oE 'fh-batch (model load|cold generation|row|plan|out of time).*' $LOG | tail -40
plan=$(grep -oE 'fh-batch plan done: [0-9]+ of [0-9]+' $LOG | tail -1); n=$(awk '{print $4}' <<<"$plan"); m=$(awk '{print $6}' <<<"$plan")
if [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" $LOG && ! grep -qE "^=+ .*(failed|error|skipped)" $LOG && [ -n "$m" ] && [ "$n" = "$m" ]; then echo "H3_BATCH_EXIT=0"; exit 0; fi
r1=$(rows); rc=${prc/#0/6}
timeout 60 tail --pid=$KPID -f /dev/null 2>/dev/null; kill $KPID 2>/dev/null
k0=$(cat $K0F 2>/dev/null); k1=$(timeout 60 du -sm $TT_METAL_CACHE 2>/dev/null | awk '{print $1 + 0}'); rm -f $K0F $K0F.part
grew=0; case ${k0:-x}${k1:-x} in *[!0-9]*) ;; *) [ "$k1" -le $((k0 + 50)) ] || grew=1;; esac
# the plan is open: run again only if this job finished cells, or ran out of time while the kernel cache grew
if [ "$r1" -gt "$r0" ]; then rc=75; elif [ "$(date +%s)" -ge $((FH_DEADLINE - 100)) ] && [ $grew = 1 ]; then rc=75; fi
echo "[h3-batch] plan open (pytest rc $prc; cells $r0 -> $r1 of ${m:-?}; kernel cache ${k0:-?} M -> ${k1:-?} M)$([ $rc = 75 ] && echo ': out of time with progress kept, run it again' || echo ': nothing finished in this job (no cell, no kernel growth), so it is not run again')" | tee -a $LOG
echo "H3_BATCH_EXIT=$rc"; exit $rc
