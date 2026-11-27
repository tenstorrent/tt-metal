#!/bin/bash
# fh792.sh: exabox device job script for tt-project/exabox/submit.sh (runs on the node inside fh-job.sbatch).
# One batched VAE-only H3 decode job (test_t792_host.py): one model load, clip assembly after or beside the decode,
# idle and loaded host, tile overlap 64 and 32, at 10 s and 6 s; then the branch's stub device test of the
# spare-column packing. Needs neither the transformer nor the text encoder.
# Submit: submit.sh <a built tree's worktree at the branch's base> tt-project/t792/fh792.sh --time 10 --repeat 3 \
#   --with <t792-snap.tar: git archive <sha> conftest.py pytest.ini models/tt_dit> --with tt-project/t792/test_t792_host.py \
#   --env T792_SHA=<sha>
# The commit under test is unpacked to the job's own /tmp folder and put before the tree on PYTHONPATH: the shared
# tree is never written, C++ is the tree's build. Blocks done are marked in the run folder, so a rerun resumes.
# Exit 0: every block done and the stub test passed; 75: out of time, progress kept (run again); else failed.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W=$FH_TREE_DIR; fh_h3_env $W || { echo "[t792] tree or weights not ready"; exit 3; }
TMPDIR=/tmp/fh-$USER-${SLURM_JOB_ID:-$$}; mkdir -p $FH_OUT/home $TMPDIR/snap; export TMPDIR HOME=$FH_OUT/home
trap 'rm -rf $TMPDIR' EXIT
S=$TMPDIR/snap; T=$S/models/tt_dit/tests/models/minimax_h3
for f in $FH_OUT/t792-snap.tar $FH_OUT/test_t792_host.py $MINIMAX_H3_MODEL_PATH/vae/config.json; do
  [ -r $f ] || { echo "[t792] missing $f"; exit 3; }; done
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "[t792] / at ${use}%"; exit 5; }
use=$(df --output=pcent $FH_OUT | tail -1 | tr -dc 0-9); [ "$use" -le 95 ] || { echo "[t792] $FH_OUT at ${use}%"; exit 5; }
gb=$(timeout 60 du -sxBG $FH_OUT | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t792] $FH_OUT ${gb}G"; exit 5; }
tar -xf $FH_OUT/t792-snap.tar -C $S && cp $FH_OUT/test_t792_host.py $T/ || { echo "[t792] snapshot did not unpack"; exit 3; }
export PYTHONPATH=$S:$PYTHONPATH
cd $FH_OUT || exit 3
LOG=t792-${SLURM_JOB_ID:-$$}.log; mkdir -p $TT_METAL_CACHE
echo "[t792] host=$(hostname -s) code=${T792_SHA:-?} tree=$(git -C $W rev-parse HEAD) cores=$(nproc) $(free -g | awk '/^Mem/{print "mem=" $2 "G avail=" $7 "G"}') load=$(cut -d' ' -f1-3 /proc/loadavg) aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC" | tee $LOG
env | grep -E '^(MINIMAX|TT_|HF_|H3_|T792|PYTHONPATH)' | sort >> $LOG
run() {  # run <pytest selection...>: pytest's own timeout fires first so the device closes in the test's teardown
  local left=$((FH_DEADLINE - $(date +%s)))
  timeout --foreground -k 10 $((left - 25)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
    --timeout=$((left - 60)) "$@" 2>&1 | tee run.last.log; local prc=${PIPESTATUS[0]}
  cat run.last.log >> $LOG; return $prc
}
blocks_left() { local n=0 m; for m in o64.c14.idle o64.c14.loaded o64.c9.idle o64.c9.loaded o32.c14.idle o32.c9.idle; do [ -e done.$m ] || n=$((n + 1)); done; echo $n; }
prc=0
if [ "$(blocks_left)" != 0 ]; then
  export T792_OUT=$FH_OUT T792_DEADLINE=$((FH_DEADLINE - 150))
  run $T/test_t792_host.py -k test_t792_host; prc=$?
  [ $prc = 0 ] && ! grep -qE "^=+ 1 passed" run.last.log && prc=6
fi
if [ $prc = 0 ] && [ ! -e done.packed ] && [ $((FH_DEADLINE - $(date +%s))) -gt 200 ]; then
  run $T/test_stitch_device_minimax_h3.py -k test_packed_spare_columns_match_one_chunk_per_wave_bitwise; prc=$?
  [ $prc = 0 ] && grep -qE "^=+ 1 passed" run.last.log && touch done.packed
  [ $prc = 0 ] && [ ! -e done.packed ] && prc=6
fi
echo "[t792] pytest rc=$prc blocks left=$(blocks_left) packed=$([ -e done.packed ] && echo done || echo no) rows=$(wc -l < results.jsonl 2>/dev/null || echo 0) aiclk=$(fh_aiclk)" | tee -a $LOG
grep -E 'T792 (warm|row|out of time)' $LOG | sed 's/^.*| *//' | cut -c1-260 | tail -70
if [ $prc != 0 ]; then echo "T792_EXIT=$prc"; exit $prc; fi
if [ "$(blocks_left)" = 0 ] && [ -e done.packed ]; then echo "T792_EXIT=0"; exit 0; fi
echo "[t792] out of time with progress kept: run it again" | tee -a $LOG; echo "T792_EXIT=75"; exit 75
