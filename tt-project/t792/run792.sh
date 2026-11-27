#!/bin/bash
# t792 blx04 broker job: one VAE-only H3 decode arm (test_t792_vae.py), or the branch's own bitwise device test.
#   run792.sh arm <name> <wpc> <overlap> [chunks=14,9] [reps=3] [ref arm|-] [latents dir]
#   run792.sh bitwise | packed      (the branch's stub-decoder device tests)
#   run792.sh dump                  (test_t792_dump.py: 10Eros clips of 5 seeds at 243 frames, latents to $R/lat;
#                                    then, in the same model load and while time is left, the seam decodes below)
#   run792.sh host                  (test_t792_host.py, one model load: clip assembly after or beside the decode and
#                                    tile overlap 64 or 32, at 10 s and 6 s, on the box as it is: no load added)
#   run792.sh seam                  (test_t792_host.py: the latents in $R/lat decoded at overlap 64 and at 32, planes
#                                    to $R/out/seam/o64 and o32 for seam792.py)
#   A mode written <mode>@<sha> runs that commit instead of the one in COMMIT.t792.
# Code under test: the commit in COMMIT.t792, unpacked once to $R/snap/<sha> (conftest.py, pytest.ini, models/tt_dit),
# so a job never sees the worktree mid-edit. C++ and the rest of the Python tree are #764's build (worktrees/t764 at
# dd353bb06b04: the same C++ as ltx-rt f5a3c0431f34). Kernel cache: $R/jit, a copy-on-write copy of #764's.
# Output: $R/out/<name>/ (results.jsonl, run.log, planes/, done). A rerun resumes at the first clip length not done.
# Ends itself before 600 s (T792_BUDGET 570). Exit 0: done; 7: out of time, progress kept; else failed.
set -o pipefail
MODE=${1:?arm|bitwise|packed|dump|host|seam}; PIN=; case $MODE in *@*) PIN=${MODE#*@}; MODE=${MODE%%@*};; esac
R=/home/smarton/fasth3/data/t792; D=/home/smarton/fasth3/tt-metal/tt-project/t792
B=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764; G=/home/smarton/fasth3/tt-metal
T0=$(date +%s); END=$((T0 + ${T792_BUDGET:-570}))
# the device lint wants these two lines in the job script; blx04-submit.sh runs the same check before the submit
use=$(df --output=pcent /home | tail -1 | tr -dc 0-9); [ "$use" -le 93 ] || { echo "[t792] /home at ${use}%"; exit 5; }
gb=$(timeout 120 du -sxBG /home/smarton/fasth3/data | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 800 ] || { echo "[t792] ~/fasth3/data ${gb}G"; exit 5; }
git -C $B diff --quiet dd353bb06b04 -- models ttnn tt_metal || { echo "[t792] build tree $B differs from dd353bb06b04"; exit 3; }
[ -e $R/cpjit.done ] || { echo "[t792] kernel cache copy $R/jit not ready"; exit 3; }
SHA=${PIN:-$(cat $D/COMMIT.t792)}; [ -n "$SHA" ] || exit 3; S=$R/snap/$SHA
if [ ! -e $S/.ok ]; then
  rm -rf $S; mkdir -p $S && git -C $G archive $SHA conftest.py pytest.ini models/tt_dit | tar -x -C $S && touch $S/.ok || { echo "[t792] no snapshot of $SHA"; exit 3; }
fi
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$S:$B:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $MINIMAX_H3_MODEL_PATH/vae/config.json; do
  [ -r $f ] || { echo "[t792] missing $f"; exit 3; }; done
mkdir -p $R/tmp
T=$S/models/tt_dit/tests/models/minimax_h3
case $MODE in
  arm) NAME=${2:?name}; WPC=${3:?wpc}; OVERLAP=${4:?overlap}; CHUNKS=${5:-14,9}; REPS=${6:-3}; REF=${7:--}; LAT=${8:-}
    cp $D/test_t792_vae.py $T/test_t792_vae.py; SEL="$T/test_t792_vae.py -k test_t792";;
  bitwise) NAME=bitwise; PASSN=2; SEL="$T/test_stitch_device_minimax_h3.py -k test_batched_calls_match_one_wave_per_call_bitwise";;
  dump) NAME=dump; LAT=$R/lat; cp $D/test_t792_dump.py $D/test_t792_host.py $T/; SEL="$T/test_t792_dump.py -k test_t792_dump"
    export T792_SEAM=$R/out/seam
    export H3_TRANSFORMER_FILE=/home/smarton/models/10eros-max/10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors
    export H3_TRANSFORMER_LAYOUT=comfy_pruned MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
    export TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t648/dit_cache/eros  # #764's runs on this build loaded from it
    for f in $H3_TRANSFORMER_FILE $TT_DIT_CACHE_DIR; do [ -r $f ] || { echo "[t792] missing $f"; exit 3; }; done;;
  host) NAME=host; MARKS="o64.c14.idle o64.c9.idle o32.c14.idle o32.c9.idle"; export T792_HOSTS=idle T792_HOGS=0
    cp $D/test_t792_host.py $T/test_t792_host.py; SEL="$T/test_t792_host.py -k test_t792_host";;
  seam) NAME=seam; MARKS=seam; LAT=$R/lat
    ls $LAT/c*_s*.pt > /dev/null 2>&1 || { echo "[t792] no latents in $LAT"; exit 3; }
    cp $D/test_t792_host.py $T/test_t792_host.py; SEL="$T/test_t792_host.py -k test_t792_host";;
  packed) NAME=packed; PASSN=1; SEL="$T/test_stitch_device_minimax_h3.py -k test_packed_spare_columns_match_one_chunk_per_wave_bitwise";;
  *) echo "[t792] bad mode $MODE"; exit 3;; esac
OUT=$R/out/$NAME; mkdir -p $OUT/home; cd $OUT || exit 3
[ -e done ] && { echo "[t792] $NAME: already done"; echo "T792_EXIT=0"; exit 0; }
left=$((END - $(date +%s))); A0=$(date +%s)
echo "[t792] $* host=$(hostname) code=$SHA build=$(git -C $B rev-parse HEAD) $(date -u '+%F %T') UTC" | tee -a run.log
( export HOME=$OUT/home T792_OUT=$OUT T792_DEADLINE=$((END - 150))
  [ $MODE = arm ] && export T792_WPC=$WPC T792_OVERLAP=$OVERLAP T792_CHUNKS=$CHUNKS T792_REPS=$REPS
  [ $MODE = arm ] && [ "$REF" != - ] && export T792_REF=$R/out/$REF
  [ -n "$LAT" ] && export T792_LATENTS=$LAT
  env | grep -E '^(MINIMAX|TT_|HF_|H3_|T792|PYTHONPATH)' | sort >> run.log
  timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -sv -p no:cacheprovider \
    --timeout=$((left - 15)) $SEL 2>&1 | tee run.last.log; exit ${PIPESTATUS[0]} ); prc=$?
cat run.last.log >> run.log
RC=6
if [ $MODE = dump ]; then
  [ -e $R/out/seam/done.seam ] && touch $R/out/seam/done
  if [ "$prc" = 0 ] && [ $(ls $LAT/c*_s*.pt 2>/dev/null | wc -l) -ge 5 ]; then touch done; RC=0; elif [ "$prc" = 0 ]; then RC=7; fi
elif [ -n "$MARKS" ]; then
  ok=1; for m in $MARKS; do [ -e done.$m ] || ok=0; done
  if [ "$prc" = 0 ] && [ $ok = 1 ]; then touch done; RC=0
  elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; fi
elif [ $MODE != arm ]; then
  [ "$prc" = 0 ] && grep -qE "^=+ $PASSN passed" run.last.log && { touch done; RC=0; }
else
  ok=1; for c in ${CHUNKS//,/ }; do [ -e done.c$c.r$REPS ] || ok=0; done
  if [ "$prc" = 0 ] && [ $ok = 1 ]; then touch done; RC=0
  elif [ "$prc" = 0 ] && grep -qE "^=+ 1 passed" run.last.log; then RC=7; fi
fi
# a slow first run on cold kernel caches ends in pytest's timeout: the compiled kernels stay, a rerun goes on
if [ $RC = 6 ] && [ $(($(date +%s) - A0)) -ge 150 ] && { [ "$prc" = 124 ] || [ "$prc" = 137 ] || grep -qE 'Timeout >[0-9.]+s|\+\+ Timeout \+\+' run.last.log; }; then RC=7; fi
echo "[t792] $NAME rc=$prc exit=$RC rows=$(cat results.jsonl 2>/dev/null | wc -l) s=$(($(date +%s) - A0))" | tee -a run.log
echo "T792_EXIT=$RC"; exit $RC
