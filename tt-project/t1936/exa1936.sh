#!/bin/bash
# Task 1936, exabox job body: tt-project/exabox/submit.sh runs it as "bash job.sh" in the run folder, no arguments.
#   exa1936.sh [arms] [budget s]      through submit.sh: --env T1936X_ARMS=a,b  --env T1936X_BUDGET=<s>
# From run1936.sh, mode fast: ErosMax fast (v1t), the Momo start+end picture job, seeds 42-44, one process, the same
# driver (drive1936.py) and the same load-time switches as blx04.
# Tree: FH_TREE_DIR = trees/t1451 at ltx-rt 9ef37adb150f. blx04 renders on c43101b15110, whose base keeps the clip's
# colour in the full-size pass (MINIMAX_H3_REFINE_COLOR); 9ef37adb150f has no such key, so an arm of this job is read
# against this job's own base only.
# Wants in the run folder (--with): tt-project/t1936/box/drive1936.py, tt-project/t1936/unset.inc,
# /home/smarton/fasth3/data/t1912/in/home.png, /home/smarton/fasth3/data/t1912/in/prompt.txt.
# Reads and writes only under /data/smarton/fasth3: weights and converted leaves in t1451/, kernels in jit/t1451,
# results in <run folder>/out. The fetch skips files over 300 MB and a clip is 376 MB, so each saved clip is also cut
# into <run folder>/parts/<clip>.npy.part00.. with <clip>.npy.sha256 (join on the project host, in the fetched parts
# folder: cat <clip>.npy.part* > <clip>.npy; sha256sum -c <clip>.npy.sha256).
# A later job of the same run goes on in the same out folder: a saved clip is not rendered again.
# Time: this script ends 60 s before FH_DEADLINE (which is 45 s before the Slurm limit), or at start + budget when
# that is sooner; the driver starts no clip in the last 195 s of it.
# Exit: 0 every clip is saved and cut, 75 stopped or out of time with something added in this job (--repeat sends it
# again), 6 failed (also: out of time with nothing added, so a repeat does not loop), 3 a file is missing, 2 usage.
set -uo pipefail
START=$(date +%s); F=/data/smarton/fasth3; X=$F/t1451; SHA=9ef37adb150f7e27122c226bc8b5f9fa4fc021d4
ARMS=${1:-${T1936X_ARMS:-base,noise-lo,noise-hi,upscale-plain}}; BUDGET=${2:-${T1936X_BUDGET:-}}
RUN=${FH_OUT:-}; W=${FH_TREE_DIR:-}; FHD=${FH_DEADLINE:-}; J=${SLURM_JOB_ID:-$$}
say() { echo "T1936X: $*"; }
case $RUN in $F/?*) ;; *) say "FH_OUT '$RUN' is not a folder under $F"; exit 2 ;; esac
case $W in $F/trees/?*) ;; *) say "FH_TREE_DIR '$W' is not a tree under $F/trees"; exit 2 ;; esac
case $RUN$W in *..*) say "a path with '..': $RUN $W"; exit 2 ;; esac
case $FHD in '' | *[!0-9]*) say "FH_DEADLINE '$FHD' is not an epoch second"; exit 2 ;; esac
case $BUDGET in *[!0-9]*) say "budget '$BUDGET' is not a count of seconds"; exit 2 ;; esac
for a in ${ARMS//,/ }; do
  case $a in
    base | samp-euler-lcm | samp-lcm-euler | samp-lcm | noise-lo | noise-hi | upscale-plain | refine3 | noise-held | full) ;;
    *) say "unknown arm '$a'"; exit 2 ;;
  esac
done
E=$((FHD - 60)); [ -z "$BUDGET" ] || [ $((START + BUDGET)) -ge $E ] || E=$((START + BUDGET))
[ $((E - START)) -ge 420 ] || { say "only $((E - START)) s to the end of this job's time (420 at least)"; exit 2; }

T=$(basename $W); M=$F/models/minimax-h3; C=$X/dit_cache/minimax-h3
LEAF=$C/comfy_pruned_v1t_40222982712_resident_adaln/TP4_0_SP8_1_mesh4x8_bf16
for f in $RUN/drive1936.py $RUN/unset.inc $RUN/home.png $RUN/prompt.txt $W/pytest.ini $W/conftest.py \
    $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $F/trees/.$T.want $F/python_env/bin/python \
    $X/v1/v1t.safetensors $X/upscaler/upscaler.safetensors $LEAF/proj_in.weight.tensorbin $C/text_encoder \
    $M/transformer $M/text_encoder $M/vae $M/audio_vae; do
  [ -r $f ] || { say "missing $f"; exit 3; }
done
{ grep -qx "commit=$SHA" $F/trees/.$T.want && grep -qx "patch=none" $F/trees/.$T.want; } \
  || { say "tree $W is not at $SHA without a patch: $(tr '\n' ' ' < $F/trees/.$T.want)"; exit 3; }
# the converted leaf is named after the file's stem and size: another file here would be converted anew (92 G)
[ "$(stat -L -c %s $X/v1/v1t.safetensors)" = 40222982712 ] || { say "$X/v1/v1t.safetensors is not the 40222982712 B file of the leaf"; exit 3; }
O=$RUN/out
mkdir -p $O $RUN/parts $RUN/cwd $RUN/tmp $RUN/home || { say "cannot make the folders in $RUN"; exit 6; }
{ [ ! -e $RUN/cwd/ttnn ] && [ ! -e $RUN/cwd/tt_metal ] && [ ! -e $RUN/cwd/conftest.py ]; } || { say "$RUN/cwd holds a tree"; exit 3; }

source $RUN/unset.inc   # the same clean start as on blx04 (it also drops SLURM_JOB_ID: read above)
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HOME XDG_CACHE_HOME TT_METAL_RUNTIME_ROOT
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env HOME=$RUN/home
export LD_LIBRARY_PATH=$W/build_Release/lib TT_METAL_HOME=$W TT_METAL_CACHE=$F/jit/$T PYTHONDONTWRITEBYTECODE=1 TMPDIR=$RUN/tmp HF_HUB_OFFLINE=1
export MINIMAX_H3_MODEL_PATH=$M MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1
export TT_DIT_CACHE_DIR=$X/dit_cache H3_TRANSFORMER_FILE=$X/v1/v1t.safetensors H3_TRANSFORMER_LAYOUT=comfy_pruned
export MINIMAX_H3_LOWRES_UPSCALER=$X/upscaler/upscaler.safetensors H3_SOL_ATTN=0
export TT_DIT_HOST_WEIGHT_CACHE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=60 MINIMAX_H3_AUDIO_T_SHARD=0
export MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_SDPA_MM_FIDELITY=lofi H3_VAE_TILE_OVERLAP=32
DL=$((E - 120))
export PYTHONPATH=$W:$W/ttnn:$W/tools T1936_ROOT=$O T1936_IN=$RUN T1936_DEADLINE=$DL T1936_ARMS=$ARMS T1936_SEEDS=42,43,44

# what a job adds: saved clips, cut clips, kernel files (a job that adds none of them is not sent again)
prog() { echo "$(ls $O 2>/dev/null | grep -c '^done-.*\.json$') $(ls $RUN/parts 2>/dev/null | grep -c '\.sha256$') $(find $TT_METAL_CACHE -type f 2>/dev/null | wc -l)"; }
STOP=0; rc=0; RUNLOG=; rm -f $O/stop $O/failed; trap 'STOP=1; touch $O/stop' TERM INT
P0=$(prog)
say "job $J on $(hostname -s): arms $ARMS, tree $T $SHA, $((E - $(date +%s))) s to this job's end, saved/cut/kernel files $P0, $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
if [ ! -e $O/done ]; then
  cd $RUN/cwd || { say "no $RUN/cwd"; exit 6; }
  RUNLOG=$O/run-j$J.log; left=$((E - $(date +%s)))
  PYT="python -u -X faulthandler -m pytest -c $W/pytest.ini --rootdir=$W -p conftest -sv -p no:cacheprovider $RUN/drive1936.py -k test_t1936"
  # the test's own timeout 75 s before the end, the hard stop 40 s before it (20 s later for good)
  timeout --foreground -k 20 $((left - 40)) $PYT --timeout=$((left - 75)) > $RUNLOG 2>&1 &
  PID=$!; wait $PID; rc=$?
  while [ $rc -gt 128 ] && [ -e /proc/$PID ]; do wait $PID; rc=$?; done   # a signal ended the wait, not the test
  say "pytest rc $rc, rows $(cat $O/rows.jsonl 2>/dev/null | grep -c .), clips $(ls $O | grep -c '^frames-.*[0-9]\.npy$'), done=$([ -e $O/done ] && echo yes || echo no), log $RUNLOG"
  grep -n -m 3 -E "Error|FAILED|Traceback|refus" $RUNLOG | cut -c1-300
  tail -n 20 $RUNLOG | cut -c1-300
fi

# each saved clip in pieces the fetch takes; a clip cut once is left alone
src=0
for f in $O/frames-*-s[0-9]*.npy; do
  b=$(basename $f); d=${b#frames-}; d=$O/done-${d%.npy}.json
  { [ -e $d ] && [ ! -e $RUN/parts/$b.sha256 ]; } || continue
  { [ $STOP = 0 ] && [ $((E - $(date +%s))) -ge 60 ]; } || { src=75; break; }
  rm -f $RUN/parts/$b.part[0-9]*
  { split -b 190m -d $f $RUN/parts/$b.part && (cd $O && sha256sum $b) > $RUN/parts/$b.sha256.tmp \
    && mv $RUN/parts/$b.sha256.tmp $RUN/parts/$b.sha256; } || { say "the cut of $b failed"; src=6; break; }
done
P1=$(prog)
say "end after $(($(date +%s) - START)) s: saved/cut/kernel files $P0 -> $P1, cut rc $src, $((E - $(date +%s))) s left"
{ [ -e $O/failed ] || [ $src = 6 ]; } && exit 6
{ [ -e $O/done ] && [ $src = 0 ]; } && exit 0
late=0
{ [ -e $O/done ] || [ -e $O/stopped ] || [ $STOP = 1 ] || [ $rc = 0 ] || [ $rc = 124 ] || [ $rc = 137 ] || [ $rc = 143 ]; } && late=1
# a clip that ran into the test's own timeout (a cold kernel cache): the next job goes on with warm kernels
[ $late = 1 ] || { [ -n "$RUNLOG" ] && grep -qE 'Timeout >|\+\+\+ Timeout' $RUNLOG && late=1; }
[ $late = 1 ] || exit 6
[ "$P1" != "$P0" ] || { say "out of time and nothing added in this job (no clip, no cut, no kernel): not sent again"; exit 6; }
exit 75
