#!/bin/bash
# Task #1205, arm M, one blx04 broker job from the tt-metal main build (worktrees/t1205-main): one model load, the
# first+last-frame clip of case ex4, seed 44 (mode e) and, if named, the start-frame clip (mode a), from the pictures the
# ltx-rt clips use (drive_main1205.py); then main's decode of the ltx-rt clip's final latent rows, if they are there.
#   runm1205.sh <main commit> <mlx> <budget seconds <= 570 | check> <plan: ex4s-n243-f4-e-s44[,ex4s-n243-f4-a-s44]> [more clips | -]
# The start noise to match is read from the ltx-rt clips' records (out/lxh, and #1205's for mode a), where they exist.
# From tt-project/t1108/run1108.sh. No file of main's is edited: the driver is copied in as an extra test file and
# removed again. Kernels: $R/jit-main (a copy of task 1122's main cache). Converted leaves of #1060 are read through
# links; a transformer with no leaf is converted in memory. Ends by itself before the 600 s job limit.
# Exit 0 = the clip is there; 7 = out of time, the next job goes on; 3 = an input is missing; else the pytest code.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1205; D=$(cd "$(dirname "$0")" && pwd)
W=$P/worktrees/t1205-main; C60=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3
SHA=${1:?commit}; LABEL=${2:?label}; BUDGET=${3:-570}; PLAN=${4:-ex4s-n243-f4-e-s44}; OPT=${5:--}; START=$(date +%s)
die() { echo "T1205 main: $*"; echo "T1205_EXIT=3"; exit 3; }
case $LABEL in mlx) ;; *) die "unknown label $LABEL" ;; esac
[ "$BUDGET" = check ] || [ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
MODEL=${LABEL#m}; T=$P/t1205
FRAMES=243; MODES=
[ "$OPT" = - ] || PLAN="$PLAN,$OPT"
for c in ${PLAN//,/ }; do case $c in ex4s-n243-f4-[ae]-s44) m=${c#ex4s-n243-f4-}; MODES="${MODES:+$MODES,}${m%-s44}" ;; *) die "unknown clip $c" ;; esac; done
[ "$(cat $T/build1205.done 2>/dev/null)" = 0 ] || die "the build of $W is not done clean"
[ "$(cat $T/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "the build is of $(cat $T/COMMIT.build 2>/dev/null), not $SHA"
[ "$(git -C $W rev-parse HEAD)" = "$SHA" ] || die "$W is not at $SHA"
[ -z "$(git -C $W status --porcelain --untracked-files=no -- models ttnn tt_metal)" ] || die "$W has edits under models, ttnn or tt_metal"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$W/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$W PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit-main
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 TT_DIT_CACHE_DIR=$R/dit_cache-main
M=/home/smarton/models/minimax-h3; A=/home/smarton/models/lightx2v-h3-turbo
NEED="$W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $D/drive_main1205.py $R/frames/ex4-first.png $R/frames/ex4-last.png $R/cases.json
  $M/transformer/diffusion_pytorch_model.safetensors.index.json $M/text_encoder $M/vae $M/audio_vae $M/tokenizer
  $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
case $LABEL in
  mhf) NEED="$NEED $A/minimax_h3_hyperflow_8step_v1.0.safetensors" ;;
  mlx) NEED="$NEED $A/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors" ;;
esac
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
mkdir -p $R/tmp $R/jit-main $R/out $R/dit_cache-main/minimax-h3 || die "cannot write under $R"
# #1108's converted leaves (made by this main commit), read through links
for leaf in $C60/*; do
  [ -d "$leaf" ] || continue
  [ -e "$R/dit_cache-main/minimax-h3/$(basename $leaf)" ] || ln -s "$leaf" "$R/dit_cache-main/minimax-h3/$(basename $leaf)" || die "cannot link $leaf"
done
O=$R/out/$LABEL
export T1205_FRAME=$R/frames/ex4-first.png T1205_END=$R/frames/ex4-last.png T1205_CASES=$R/cases.json T1205_FRAMES=$FRAMES T1205_PLAN=$MODES
if [ "${T1205_COLLECT:-}" = 1 ]; then  # CPU only: the driver's imports and names, no device opened
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1205_${LABEL}_collect.py
  cp $D/drive_main1205.py $DRV; rc=0
  (cd $R/tmp && T1205_ROOT=$R/tmp/collect-main T1205_LABEL=$MODEL T1205_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider --collect-only "$DRV" -k test_t1205) || rc=$?
  rm -f $DRV; exit $rc
fi
noise() { [ -s "$1" ] && python -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["noise_sha256"][0]["video"])' "$1" 2>/dev/null; }
H=${T1205_HLABEL:-lxh}
T1205_NOISE_E=$(noise $R/out/$H/$H-ex4s-n243-f4-e-s44.json); T1205_NOISE_A=$(noise $R/out/$H/$H-ex4s-n243-f4-a-s44.json)
[ -n "$T1205_NOISE_A" ] || T1205_NOISE_A=$(noise /home/smarton/fasth3/data/t1160/out/lx243/lx243-ex4s-n243-f4-a-s44.json)
T1205_XROWS=; for m in e a; do x=$R/out/$H/$H-ex4s-n243-f4-$m-s44.rows.npy; [ -s "$x" ] && T1205_XROWS="${T1205_XROWS:+$T1205_XROWS,}$H-$m=$x"; done
[ "${T1205_NOXDEC:-}" = 1 ] && T1205_XROWS=
export T1205_NOISE_E T1205_NOISE_A T1205_XROWS T1205_NOISE=$T1205_NOISE_E
if [ "$BUDGET" = check ]; then echo "T1205 check ok: main $LABEL at ${SHA:0:12}, clips $MODES, start noise to match e=${T1205_NOISE_E:-none yet} a=${T1205_NOISE_A:-none}, cross-decode ${T1205_XROWS:-none}, kernels $(ls $TT_METAL_CACHE | wc -l) entries"; exit 0; fi
mkdir -p $O || die "cannot write $O"
rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "no $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1205_ROOT=$O T1205_LABEL=$MODEL T1205_SHA=$SHA T1205_DEADLINE=$((END - 30))
export T1205_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_main1205_${LABEL}_job.py
cp $D/drive_main1205.py $DRV || die "cannot copy the driver"
trap 'rm -f $DRV' EXIT
left=$((END - $(date +%s)))
echo "T1205 main: $LABEL from ${SHA:0:12}, $FRAMES frames, $left s left, job ${T1205_JOB:-none}, $(date '+%F %T %Z')"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1205 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
echo "T1205 main: pytest rc $prc ok $ok clips $(ls $O/*.json 2>/dev/null | grep -c .) done $([ -e $O/done ] && echo yes || echo no) stopped $(cat $O/stopped 2>/dev/null | cut -c1-120)"
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1205_EXIT=0"; exit 0; fi
# pytest's own timeout cutting the one test is out of time too (job 007: cut in the first clip's audio decode while its
# kernels compiled; what a job compiles stays in the JIT cache, so the next job goes on from there)
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then echo "T1205_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7; fi
echo "T1205_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1205 main:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6
echo "T1205_EXIT=$prc"; exit $prc
