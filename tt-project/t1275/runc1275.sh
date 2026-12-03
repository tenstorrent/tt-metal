#!/bin/bash
# t1275 job C: tt-metal main at its own default load line (dynamic length and FSDP from the preset: the driver passes no
# bucket_denoise), job 514's request and start noise, one clip, one model load. A scripted copy of t1257/runm1257.sh.
# $1 = main's commit, $2 = budget in s (at most 570), or "check". The FSDP transformer leaf is on no disk: the driver
# converts it in memory and writes nothing large.
# T1275_COLLECT=1: CPU only, imports and names. Carries no disk check (device-lint does that before the submit).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1275; D=$(cd "$(dirname "$0")" && pwd)
SHA=${1:?commit}; BUDGET=${2:-570}; START=$(date +%s)
die() { echo "T1275 main: $*"; echo "T1275_EXIT=3"; exit 3; }
MB=$P/worktrees/t1205-main
[ "$(cat $P/t1205/build1205.done 2>/dev/null)" = 0 ] || die "main's build is not marked done"
[ "$(cat $P/t1205/COMMIT.build 2>/dev/null)" = "$SHA" ] || die "main's build is of another commit"
[ "$(git -C $MB rev-parse HEAD 2>/dev/null)" = "$SHA" ] || die "main's build tree is at another commit"
[ -z "$(git -C $MB status --porcelain --untracked-files=no -- models ttnn tt_metal 2>/dev/null)" ] || die "main's build tree has edits"
[ -e $MB/ttnn/ttnn/_ttnn.so ] && [ -e $MB/build_Release/lib/_ttnncpp.so ] || die "main's build has no libraries"
W=$R/tree-main-${SHA:0:12}
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "no copy of main's tree at $W"
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$MB/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$MB PYTHONPATH=$W:$MB/ttnn:$MB/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit-main
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
M=/home/smarton/models/minimax-h3; export MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache-main
A=/home/smarton/models/lightx2v-h3-turbo/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors
C=$R/dit_cache-main/minimax-h3
NEED="$W/pytest.ini $W/models/tt_dit/tests/models/minimax_h3 $D/drive_mainc1275.py $R/frames/ex4-first.png $R/frames/ex4-last.png
 $R/cases.json $M/transformer_ref $M/text_encoder $M/vae $M/audio_vae $M/tokenizer $A
 $C/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json"
for f in $NEED; do [ -e "$f" ] || die "missing $f"; done
O=$R/out/mainc-fp-d
if [ "${T1275_COLLECT:-}" = 1 ]; then
  DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_mainc1275_collect.py
  cp $D/drive_mainc1275.py $DRV || die "cannot place the driver"; rc=0
  (cd $R/tmp && T1275_ROOT=$R/tmp/collect T1275_DEADLINE=0 python -m pytest -c $W/pytest.ini --rootdir=$W -q \
    -p no:cacheprovider --collect-only "$DRV" -k test_t1275c 2>&1 | tail -n 15) || rc=$?
  rm -f $DRV; exit $rc
fi
if [ "$BUDGET" = check ]; then echo "T1275 main: inputs ok"; exit 0; fi
[ "$BUDGET" -le 570 ] || die "budget $BUDGET over 570"
mkdir -p $O || die "cannot make $O"; rm -f $O/done $O/stopped
OUT=$O/batch; mkdir -p $OUT/home; cd $OUT || die "cannot enter $OUT"
END=$((START + BUDGET))
export HOME=$OUT/home T1275_ROOT=$O T1275_SHA=$SHA T1275_DEADLINE=$((END - 30)) T1275_JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}
export T1275_FIRST=$R/frames/ex4-first.png T1275_LAST=$R/frames/ex4-last.png T1275_CASES=$R/cases.json T1275_ADAPTER=$A
export T1275_NOISE=3a79a1344335e8ff T1275_NOISE_AUDIO=8ec790e85d6999d8 T1275_NOISE_COND=bb5ae374fa281492
DRV=$W/models/tt_dit/tests/models/minimax_h3/drive_mainc1275_job.py
cp $D/drive_mainc1275.py $DRV || die "cannot place the driver"
trap 'rm -f $DRV; echo "$T1275_JOB mainc $(( $(date +%s) - START ))" >> $R/out/boxtime.txt' EXIT  # seconds on the box, for the 30-minute cap
left=$((END - $(date +%s)))
echo "T1275 main: start job ${T1275_JOB:-?} tree ${SHA:0:12}"
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider \
  --timeout=$((left - 15)) "$DRV" -k test_t1275c 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
ok=0; grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log && [ $prc = 0 ] && ok=1
if [ $ok = 1 ] && [ -e $O/done ]; then echo "T1275_EXIT=0"; exit 0; fi
cut=0; grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log \
  && ! grep -aqE '[0-9]+ error' run.last.log && cut=1
if [ $ok = 1 ] || [ $cut = 1 ] || [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
  echo "T1275_EXIT=7 (pytest rc $prc, cut by its timeout $cut)"; exit 7
fi
echo "T1275_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1275 main:' run.last.log | head -1 | cut -c1-300)"
[ $prc != 0 ] || prc=6; echo "T1275_EXIT=$prc"; exit $prc
