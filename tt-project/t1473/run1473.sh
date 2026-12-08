#!/bin/bash
# Task 1473: one blx04 broker job of the author's Flash bench test (pshah/hyperflow-flash, his file unedited,
# his pytest id), for one arm and one set of clip lengths. Ends itself before the job's 600 s limit.
#   run1473.sh <commit> <sparse|dense> <budget s, at most 570 | check | collect> <durations, e.g. 10>
# Exit 0: every cell of these lengths has its timed runs. Exit 7: more to do, the next job goes on from his jsonl.
set -o pipefail
START=$(date +%s)
SHA=${1:?commit}; ARM=${2:?arm}; BUDGET=${3:?budget}; DUR=${4:?durations}
echo "T1473 run1473 arm=$ARM durations=$DUR budget=$BUDGET commit=${SHA:0:12} $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
die() { echo "T1473_REFUSED $*"; exit 3; }
case $ARM in sparse | dense) ;; *) die "arm $ARM" ;; esac
case $BUDGET in check | collect) ;; *) [ "$BUDGET" -le 570 ] 2>/dev/null || die "budget $BUDGET over 570" ;; esac
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t1473; D=$(cd "$(dirname "$0")" && pwd)
G=/home/smarton/fasth3/tt-metal; W=/home/smarton/fasth3/data/t1445/tree-${SHA:0:12}; B=$P/worktrees/t1419-main
C60=/home/smarton/fasth3/data/t1108/dit_cache/minimax-h3; BBASE=87a83b29395dbb034cbc227508fc5d83e6b2232f
F=/home/smarton/fasth3/data/flash; M=/home/smarton/models/minimax-h3
TEST=$W/models/tt_dit/tests/models/minimax_h3/test_bench_flash_minimax_h3.py
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "tree copy $W is not $SHA"
[ "$(cat $P/t1419/build1419.done 2>/dev/null)" = 0 ] || die "main build not done"
[ "$(cat $P/t1419/COMMIT.build 2>/dev/null)" = $BBASE ] || die "main build is not $BBASE"
[ "$(git -C $B rev-parse HEAD)" = $BBASE ] || die "build tree moved"
[ -z "$(git -C $B status --porcelain --untracked-files=no -- ttnn tt_metal)" ] || die "build tree edited"
for f in $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $TEST $W/pytest.ini $W/conftest.py \
  $W/models/tt_dit/tests/models/minimax_h3/common_av.py $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py \
  $M/text_encoder $M/vae $M/audio_vae $M/tokenizer $C60/text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP/cache_dict.json \
  $F/DONE-fl2va $F/fl2va_bf16/config.json $R/assets/ex4.txt $R/assets/ex4-first.png $R/assets/ex4-last.png $R/cases.json \
  $R/dit_cache/minimax-h3/text_encoder $R/jit $D/plug1473.py; do
  [ -e "$f" ] || die "missing $f"
done
source /home/smarton/fasth3/tt-metal/python_env/bin/activate || die "no python_env"
export LD_LIBRARY_PATH=$B/build_Release/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TT_METAL_HOME=$B PYTHONPATH=$D:$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$R/jit
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$R/dit_cache MINIMAX_H3_FLASH_PATH=$F
O=$R/out/$ARM; SIDE=$O/side; OUT=$O/batch
export H3_BENCH_ASSETS=$R/assets H3_BENCH_CASES=$R/cases.json H3_BENCH_OUT=$O/bench H3_BENCH_DURATIONS=$DUR H3_BENCH_USE_CASES=1,2,3
export T1473_ARM=$ARM T1473_SIDE=$SIDE T1473_SPARSITY=0.9
[ -e $D/soft-$ARM ] && export T1473_SOFT=1 || export T1473_SOFT=0
mkdir -p $R/tmp $O/bench $SIDE $OUT/home
if [ $BUDGET = check ]; then echo "T1473 check ok arm=$ARM durations=$DUR"; exit 0; fi
cd $OUT || die "no $OUT"
if [ $BUDGET = collect ]; then
  T1473_SIDE=$R/tmp/collect-side python -m pytest -c $W/pytest.ini --rootdir=$W -q -p no:cacheprovider -p plug1473 --collect-only ${T1473_COLLECT_ARCH:+--tt-arch $T1473_COLLECT_ARCH} "$TEST::test_flash_bench" 2>&1 | grep -aE "T1473|Function|collected|rror" | tail -15
  exit ${PIPESTATUS[0]}
fi
END=$((START + BUDGET)); export HOME=$OUT/home T1473_DEADLINE=$((END - 30))
JOB=${TT_DEVICE_MCP_JOB_TAG%%-*}; export T1473_JOB=${JOB:-none}
echo "T1473 job=$T1473_JOB soft=$T1473_SOFT load at start: $(cut -d' ' -f1-3 /proc/loadavg) | $(uptime)"
printf '{"kind": "uptime-start", "arm": "%s", "job": "%s", "durations": "%s", "load": "%s", "at": "%s"}\n' $ARM "$T1473_JOB" $DUR "$(cut -d' ' -f1-3 /proc/loadavg)" "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')" >> $SIDE/uptime.jsonl
left=$((END - $(date +%s)))
timeout --foreground -k 10 $((left - 5)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider -p plug1473 \
  --timeout=$((left - 15)) "$TEST::test_flash_bench" 2>&1 | tee run.last.log | tee -a run.log
prc=${PIPESTATUS[0]}
printf '{"kind": "uptime-end", "arm": "%s", "job": "%s", "durations": "%s", "load": "%s", "at": "%s", "pytest_rc": %s}\n' $ARM "$T1473_JOB" $DUR "$(cut -d' ' -f1-3 /proc/loadavg)" "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')" $prc >> $SIDE/uptime.jsonl
grep -aiE 'firmware bundle|aiclk|clock|[0-9] ?MHz' run.last.log | grep -av 'T1473' | cut -c1-240 | sort -u | head -12 > $SIDE/box.$T1473_JOB.txt
grep -aE 'denoise breakdown|program cache misses' run.last.log | cut -c1-300 >> $SIDE/breakdown.txt
echo "T1473 load at end: $(cut -d' ' -f1-3 /proc/loadavg) pytest rc=$prc used=$(($(date +%s) - START)) s"
if [ $prc = 0 ] && grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log; then
  echo "T1473 done arm=$ARM durations=$DUR"; exit 0
fi
if [ $prc = 7 ] || { [ -e $SIDE/stopped ] && case $prc in 2 | 124 | 130 | 137 | 143) true ;; *) false ;; esac; }; then
  echo "T1473 more to do arm=$ARM durations=$DUR: $(head -c 300 $SIDE/stopped 2>/dev/null)"; exit 7
fi
case $prc in 124 | 137 | 143) echo "T1473 more to do arm=$ARM durations=$DUR: cut by the job's own time limit (rc $prc)"; exit 7 ;; esac
echo "T1473_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1473_' run.last.log | head -1 | cut -c1-300)"
tail -20 run.last.log | cut -c1-300
[ $prc = 0 ] && exit 6
exit $prc
