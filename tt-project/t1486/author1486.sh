#!/bin/bash
# FastH3 task 1486, ON the lane box yyz2-d35u08, inside one lane job: one 10 s cell of the author's Flash bench test
# (pshah/hyperflow-flash 4bf18ea1f153, his file unedited, his pytest id, dense as committed, his 3 timed calls after
# 1 warm call). Box version of tt-project/t1473/run1473.sh, with the plugin plug1486.py (plug1473.py plus the
# read-only chip telemetry of task 1500). The lane passes no arguments, so it is started through a1.sh, a2.sh, a3.sh:
#   BOX1467=yyz2-d35u08 bash tt-project/t1467/start1467.sh own TAG 570 t1486/a1.sh
# which gives T1467_T, T1467_JOB, T1467_JOBDIR and T1467_DEADLINE (job start + 510 s).
#   author1486.sh <use case: 1 from text | 2 first keyframe | 3 first + last keyframe>
# It calls no reset, opens the device only through his test, and writes only under $T/out/t1486/author,
# $T/cache/dit-author, $T/cache/jit-author and the job folder (author.log). It ends by itself before T1467_DEADLINE.
# Exit 0: the cell has its timed runs. 7: stopped on time, send the same script again (it goes on from his jsonl,
# the tensors of the weight leaf already written and the kernel cache). 3: refused, inputs missing. Other: failed.
# Switches, files beside this script: telem-off-author = no chip telemetry; soft-dense = a timed run that compiled
# programs is recorded with its misses and his assert is not raised (as in task 1473; say so in the rows).
# The telemetry also stays off while $T/out/t1486/author/out/dense/side/telem.suspect is on disk: the plugin leaves
# it when a job dies while the sampler attaches, and this script writes it when pytest dies by a native crash with
# the sampler on. Remove the file to try the sampler again.
# t1666 guard: this body still has the old trap (`trap true TERM HUP INT`), not the stop path of commit 610bb9728a6a,
# so a stopped job may leave the device open. It is not ported: port it by tt-project/t1658/PORT-STOPPATH.md (the
# port removes this guard) before a job runs it or a new chain copies it.
echo "$(basename "$0"): refused, this body still has the old trap (no stop path): port it by tt-project/t1658/PORT-STOPPATH.md"; exit 3
set -o pipefail
START=$(date +%s)
UC=${1:-}; ARM=dense; DUR=10
SHA=4bf18ea1f1538661292cdb6167b1870b8fb50eb4; BBASE=87a83b29395dbb034cbc227508fc5d83e6b2232f
T=${T1467_T:-}; JOB=${T1467_JOB:-}; J=${T1467_JOBDIR:-}; DL=${T1467_DEADLINE:-}
die() { echo "T1486_REFUSED $*"; exit 3; }
case $UC in 1 | 2 | 3) ;; *) die "use case '$UC' is not 1, 2 or 3" ;; esac
[ -n "$T" ] && [ -n "$JOB" ] && [ -n "$J" ] && [ -d "$J" ] || die "T1467_T, T1467_JOB or T1467_JOBDIR is not set: this runs only inside a lane job"
case $DL in '' | *[!0-9]*) die "T1467_DEADLINE '$DL' is not a time in seconds" ;; esac
echo "T1486 author1486 use case=$UC arm=$ARM durations=$DUR job=$JOB commit=${SHA:0:12} left=$((DL - START)) s $(TZ=America/Los_Angeles date '+%H:%M:%S PST')"
D=$T/tasks/t1486; B=$T/main-${BBASE:0:12}; W=$T/tree-${SHA:0:12}; M=$T/models/minimax-h3; F=$T/models/flash
IN=$T/in1486; R=$T/out/t1486/author; LC=$T/cache/dit/minimax-h3; AC=$T/cache/dit-author; JIT=$T/cache/jit-author
TEST=$W/models/tt_dit/tests/models/minimax_h3/test_bench_flash_minimax_h3.py
[ -e $T/DONE-mcheck ] || die "the staging of the build and of his tree is not finished (no $T/DONE-mcheck)"
[ "$(cat $W/COMMIT 2>/dev/null)" = "$SHA" ] || die "tree copy $W is not $SHA"
bh=$(git -C $B rev-parse HEAD 2>/dev/null) # no answer (no git, or git refuses the folder) is not a refusal: DONE-mcheck stands for the staging
[ -z "$bh" ] || [ "$bh" = $BBASE ] || die "build tree $B is at $bh, not $BBASE"
for f in $T/venv/bin/python $B/ttnn/ttnn/_ttnn.so $B/build_Release/lib/_ttnncpp.so $B/build_Release/lib/libtt_metal.so \
  $B/runtime/sfpi/compiler/bin/riscv-tt-elf-g++ $TEST $W/pytest.ini $W/conftest.py \
  $W/models/tt_dit/tests/models/minimax_h3/common_av.py $W/models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py \
  $M/text_encoder $M/vae $M/audio_vae $M/tokenizer $T/DONE-flash-fl2va_bf16 $F/fl2va_bf16/config.json \
  $IN/assets/ex4.txt $IN/assets/ex4-first.png $IN/assets/ex4-last.png $IN/cases.json $LC/text_encoder $D/plug1486.py; do
  [ -e "$f" ] || die "missing $f"
done
O=$R/out/$ARM; SIDE=$O/side; OUT=$O/batch
runs_on_file() { local n; n=$(grep -ac "\"use_case\": $UC, \"duration\": $DUR," $O/bench/fl2va.jsonl 2>/dev/null); echo "${n:-0}"; }
have=$(runs_on_file)
if [ "$have" -ge 3 ]; then echo "T1486 done already use case=$UC durations=$DUR: $have timed runs on file, nothing started"; exit 0; fi
left=$((DL - $(date +%s)))
[ $left -ge 90 ] || { echo "T1486 more to do use case=$UC: only $left s left before the lane's deadline, nothing started"; exit 7; }

# This arm's own caches. Every lane leaf but the transformer ones gets a folder of its own here, with links to the
# lane's finished sub-leaves (those with cache_dict.json, which his code only reads): whatever his code has to
# write, it writes here and never into the lane's cache. His transformer leaf is written here by the plugin.
mkdir -p $AC/minimax-h3 $JIT $R/tmp $O/bench $SIDE $OUT/home || die "cannot make the folders under $R, $AC or $JIT"
for l in $AC/minimax-h3/transformer*; do [ ! -L "$l" ] || die "$l is a link: his transformer leaf must be this arm's own"; done
links=0; own=0
for leaf in $LC/*/; do
  name=$(basename "$leaf")
  case $name in transformer* | '*') continue ;; esac
  [ ! -L $AC/minimax-h3/$name ] || rm -f $AC/minimax-h3/$name
  mkdir -p $AC/minimax-h3/$name || die "cannot make $AC/minimax-h3/$name"
  for sub in $LC/$name/*/; do
    s=$(basename "$sub"); dst=$AC/minimax-h3/$name/$s
    [ "$s" != '*' ] || continue
    if [ -f $LC/$name/$s/cache_dict.json ]; then
      if [ -L $dst ] || [ ! -e $dst ]; then ln -sfn $LC/$name/$s $dst && links=$((links + 1)); else own=$((own + 1)); fi
    elif [ -L $dst ]; then
      rm -f $dst # the lane's sub-leaf is not finished: through a link his code would write into the lane's cache
    fi
  done
done
echo "T1486 caches: $links finished lane sub-leaves linked under $AC/minimax-h3, $own kept as this arm's own; transformer leaf and kernel cache ($JIT) are this arm's own"

export PATH=$T/venv/bin:$PATH LANG=C.UTF-8
export LD_LIBRARY_PATH=$B/build_Release/lib
export TT_METAL_HOME=$B PYTHONPATH=$D:$W:$B/ttnn:$B/tools PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HF_HUB_OFFLINE=1
export TT_METAL_CACHE=$JIT
unset CI SLURM_JOB_ID LTX_TRACED
for v in $(env | grep -oE '^(H3_|MINIMAX_H3_|TT_DIT_|LTX_EXPORT_)[A-Za-z0-9_]*'); do unset "$v"; done
export MINIMAX_H3_MODEL_PATH=$M TT_DIT_CACHE_DIR=$AC MINIMAX_H3_FLASH_PATH=$F
export H3_BENCH_ASSETS=$IN/assets H3_BENCH_CASES=$IN/cases.json H3_BENCH_OUT=$O/bench H3_BENCH_DURATIONS=$DUR H3_BENCH_USE_CASES=$UC
export T1473_ARM=$ARM T1473_SIDE=$SIDE T1473_SPARSITY=0.9
[ -e $D/soft-$ARM ] && export T1473_SOFT=1 || export T1473_SOFT=0
export T1486_TELEM=1; why=
[ ! -e $D/telem-off-author ] || { T1486_TELEM=0; why="switched off by $D/telem-off-author"; }
[ -e $D/telem-on-author ] || { T1486_TELEM=0; why="off unless $D/telem-on-author exists (the sampler is unproven with a live device on main's build; a crash would stop the series)"; }
[ -e $D/telem1500.py ] || { T1486_TELEM=0; why="no $D/telem1500.py"; }
[ ! -e $SIDE/telem.suspect ] || { T1486_TELEM=0; why="$SIDE/telem.suspect is left by an earlier job ($(head -c 80 $SIDE/telem.suspect | tr -d '\n')); remove it to try the sampler again"; }
[ $T1486_TELEM = 1 ] || echo "T1486_TELEM off: $why"
cd $OUT || die "no $OUT"
export HOME=$OUT/home T1473_DEADLINE=$((DL - 20)) T1473_JOB=$JOB
echo "T1486 job=$JOB build=${bh:-not read} soft=$T1473_SOFT telem=$T1486_TELEM runs on file=$have load at start: $(cut -d' ' -f1-3 /proc/loadavg) | $(uptime)"
printf '{"kind": "uptime-start", "arm": "%s", "job": "%s", "durations": "%s", "uc": %s, "load": "%s", "at": "%s"}\n' $ARM "$JOB" $DUR $UC "$(cut -d' ' -f1-3 /proc/loadavg)" "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')" >> $SIDE/uptime.jsonl
# The plugin stops by itself 20 s before the lane's deadline; TERM 13 s and KILL 3 s before it are the backstop.
# (His test carries its own timeout mark, which pytest-timeout reads before --timeout: the option is a second backstop only.)
trap 'true' TERM HUP INT
left=$((DL - $(date +%s)))
timeout --foreground -k 10 $((left - 13)) $T/venv/bin/python -u -m pytest -c $W/pytest.ini --rootdir=$W -sv -p no:cacheprovider -p plug1486 \
  --timeout=$((left - 16)) "$TEST::test_flash_bench" > $J/author.log 2>&1
prc=$?
# A native crash with the sampler on (rc 128 + ILL, ABRT, BUS, FPE or SEGV): the next jobs run without it.
case $prc in 132 | 134 | 135 | 136 | 139) [ $T1486_TELEM != 1 ] || [ -e $SIDE/telem.suspect ] || echo "$JOB pytest rc $prc with the sampler on" > $SIDE/telem.suspect ;; esac
cp $J/author.log run.last.log 2>/dev/null || : > run.last.log
cat run.last.log >> run.log
printf '{"kind": "uptime-end", "arm": "%s", "job": "%s", "durations": "%s", "uc": %s, "load": "%s", "at": "%s", "pytest_rc": %s}\n' $ARM "$JOB" $DUR $UC "$(cut -d' ' -f1-3 /proc/loadavg)" "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST')" $prc >> $SIDE/uptime.jsonl
grep -aiE 'firmware bundle|aiclk|clock|[0-9] ?MHz' run.last.log | grep -avE 'T1473|T1486' | cut -c1-240 | sort -u | head -12 > $SIDE/box.$JOB.txt
grep -aE 'denoise breakdown|program cache misses' run.last.log | cut -c1-300 >> $SIDE/breakdown.txt
grep -aE '^T1473 |^T1486_TELEM' run.last.log | cut -c1-260 | tail -n 16
echo "T1486 load at end: $(cut -d' ' -f1-3 /proc/loadavg) pytest rc=$prc used=$(($(date +%s) - START)) s, $((DL - $(date +%s))) s before the lane's deadline; runs on file for use case $UC: $(runs_on_file)"
if [ $prc = 0 ] && grep -aqE '(^|[^0-9])1 passed' run.last.log && ! grep -aqE '[0-9]+ (failed|error|skipped)' run.last.log; then
  echo "T1486 done use case=$UC arm=$ARM durations=$DUR"; exit 0
fi
if [ $prc = 7 ] || { [ -e $SIDE/stopped ] && case $prc in 2 | 124 | 130 | 137 | 143) true ;; *) false ;; esac; }; then
  echo "T1486 more to do use case=$UC arm=$ARM durations=$DUR: $(head -c 300 $SIDE/stopped 2>/dev/null)"; exit 7
fi
case $prc in 124 | 137 | 143) echo "T1486 more to do use case=$UC arm=$ARM durations=$DUR: cut by the script's own time limit (rc $prc)"; exit 7 ;; esac
echo "T1486_PYTEST_FAIL rc=$prc first error: $(grep -anE 'Error|FAILED|Traceback|refus|T1473_' run.last.log | head -1 | cut -c1-300)"
tail -20 run.last.log | cut -c1-300
[ $prc = 0 ] && exit 6
exit $prc
