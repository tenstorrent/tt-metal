#!/bin/bash
# t871 blx04 broker job (coordinator update "Continue", 11-27): the device proof of the row-max cut and the unprofiled
# op rows. No profiler. An arm is a runtime root of its own (prep871.sh made them, CPU only) with its own JIT cache:
#   rt = ltx-rt's host libraries (worktree t764's build) + ltx-rt's kernels
#   c1 = worktree t871's build (commit 1's host C++) + commit 1's kernels (b3470869ad5, main's #66705)
#   c2 = the same build + commit 2's kernels (5911b3c5ec6, the row-max cut)
# Units in order (T871_UNITS), each with a marker $R/ab/done.<unit>, so a later job skips what is finished:
#   growth.c2 growth.c1    test_row_max_growth[pooled|kept_only] through test_t871_growth.py: growth/growth.jsonl, *.pt
#   tim.rt tim.c1 tim.c2   test_t840_profile.py at the 10 s shape (9600 rows, Sol mask step 5 layer 24, and dense):
#                          out_<arm>/results.jsonl
#   ids                    the ids of ids871.txt on c2: ids/status.txt
# The job ends itself before 600 s. Units left: exit 75 (T871_AB_LEFT= names them). A unit that failed twice gets
# fail.<unit> and the job exits 1 once nothing else is left.
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd)
P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t871; A=${T871_AB:-$R/ab}
TD=tests/nightly/blackhole/sdpa
JEND=$(( $(date +%s) + 570 )); J=${TT_JOB_ID:-$$}; LD0=${LD_LIBRARY_PATH:-}
source /home/smarton/fasth3/tt-metal/python_env/bin/activate
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp HOME=$R/home
export T767_MASKS=$R/masks T767_ROWS=9600 T767_LOGICAL_N=73419 T767_CASES=sparse:sol:s5l24,dense
unset CI TT_METAL_DEVICE_PROFILER T767_PROF TT_METAL_PROFILER_DIR TT_METAL_WATCHER
mkdir -p $R/tmp $R/home $A/growth $A/ids || exit 3
[ -r $T767_MASKS/f243/mask_sol_step5_layer24.npz ] || { echo "[t871] no mask"; exit 3; }
trap 'exit 143' TERM INT
left() { echo $((JEND - $(date +%s))); }
log() { echo "[t871] $*" | tee -a $A/ab871.log; }

root() {  # root <arm>: W (the arm's built tree), S (its runtime root, also the pytest root and the cwd), its JIT cache
  case $1 in rt) W=$P/worktrees/t764;; *) W=$P/worktrees/t871;; esac
  S=$R/snap/$1
  [ -r $S/$TD/test_t871_profile.py ] && [ -r $W/ttnn/ttnn/_ttnn.so ] && [ -r $W/build_Release/lib/_ttnncpp.so ] \
    || { log "arm $1: no runtime root or no build"; return 3; }
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$R/jit_$1
  export LD_LIBRARY_PATH=$W/build_Release/lib${LD0:+:$LD0} PYTHONPATH=$S:$W:$W/ttnn:$W/tools
  mkdir -p $TT_METAL_CACHE; cd $S
}

py() {  # py <log> <cap s> <pytest args...>: one pytest session that ends at least 20 s before the job does; sets prc
  local lg=$1 lim=$(( $(left) - 20 )); [ $lim -le $2 ] || lim=$2; shift 2
  timeout --foreground -k 10 $((lim + 10)) python -u -m pytest -c $S/pytest.ini --rootdir=$S -p no:cacheprovider \
    --timeout=$lim "$@" 2>&1 | tee -a $lg; prc=${PIPESTATUS[0]}
}

growth() {  # growth <arm>: both ids, the op's output saved; the verdict is in growth.jsonl (result, md5, pcc_ref)
  local a=$1 n
  root $a || return 3
  export T871_OUT=$A/growth T871_ARM=$a
  py $A/growth/run.$a.log 240 -sv $TD/test_t871_growth.py
  n=$(grep -c "\"arm\": \"$a\"" $A/growth/growth.jsonl 2>/dev/null)
  log "growth arm=$a rc=$prc rows=${n:-0}: $(grep "\"arm\": \"$a\"" $A/growth/growth.jsonl 2>/dev/null | tail -2 | cut -c1-300 | tr '\n' ' ')"
  [ "$prc" = 0 ] && [ "${n:-0}" -ge 2 ]
}

tim() {  # tim <arm>: one timing session; 0 = every case has its row, 75 = cases left
  local a=$1 out=$A/out_$1 t0=$(date +%s) lim
  root $a || return 3; mkdir -p $out
  lim=$(( $(left) - 20 )); [ $lim -le 300 ] || lim=300
  export T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  py $out/run.log 300 -sv $TD/test_t871_profile.py
  log "tim arm=$a rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null) errors=$(grep -c . $out/errors.jsonl 2>/dev/null) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

status() {  # status <pytest -sv log>: "<test id> <last status>" per test (with -s the status may sit on a later line)
  awk 'function put(i, s) { if (i != "") st[i] = s }
    /^(PASSED|FAILED|ERROR) tests\/[^ ]+::/ { put($2, $1); next }
    /^tests\/[^ ]+::[^ ]+/ { cur = $1; if ($2 ~ /^(PASSED|FAILED|ERROR|SKIPPED)$/) put(cur, $2); next }
    /^(PASSED|FAILED|ERROR|SKIPPED)( |$)/ { put(cur, $1) }
    END { for (i in st) print i, st[i] }' "$1"
}

ids() {  # the ids of ids871.txt on c2, in chunks sized to the time left; a later job goes on with the ones not run
  local d=$A/ids pt c n0 t0 ids
  root c2 || return 3; touch $d/ran.txt
  sed "s#^#$TD/test_sparse_ring_sdpa.py::#" $D/ids871.txt > $d/ids.txt
  while :; do
    pt=$(cat $d/pt 2>/dev/null || echo 40); c=$(( ($(left) - 90) / pt ))
    mapfile -t ids < <(grep -vxFf $d/ran.txt $d/ids.txt | head -$((c > 0 ? c : 1)))
    [ ${#ids[@]} -gt 0 ] || break
    [ $c -ge 1 ] && [ "$(left)" -ge 150 ] || return 75
    t0=$(date +%s); n0=$(grep -c . $d/ran.txt)
    log "ids: ${#ids[@]} tests from ${ids[0]} ($n0 of $(grep -c . $d/ids.txt) ran) left=$(left) s"
    py $d/run.log 500 -sv "${ids[@]}"; status $d/run.log | sort > $d/status.txt
    { cut -d' ' -f1 $d/status.txt; cut -d' ' -f1 $d/noresult.txt 2>/dev/null; } | sort -u > $d/ran.txt
    # a chunk that recorded nothing new (a hang or a crash at its first test) would loop: give that test up
    c=$(( $(grep -c . $d/ran.txt) - n0 )); echo $(( ( $(date +%s) - t0 ) * 13 / (10 * (c > 0 ? c : 1)) + 1 )) > $d/pt
    grep -qxF "${ids[0]}" $d/ran.txt || { echo "${ids[0]} NORESULT" >> $d/noresult.txt; echo "${ids[0]}" >> $d/ran.txt; }
  done
  log "ids: $(grep -c PASSED $d/status.txt) passed, $(grep -cE 'FAILED|ERROR' $d/status.txt) failed, $(grep -c SKIPPED $d/status.txt) skipped, $(cat $d/noresult.txt 2>/dev/null | wc -l) without a result, of $(grep -c . $d/ids.txt)"
  ! grep -qE 'FAILED|ERROR' $d/status.txt && [ ! -s $d/noresult.txt ]
}

log "job $J host=$(hostname -s) $(date -u '+%F %T') UTC load=$(cut -d' ' -f1-3 /proc/loadavg)"
miss=
for u in ${T871_UNITS:-growth.c2 growth.c1 tim.rt tim.c1 tim.c2 ids}; do
  [ ! -e $A/done.$u ] && [ ! -e $A/fail.$u ] || continue
  case $u in
    growth.*) need=120;;
    tim.*) need=110; [ -e $R/jit_${u#tim.}/warm ] || need=200;;   # an arm's first session compiles its kernels
    *) need=150;;
  esac
  if [ "$(left)" -lt $need ]; then miss="$miss $u"; continue; fi
  t0=$(date +%s)
  case $u in growth.*) growth ${u#growth.};; tim.*) tim ${u#tim.};; ids) ids;; *) log "unknown unit $u"; false;; esac; r=$?
  log "unit $u rc=$r $(( $(date +%s) - t0 )) s, $(left) s left"
  if [ $r = 0 ]; then
    echo j$J > $A/done.$u; case $u in tim.*) touch $R/jit_${u#tim.}/warm;; esac
  elif [ $r = 75 ] || [ "$(left)" -lt 30 ]; then miss="$miss $u"
  else  # a failure gets one more try, in a later job
    echo "rc=$r job=$J" >> $A/try.$u
    if [ "$(grep -c . $A/try.$u)" -ge 2 ]; then mv $A/try.$u $A/fail.$u; else miss="$miss $u"; fi
  fi
done
log "job $J ends: done [$(cd $A && ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(cd $A && ls fail.* 2>/dev/null | tr '\n' ' ')] left [${miss# }]"
echo "T871_AB_LEFT=${miss# }"
[ -z "$miss" ] || { echo "T871_AB_EXIT=75"; exit 75; }
if ls $A/fail.* > /dev/null 2>&1; then echo "T871_AB_EXIT=1"; exit 1; fi
echo "T871_AB_EXIT=0"; exit 0
