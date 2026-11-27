#!/bin/bash
# exa767.sh: t767's batched exabox device job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch).
# One run does every unit below, each kernel arm in its own pytest session on its own runtime root (the tree with
# the SDPA kernels dir swapped for kern/<arm>/kernels from --with kern767.tgz), all on one node. A job ends before
# FH_DEADLINE; units left over make it exit 75, and submit.sh --repeat runs it again (finished units are skipped).
# Units (T767_UNITS, in order; a unit that does not fit the time left is passed over for a later one):
#   ab10.<n> / ab6.<n>  one A/B pair at the 10 s / 6 s point: a base session, then one per arm, in ONE job (a pair
#                cut by the deadline is redone whole by the next job under that job's tag). Pair 1's base session
#                also runs gather, dense and kept:diag. Results: out_<arm>_<unit>_j<job>.
#   p10 / p6     stage profile of the prof arm (DRAM device profiler), CSV gzipped beside results.jsonl
#   ns:<arm>     nightly subset on an arm        nf:<arm>   the whole nightly sparse file on an arm, in chunks
# --with: kern767.tgz masks767.tgz test_t767_profile.py. --env: T767_UNITS, T767_ARMS (A/B arms beside base).
set -o pipefail
. $FH_BIN/fh-lib.sh
W=$FH_TREE_DIR; J=${SLURM_JOB_ID:-$$}
K=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
T=$W/tests/nightly/blackhole/sdpa
UNITS=${T767_UNITS:-ab10.1 ab10.2 ns:s2nc p10 ab6.1 ab6.2 p6 ns:s2f nf:s2nc}; ARMS=${T767_ARMS:-s2nc}
SPARSE=sparse:sol:t100s5l24,sparse:sol:s5l24,sparse:rand0.1,sparse:rand0.2,sparse:rand0.3
SUBSET="test_forced_passes or test_determinism or test_random_density or test_keep_all_matches_dense"
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so $FH_OUT/kern767.tgz $FH_OUT/masks767.tgz $FH_OUT/test_t767_profile.py; do
  [ -r $f ] || { echo "[t767] missing $f"; exit 3; }; done
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env LD_LIBRARY_PATH=$W/build_Release/lib
export PYTHONPATH=$W:$W/ttnn:$W/tools PYTHONDONTWRITEBYTECODE=1 T767_MASKS=$FH_OUT/masks
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $FH_OUT/home $FH_OUT/tmp $TMPDIR; export TMPDIR HOME=$FH_OUT/home
unset CI
cd $FH_OUT || exit 3
use=$(df --output=pcent / | tail -1 | tr -dc 0-9); [ "$use" -le 88 ] || { echo "[t767] / at ${use}%"; exit 5; }
use=$(df --output=pcent $FH_OUT | tail -1 | tr -dc 0-9); [ "$use" -le 95 ] || { echo "[t767] $FH_OUT at ${use}%"; exit 5; }
gb=$(timeout 60 du -sxBG $FH_OUT | cut -f1 | tr -dc 0-9); [ "${gb:-0}" -le 20 ] || { echo "[t767] $FH_OUT ${gb}G"; exit 5; }
[ -d kern ] || { mkdir kern.tmp && tar xzf kern767.tgz -C kern.tmp && mv kern.tmp kern; } || exit 3
[ -d masks ] || { mkdir masks.tmp && tar xzf masks767.tgz -C masks.tmp && mv masks.tmp masks; } || exit 3
DRV=$T/test_t767_j${J}_profile.py; cp test_t767_profile.py $DRV; trap 'rm -f $DRV; rm -rf $TMPDIR' EXIT
left() { echo $((FH_DEADLINE - $(date +%s))); }
log() { echo "[t767] $*" | tee -a $FH_OUT/exa767.log; }

root() {  # root <arm>: sets S (runtime root of symlinks into the tree + the arm's kernels) and the arm's JIT cache
  local n=$1 src=$W dst p e b parts h
  [ -d kern/$n/kernels ] || { log "no kernels for arm $n"; return 3; }
  S=$FH_OUT/tmp/snap/$n
  if [ ! -d $S/ttnn ]; then
    rm -rf $S.tmp; mkdir -p $S.tmp; dst=$S.tmp
    IFS=/ read -ra parts <<< "$K"
    for p in "${parts[@]}"; do
      for e in "$src"/* "$src"/.[!.]*; do
        [ -e "$e" ] || continue; b=$(basename "$e")
        [ "$b" = "$p" ] || [ "$b" = .git ] || ln -s "$e" "$dst/$b"
      done
      src=$src/$p; dst=$dst/$p; mkdir "$dst"
    done
    rmdir "$dst"; cp -r kern/$n/kernels "$dst"; mv $S.tmp $S
  fi
  h=$(cd kern/$n/kernels && find . -type f | sort | xargs md5sum | md5sum | cut -c1-10)
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$F/jit/t767_${n}_$h; mkdir -p $TT_METAL_CACHE
}

profenv() {  # profenv <arm>: the DRAM device profiler for prof* arms, off for the others
  unset TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY T767_PROF TT_METAL_PROFILER_DIR; CSV=
  case $1 in prof*)
    export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 T767_PROF=1 TT_METAL_PROFILER_DIR=$FH_OUT/tmp/profiler_$1
    unset TT_METAL_WATCHER TT_METAL_DPRINT_CORES TT_METAL_STREAMING_PROFILER TT_METAL_PROFILER_SYNC \
      TT_METAL_DEVICE_PROFILER_DISPATCH TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_KERNEL_PREWARM \
      TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE \
      TT_METAL_PROFILER_TRACE_TRACKING TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES TT_METAL_MEM_PROFILER
    CSV=$TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv; mkdir -p $TT_METAL_PROFILER_DIR/.logs; rm -f $CSV;;
  esac
}

py() {  # py <log> <pytest args...>: one pytest session; its timeout fires 60 s before the job's end; sets prc
  local lg=$1 lim=$(( $(left) - 60 )); shift
  timeout --foreground -k 10 $((lim + 35)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider \
    --timeout=$lim "$@" 2>&1 | tee -a $lg; prc=${PIPESTATUS[0]}
}

sess() {  # sess <arm> <rows:logical_n> <cases> <out name>: one timing session; 0 = every case has its row, 75 = out of time
  local n=$1 rows=$2 cases=$3 out=$FH_OUT/$4 t0=$(date +%s)
  root $n || return 3; profenv $n; mkdir -p $out
  export T767_LOGICAL_N=${rows#*:} T767_ROWS=${rows%:*} T767_CASES=$cases T767_OUT=$out T767_DEADLINE=$((FH_DEADLINE - 90))
  log "session arm=$n rows=$rows cases=$cases out=$4 left=$(left) s aiclk=$(fh_aiclk)"
  py $out/run.log -sv $DRV
  if [ -n "$CSV" ] && [ -s $CSV ]; then gzip -1 -c $CSV > $out/profile_log_device.csv.gz; rm -f $CSV; log "profiler CSV $(du -h $out/profile_log_device.csv.gz | cut -f1) gzipped"; fi
  log "session arm=$n out=$4 rc=$prc $(( $(date +%s) - t0 )) s"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

pair() {  # pair <unit> <rows:logical_n>: base, then every arm, in this job
  local u=$1 rows=$2 a
  sess base $rows "$([ ${u#*.} = 1 ] && echo gather,dense,kept:diag,)$SPARSE" out_base_${u}_j$J || return $?
  for a in $ARMS; do
    [ "$(left)" -ge 200 ] || return 75
    sess $a $rows $SPARSE out_${a}_${u}_j$J || return $?
  done
  echo j$J > done.$u
}

status() {  # status <pytest -vs log>: "<test id> <last status>" per test (pytest.ini runs with -s: the status may sit on a later line)
  awk 'function put(i, s) { if (i != "") st[i] = s }
    /^(PASSED|FAILED|ERROR) tests\/[^ ]+::/ { put($2, $1); next }
    /^tests\/[^ ]+::[^ ]+/ { cur = $1; if ($2 ~ /^(PASSED|FAILED|ERROR|SKIPPED)$/) put(cur, $2); next }
    /^(PASSED|FAILED|ERROR|SKIPPED)( |$)/ { put(cur, $1) }
    END { for (i in st) print i, st[i] }' "$1"
}

nightly() {  # nightly <unit> <arm> [<-k expression>]: nightly sparse tests, in chunks sized to the time left, until all ran
  local u=$1 n=$2 k=$3 d=$FH_OUT/nightly_${1/:/_} ids pt c t0 n0
  root $n || return 3; profenv $n; mkdir -p $d; touch $d/ran.txt
  if [ ! -s $d/ids.txt ]; then
    python -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider --collect-only -qqq $T/test_sparse_ring_sdpa.py ${k:+-k "$k"} 2> $d/collect.err | grep '::' > $d/ids.tmp
    [ -s $d/ids.tmp ] || { log "$u: no test ids collected"; tail -5 $d/collect.err; return 1; }
    mv $d/ids.tmp $d/ids.txt
  fi
  while :; do
    pt=$(cat $d/pt 2>/dev/null || echo 45); c=$(( ($(left) - 150) / pt )); [ $c -le 40 ] || c=40  # pt: s per test so far
    mapfile -t ids < <(grep -vxFf $d/ran.txt $d/ids.txt | head -$((c > 0 ? c : 1)))
    [ ${#ids[@]} -gt 0 ] || break
    [ $c -ge 1 ] || return 75
    t0=$(date +%s); n0=$(grep -c . $d/ran.txt)
    log "$u arm=$n: ${#ids[@]} tests from ${ids[0]} ($(grep -c . $d/ran.txt) of $(grep -c . $d/ids.txt) ran) left=$(left) s"
    ( cd $W && py $d/run.log "${ids[@]}" ); status $d/run.log | sort > $d/status.txt
    { cut -d' ' -f1 $d/status.txt; cut -d' ' -f1 $d/noresult.txt 2>/dev/null; } | sort -u > $d/ran.txt
    # a chunk that recorded nothing new (a hang or a crash at the first test) would loop: give that test up
    c=$(( $(grep -c . $d/ran.txt) - n0 )); echo $(( ( $(date +%s) - t0 ) * 13 / (10 * (c > 0 ? c : 1)) + 1 )) > $d/pt
    grep -qxF "${ids[0]}" $d/ran.txt || { echo "${ids[0]} NORESULT" >> $d/noresult.txt; echo "${ids[0]}" >> $d/ran.txt; }
  done
  log "$u arm=$n: $(grep -c PASSED $d/status.txt) passed, $(grep -cE 'FAILED|ERROR' $d/status.txt) failed, $(grep -c SKIPPED $d/status.txt) skipped, $(cat $d/noresult.txt 2>/dev/null | wc -l) without a result, of $(grep -c . $d/ids.txt)"
  ! grep -qE 'FAILED|ERROR' $d/status.txt && [ ! -s $d/noresult.txt ]
}

log "job $J host=$(hostname -s) tree=$(git -C $W rev-parse HEAD 2>/dev/null) units='$UNITS' arms='$ARMS' aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
pending=0
for u in $UNITS; do
  [ ! -e done.$u ] && [ ! -e fail.$u ] || continue
  case $u in ab*) need=$([ -e warm.${u%.*} ] && echo 280 || echo 400);; p*) need=170;; ns:*) need=200;; *) need=170;; esac
  [ "$(left)" -ge $need ] || { log "unit $u needs $need s, $(left) s left: later"; pending=1; continue; }
  case $u in
    ab10.*) pair $u 9600:73419; rc=$?;;
    ab6.*) pair $u 6144:48219; rc=$?;;
    p10) sess prof 9600:73419 sparse:sol:t100s5l24 out_prof_$u; rc=$?;;
    p6) sess prof 6144:48219 sparse:sol:t100s5l24,sparse:sol:s5l24,kept:diag out_prof_$u; rc=$?;;
    ns:*) nightly $u ${u#ns:} "$SUBSET"; rc=$?;;
    nf:*) nightly $u ${u#nf:}; rc=$?;;
    *) log "unknown unit $u"; rc=2;;
  esac
  case $u in ab*) touch warm.${u%.*};; esac
  if [ $rc = 0 ]; then touch done.$u; log "unit $u done"
  elif [ $rc = 75 ] || [ "$(left)" -lt 70 ]; then pending=1; log "unit $u ran out of time (rc $rc): the next job goes on"
  else  # a failure gets one more try in the next job
    echo "rc=$rc job=$J" >> try.$u
    if [ "$(grep -c . try.$u)" -ge 2 ]; then mv try.$u fail.$u; log "unit $u FAILED twice (rc $rc)"; else pending=1; log "unit $u failed rc=$rc: one more try"; fi
  fi
done
log "job $J ends: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] pending=$pending aiclk=$(fh_aiclk)"
[ $pending = 0 ] || { echo "T767_EXIT=75"; exit 75; }
if ls fail.* > /dev/null 2>&1; then echo "T767_EXIT=1"; exit 1; fi
echo "T767_EXIT=0"; exit 0
