#!/bin/bash
# exa871.sh: t871's exabox device job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): the sparse ring
# SDPA call at the 10 s point, unprofiled, on ltx-rt's tip, after commit 1 (main's 72f1222b6c4 picked) and after
# commit 2 (the row-max cut), every arm on one node; then the new row-max growth test on the kernels without and
# with the cut (outputs saved for a bit compare, plus two mutants of the rescale); then the op's CI subset on the
# landing head's kernels. Adapted from tt-project/t840/exa840.sh without its profiler parts.
# Trees: FH_TREE_DIR = t871 (both commits; commit 1 changes host C++), FH_TREE2_DIR = ltx-rt's op (t764tip,
# f5a3c0431f34: the same C++ and kernels as the tip 98bac7b10f3). An arm is a tree plus the sdpa kernel folder from
# --with kern871.tgz (<arm>/sdpa), in its own pytest session on its own runtime root (mkroot840.py) and JIT cache.
# Arms: rt (tree 2, tip kernels); on tree 1: c1 (commit 1 kernels), c2 (commit 2 = head kernels), nors (c2 whose
# rescale never fires), nor2 (c2 whose second row-max round never runs).
# Units (T871_UNITS, in order; up to 3 passes; one that does not fit the time left is passed over for a later one):
#   t1      timings, arms in the order rt c1 c2      t2       timings again, order c2 c1 rt
#   growth  test_row_max_growth on c1 c2 nors nor2   nightly  the ids of ids871.txt on c2
# A job ends before FH_DEADLINE; units left over make it exit 75 and submit.sh --repeat runs it again (finished
# sessions are skipped). --with: kern871.tgz masks767.tgz test_t840_profile.py mkroot840.py test_t871_growth.py
# ids871.txt.
set -o pipefail
. $FH_BIN/fh-lib.sh
W1=$FH_TREE_DIR; W2=$FH_TREE2_DIR; J=${SLURM_JOB_ID:-$$}
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
TD=tests/nightly/blackhole/sdpa
UNITS=${T871_UNITS:-t1 t2 growth nightly}; ROWS=9600:73419
CASES=${T871_CASES:-sparse:sol:s5l24,dense}  # dense: unchanged by both commits, so its row shows what differs between sessions
[ -n "$W2" ] || { echo "[t871] no second tree"; exit 3; }
for f in $W1/ttnn/ttnn/_ttnn.so $W1/build_Release/lib/_ttnncpp.so $W2/ttnn/ttnn/_ttnn.so $W2/build_Release/lib/_ttnncpp.so \
  $FH_OUT/kern871.tgz $FH_OUT/masks767.tgz $FH_OUT/test_t840_profile.py $FH_OUT/mkroot840.py \
  $FH_OUT/test_t871_growth.py $FH_OUT/ids871.txt; do
  [ -r $f ] || { echo "[t871] missing $f"; exit 3; }; done
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env PYTHONDONTWRITEBYTECODE=1 T767_MASKS=$FH_OUT/masks
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $FH_OUT/home $FH_OUT/tmp $TMPDIR; export TMPDIR HOME=$FH_OUT/home
# /data is short of inodes: the kernel arms, their runtime roots and the JIT caches live on the node's own disk; it
# is kept for the repeat job (exit 75) and removed otherwise.
L=/tmp/fh-$USER-$(basename $FH_OUT); mkdir -p $L || exit 3
unset CI TT_METAL_DEVICE_PROFILER T767_PROF
cd $FH_OUT || exit 3
[ -d $L/kern ] || { rm -rf "${L:?}/kern.tmp"; mkdir $L/kern.tmp && tar xzf kern871.tgz -C $L/kern.tmp && mv $L/kern.tmp $L/kern; } || exit 3
[ -d masks ] || { mkdir masks.tmp && tar xzf masks767.tgz -C masks.tmp && mv masks.tmp masks; } || exit 3
DN=test_t871_j${J}_profile.py; GN=test_t871_j${J}_growth.py
trap 'rc=$?; rm -f $W1/$TD/$DN $W2/$TD/$DN $W1/$TD/$GN; rm -rf "${TMPDIR:?}"; [ $rc = 75 ] || rm -rf "${L:?}"' EXIT
trap 'exit 143' TERM INT
left() { echo $((FH_DEADLINE - $(date +%s))); }
log() { echo "[t871] $*" | tee -a $FH_OUT/exa871.log; }

root() {  # root <arm>: sets W (the arm's tree), S (its runtime root) and the JIT cache
  local n=$1 h
  case $n in rt*) W=$W2;; *) W=$W1;; esac
  [ -d $L/kern/$n/sdpa ] || { log "no kernels for arm $n"; return 3; }
  S=$L/snap/$n; mkdir -p $L/snap
  if [ ! -d $S/ttnn ]; then
    rm -rf "${S:?}.tmp"; python3 $FH_OUT/mkroot840.py $W $S.tmp "$KS=$L/kern/$n/sdpa" && mv $S.tmp $S || { log "no runtime root for $n"; return 3; }
  fi
  h=$(cd $L/kern/$n && find . -type f | sort | xargs md5sum | md5sum | cut -c1-10)
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$L/jit/t871_${n}_$h
  export LD_LIBRARY_PATH=$W/build_Release/lib PYTHONPATH=$W:$W/ttnn:$W/tools
  mkdir -p $TT_METAL_CACHE
}

py() {  # py <log> <cap s> <pytest args...>: one pytest session; its timeout fires at least 60 s before the job's end; sets prc
  local lg=$1 cap=$2 lim=$(( $(left) - 60 )); shift 2
  [ $lim -le $cap ] || lim=$cap
  timeout --foreground -k 10 $((lim + 35)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider \
    --timeout=$lim "$@" 2>&1 | tee -a $lg; prc=${PIPESTATUS[0]}
}

sess() {  # sess <arm> <cases> <out name> <cap s>: one timing session; 0 = every case has its row, 75 = cases left, 1 = it failed
  local n=$1 cases=$2 out=$FH_OUT/$3 cap=$4 t0=$(date +%s) lim
  root $n || return 3; mkdir -p $out; cp $FH_OUT/test_t840_profile.py $W/$TD/$DN
  lim=$(( $(left) - 60 )); [ $lim -le $cap ] || lim=$cap
  export T767_LOGICAL_N=${ROWS#*:} T767_ROWS=${ROWS%:*} T767_CASES=$cases T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "session arm=$n tree=$(basename $W) cases=$cases out=$3 lim=$lim s left=$(left) s aiclk=$(fh_aiclk)"
  py $out/run.log $cap -sv $W/$TD/$DN
  log "session arm=$n out=$3 rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null) errors=$(grep -c . $out/errors.jsonl 2>/dev/null) aiclk=$(fh_aiclk)"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

tim() {  # tim <pass> <arms in order>: one timing session per arm; an arm whose session finished is skipped
  local p=$1 a r
  for a in $2; do
    [ ! -e done.tim$p.$a ] || continue
    [ "$(left)" -ge 200 ] || return 75
    sess $a $CASES out_${a}_$p 420; r=$?
    [ $r = 0 ] || return $r
    echo j$J > done.tim$p.$a
  done
}

growth() {  # growth <arms>: the growth test per arm: its two ids, the op's output saved (growth/<arm>-<id>.pt, growth.jsonl)
  local a d=$FH_OUT/growth n
  mkdir -p $d
  for a in $1; do
    [ ! -e $d/done.$a ] || continue
    [ "$(left)" -ge 240 ] || return 75
    root $a || return 3; cp $FH_OUT/test_t871_growth.py $W/$TD/$GN
    export T871_OUT=$d T871_ARM=$a
    log "growth arm=$a left=$(left) s aiclk=$(fh_aiclk)"
    ( cd $W && py $d/run.$a.log 300 -sv $TD/$GN ); n=$(grep -c "\"arm\": \"$a\"" $d/growth.jsonl 2>/dev/null)
    log "growth arm=$a rows=${n:-0}: $(grep "\"arm\": \"$a\"" $d/growth.jsonl 2>/dev/null | cut -c1-400 | tr '\n' ' ')"
    case $a in
      c1|c2) [ "${n:-0}" -ge 2 ] || return 1;;  # the two real arms must give both rows
      *) [ "${n:-0}" -ge 2 ] || echo "{\"arm\": \"$a\", \"result\": \"no result (a hang or a crash; pytest rc ${prc:-?})\"}" >> $d/growth.jsonl;;
    esac
    echo j$J > $d/done.$a
  done
}

status() {  # status <pytest -vs log>: "<test id> <last status>" per test (pytest.ini runs with -s: the status may sit on a later line)
  awk 'function put(i, s) { if (i != "") st[i] = s }
    /^(PASSED|FAILED|ERROR) tests\/[^ ]+::/ { put($2, $1); next }
    /^tests\/[^ ]+::[^ ]+/ { cur = $1; if ($2 ~ /^(PASSED|FAILED|ERROR|SKIPPED)$/) put(cur, $2); next }
    /^(PASSED|FAILED|ERROR|SKIPPED)( |$)/ { put(cur, $1) }
    END { for (i in st) print i, st[i] }' "$1"
}

nightly() {  # nightly <arm>: the tests named in ids871.txt, in chunks of at most 9 minutes, until all ran (as t767's exa767.sh)
  local n=$1 d=$FH_OUT/nightly ids pt c t0 n0 m
  root $n || return 3; mkdir -p $d; touch $d/ran.txt
  if [ ! -s $d/ids.txt ]; then
    ( cd $W && python -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider --collect-only -qqq $TD/test_sparse_ring_sdpa.py 2> $d/collect.err ) | grep '::' > $d/all.txt
    awk -F'::' 'NR == FNR { want[$0] = 1; next } ($2 in want)' $FH_OUT/ids871.txt $d/all.txt > $d/ids.tmp
    m=$(grep -c . $FH_OUT/ids871.txt)
    [ "$(grep -c . $d/ids.tmp)" = "$m" ] || { log "nightly: $(grep -c . $d/ids.tmp) of $m names collected ($(grep -c . $d/all.txt) ids in the file)"; tail -5 $d/collect.err; return 1; }
    mv $d/ids.tmp $d/ids.txt
  fi
  while :; do
    pt=$(cat $d/pt 2>/dev/null || echo 45); c=$(( ($(left) - 150) / pt )); m=$(( 540 / pt ))  # pt: s per test so far
    [ $c -le $m ] || c=$m
    mapfile -t ids < <(grep -vxFf $d/ran.txt $d/ids.txt | head -$((c > 0 ? c : 1)))
    [ ${#ids[@]} -gt 0 ] || break
    [ $c -ge 1 ] || return 75
    t0=$(date +%s); n0=$(grep -c . $d/ran.txt)
    log "nightly arm=$n: ${#ids[@]} tests from ${ids[0]} ($n0 of $(grep -c . $d/ids.txt) ran) left=$(left) s"
    ( cd $W && py $d/run.log 600 -sv "${ids[@]}" ); status $d/run.log | sort > $d/status.txt
    { cut -d' ' -f1 $d/status.txt; cut -d' ' -f1 $d/noresult.txt 2>/dev/null; } | sort -u > $d/ran.txt
    # a chunk that recorded nothing new (a hang or a crash at the first test) would loop: give that test up
    c=$(( $(grep -c . $d/ran.txt) - n0 )); echo $(( ( $(date +%s) - t0 ) * 13 / (10 * (c > 0 ? c : 1)) + 1 )) > $d/pt
    grep -qxF "${ids[0]}" $d/ran.txt || { echo "${ids[0]} NORESULT" >> $d/noresult.txt; echo "${ids[0]}" >> $d/ran.txt; }
  done
  log "nightly arm=$n: $(grep -c PASSED $d/status.txt) passed, $(grep -cE 'FAILED|ERROR' $d/status.txt) failed, $(grep -c SKIPPED $d/status.txt) skipped, $(cat $d/noresult.txt 2>/dev/null | wc -l) without a result, of $(grep -c . $d/ids.txt)"
  ! grep -qE 'FAILED|ERROR' $d/status.txt && [ ! -s $d/noresult.txt ]
}

log "job $J host=$(hostname -s) tree1=$(basename $W1) $(git -C $W1 rev-parse --short HEAD 2>/dev/null) tree2=$(basename $W2) $(git -C $W2 rev-parse --short HEAD 2>/dev/null) units='$UNITS' aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
for pass in 1 2 3; do
  pending=0
  for u in $UNITS; do
    [ ! -e done.$u ] && [ ! -e fail.$u ] || continue
    case $u in t1) need=300;; *) need=240;; esac
    [ "$(left)" -ge $need ] || { log "unit $u needs $need s, $(left) s left: later"; pending=1; continue; }
    case $u in
      t1) tim 1 "rt c1 c2"; rc=$?;;
      t2) tim 2 "c2 c1 rt"; rc=$?;;
      growth) growth "c1 c2"; rc=$?;;
      mutants) growth "nors nor2"; rc=$?;;
      nightly) nightly c2; rc=$?;;
      *) log "unknown unit $u"; rc=2;;
    esac
    if [ $rc = 0 ]; then echo j$J > done.$u; log "unit $u done"
    elif [ $rc = 75 ] || [ "$(left)" -lt 70 ]; then pending=1; log "unit $u has work left (rc $rc): a later pass or job goes on"
    else  # a failure gets one more try
      echo "rc=$rc job=$J" >> try.$u
      if [ "$(grep -c . try.$u)" -ge 2 ]; then mv try.$u fail.$u; log "unit $u FAILED twice (rc $rc)"; else pending=1; log "unit $u failed rc=$rc: one more try"; fi
    fi
  done
  [ $pending = 1 ] && [ "$(left)" -ge 200 ] || break
done
log "job $J ends: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] pending=$pending aiclk=$(fh_aiclk)"
[ $pending = 0 ] || { echo "T871_EXIT=75"; exit 75; }
if ls fail.* > /dev/null 2>&1; then echo "T871_EXIT=1"; exit 1; fi
echo "T871_EXIT=0"; exit 0
