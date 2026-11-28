#!/bin/bash
# exa891.sh: t891's exabox device job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): the sparse ring
# SDPA call at the 10 s point under the DRAM device profiler, with t840's marks plus t891's marks inside the balance
# kernel (prof891.py), both ops on one node in one job. From t840's exa840.sh.
# Trees: FH_TREE_DIR = main base with the row-max cut (d149eaae9a9c), FH_TREE2_DIR = the ltx-rt op (f5a3c0431f34).
# An arm is a tree plus kernel folders from --with kern891.tgz (<arm>/sdpa and, where patched, <arm>/gather), run in
# its own pytest session on its own runtime root (mkroot840.py: symlinks into the tree, those folders swapped in).
# Arms: rtprofb (ltx-rt kernels, all marks; rtprofb2 = without the gather marks, if rtprofb gives no row), rt
# (unmarked) on tree 2; mprofb (main's ce7d111b5cdd kernels, all marks), base (unmarked) on tree 1.
# Units (T891_UNITS, in order): rtprof, mprof = the profiles; rt, base = the same cases unprofiled, for the
# profiler's own cost, run only in the time left. One job: it never exits 75.
# --with: kern891.tgz masks767.tgz test_t840_profile.py mkroot840.py.
set -o pipefail
. $FH_BIN/fh-lib.sh
W1=$FH_TREE_DIR; W2=$FH_TREE2_DIR; J=${SLURM_JOB_ID:-$$}
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
KG=ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels
TD=tests/nightly/blackhole/sdpa
UNITS=${T891_UNITS:-rtprof mprof rt base}; ROWS=9600:73419
CASES=${T891_CASES:-sparse:sol:s5l24,kept:diag}
[ -n "$W2" ] || { echo "[t891] no second tree"; exit 3; }
for f in $W1/ttnn/ttnn/_ttnn.so $W1/build_Release/lib/_ttnncpp.so $W2/ttnn/ttnn/_ttnn.so $W2/build_Release/lib/_ttnncpp.so \
  $FH_OUT/kern891.tgz $FH_OUT/masks767.tgz $FH_OUT/test_t840_profile.py $FH_OUT/mkroot840.py; do
  [ -r $f ] || { echo "[t891] missing $f"; exit 3; }; done
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env PYTHONDONTWRITEBYTECODE=1 T767_MASKS=$FH_OUT/masks
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $FH_OUT/home $FH_OUT/tmp $TMPDIR; export TMPDIR HOME=$FH_OUT/home
# The kernel arms, their runtime roots and the JIT caches live on the node's own disk and go when the job ends.
L=/tmp/fh-$USER-$(basename $FH_OUT); mkdir -p $L || exit 3
unset CI
cd $FH_OUT || exit 3
[ -d $L/kern ] || { rm -rf "${L:?}/kern.tmp"; mkdir $L/kern.tmp && tar xzf kern891.tgz -C $L/kern.tmp && mv $L/kern.tmp $L/kern; } || exit 3
[ -d masks ] || { mkdir masks.tmp && tar xzf masks767.tgz -C masks.tmp && mv masks.tmp masks; } || exit 3
DN=test_t891_j${J}_profile.py
trap 'rm -f $W1/$TD/$DN $W2/$TD/$DN; rm -rf "${TMPDIR:?}" "${L:?}"' EXIT
trap 'exit 143' TERM INT
left() { echo $((FH_DEADLINE - $(date +%s))); }
log() { echo "[t891] $*" | tee -a $FH_OUT/exa891.log; }

root() {  # root <arm>: sets W (the arm's tree), S (its runtime root), DRV (the driver in that tree) and the JIT cache
  local n=$1 h a
  case $n in rt*) W=$W2;; *) W=$W1;; esac
  [ -d $L/kern/$n/sdpa ] || { log "no kernels for arm $n"; return 3; }
  S=$L/snap/$n; mkdir -p $L/snap
  if [ ! -d $S/ttnn ]; then
    a=("$KS=$L/kern/$n/sdpa"); [ ! -d $L/kern/$n/gather ] || a+=("$KG=$L/kern/$n/gather")
    rm -rf "${S:?}.tmp"; python3 $FH_OUT/mkroot840.py $W $S.tmp "${a[@]}" && mv $S.tmp $S || { log "no runtime root for $n"; return 3; }
  fi
  h=$(cd $L/kern/$n && find . -type f | sort | xargs md5sum | md5sum | cut -c1-10)
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$L/jit/t891_${n}_$h
  export LD_LIBRARY_PATH=$W/build_Release/lib PYTHONPATH=$W:$W/ttnn:$W/tools
  mkdir -p $TT_METAL_CACHE; DRV=$W/$TD/$DN; cp $FH_OUT/test_t840_profile.py $DRV
}

profenv() {  # profenv <arm>: the DRAM device profiler for *prof* arms, off for the others
  unset TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY T767_PROF TT_METAL_PROFILER_DIR; CSV=
  case $1 in *prof*)
    export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY=1 T767_PROF=1 TT_METAL_PROFILER_DIR=$FH_OUT/tmp/profiler_$1
    unset TT_METAL_WATCHER TT_METAL_DPRINT_CORES TT_METAL_STREAMING_PROFILER TT_METAL_PROFILER_SYNC \
      TT_METAL_DEVICE_PROFILER_DISPATCH TT_METAL_PROFILER_MID_RUN_DUMP TT_METAL_KERNEL_PREWARM \
      TT_METAL_DEVICE_PROFILER_NOC_EVENTS TT_METAL_PROFILER_SUM TT_METAL_PROFILER_ACCUMULATE \
      TT_METAL_PROFILER_TRACE_TRACKING TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES TT_METAL_MEM_PROFILER
    CSV=$TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv; mkdir -p $TT_METAL_PROFILER_DIR/.logs; rm -f $CSV;;
  esac
}

sess() {  # sess <arm> <cap s>: one pytest session into out_<arm>; 0 = every case has its row, 75 = cases left, 1 = it failed
  local n=$1 out=$FH_OUT/out_$1 cap=$2 t0=$(date +%s) lim z
  root $n || return 3; profenv $n; mkdir -p $out
  lim=$(( $(left) - 60 )); [ $lim -le $cap ] || lim=$cap
  export T767_LOGICAL_N=${ROWS#*:} T767_ROWS=${ROWS%:*} T767_CASES=$CASES T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "session arm=$n tree=$(basename $W) cases=$CASES lim=$lim s left=$(left) s aiclk=$(fh_aiclk)"
  [ -z "$CSV" ] || echo "{\"session\": \"j$J.$t0\"}" >> $out/prof_order.jsonl
  timeout --foreground -k 10 $((lim + 35)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider \
    --timeout=$lim -sv $DRV 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  if [ -n "$CSV" ] && [ -s $CSV ]; then  # only the rows the reducer reads: the marks and the kernel zones
    z=$out/profile_log_device.j$J.$t0.csv.gz
    LC_ALL=C grep -a -E '^ARCH|^PCIe|T767|-KERNEL' $CSV | gzip -1 > $z; rm -f $CSV; log "profiler CSV $(stat -c %s $z) bytes gzipped"
  fi
  log "session arm=$n rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null) errors=$(grep -c . $out/errors.jsonl 2>/dev/null)"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

log "job $J host=$(hostname -s) tree1=$(basename $W1) tree2=$(basename $W2) units='$UNITS' aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
for u in $UNITS; do
  case $u in rtprof|mprof) need=330;; *) need=230;; esac
  [ "$(left)" -ge $need ] || { log "unit $u needs $need s, $(left) s left: not run"; continue; }
  case $u in
    rtprof)
      sess rtprofb 450; rc=$?
      if [ ! -s out_rtprofb/results.jsonl ] && [ "$(left)" -ge 330 ]; then
        log "rtprofb gave no row (rc $rc): rtprofb2 (no gather marks)"; sess rtprofb2 450; rc=$?
      fi;;
    mprof) sess mprofb 450; rc=$?;;
    rt) sess rt 300; rc=$?;;
    base) sess base 300; rc=$?;;
    *) log "unknown unit $u"; rc=2;;
  esac
  if [ $rc = 0 ]; then echo j$J > done.$u; log "unit $u done"; else echo "rc=$rc job=$J" > fail.$u; log "unit $u ended rc=$rc"; fi
done
log "job $J ends: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] aiclk=$(fh_aiclk)"
if [ -e done.rtprof ] || [ -e done.mprof ]; then echo "T891_EXIT=0"; exit 0; fi
echo "T891_EXIT=1"; exit 1
