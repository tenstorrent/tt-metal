#!/bin/bash
# exa840.sh: t840's exabox device job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): the sparse ring
# SDPA call at the 10 s point, unprofiled and under the DRAM device profiler, every arm on one node in one job.
# Trees: FH_TREE_DIR = main base with the row-max cut (d149eaae9a9c), FH_TREE2_DIR = the ltx-rt op (f5a3c0431f34).
# An arm is a tree plus kernel folders from --with kern840.tgz (<arm>/sdpa and, where patched, <arm>/gather), run in
# its own pytest session on its own runtime root (mkroot840.py: symlinks into the tree, those folders swapped in).
# Arms: rt, rtprof (reader and compute marks), rtprofg (those plus the all-gather, dense, writer and balance kernels)
# on tree 2; cut, base (ce7d111b5cdd kernels), mprofg (base with the full marks) on tree 1.
# Units (T840_UNITS, in order; up to 3 passes; one that does not fit the time left is passed over for a later one):
#   rt, cut, base   unprofiled timings        prof   profile of the ltx-rt op (rtprofg; rtprof if it gives no row)
#   mprof           profile of the main base
# A job ends before FH_DEADLINE; units left over make it exit 75 and submit.sh --repeat runs it again (finished cases
# are skipped). --with: kern840.tgz masks767.tgz test_t840_profile.py mkroot840.py.
set -o pipefail
. $FH_BIN/fh-lib.sh
W1=$FH_TREE_DIR; W2=$FH_TREE2_DIR; J=${SLURM_JOB_ID:-$$}
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
KG=ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels
TD=tests/nightly/blackhole/sdpa
UNITS=${T840_UNITS:-rt prof cut base mprof}; ROWS=9600:73419
ALL=gather,dense,kept:diag,sparse:sol:s5l24,sparse:rand0.1,sparse:rand0.4,sparse:rand1.0,sparse:sol:t100s5l24
PROFC=sparse:sol:s5l24,kept:diag,sparse:rand0.1,sparse:rand0.4,sparse:rand1.0,dense,gather,sparse:sol:t100s5l24
[ -n "$W2" ] || { echo "[t840] no second tree"; exit 3; }
for f in $W1/ttnn/ttnn/_ttnn.so $W1/build_Release/lib/_ttnncpp.so $W2/ttnn/ttnn/_ttnn.so $W2/build_Release/lib/_ttnncpp.so \
  $FH_OUT/kern840.tgz $FH_OUT/masks767.tgz $FH_OUT/test_t840_profile.py $FH_OUT/mkroot840.py; do
  [ -r $f ] || { echo "[t840] missing $f"; exit 3; }; done
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env PYTHONDONTWRITEBYTECODE=1 T767_MASKS=$FH_OUT/masks
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $FH_OUT/home $FH_OUT/tmp $TMPDIR; export TMPDIR HOME=$FH_OUT/home
# /data ran out of inodes on 11-27 (the first submit's tree sync died on it): the kernel arms, their runtime roots
# and the JIT caches live on the node's own disk; it is kept for the repeat job (exit 75) and removed otherwise.
L=/tmp/fh-$USER-$(basename $FH_OUT); mkdir -p $L || exit 3
unset CI
cd $FH_OUT || exit 3
[ -d $L/kern ] || { rm -rf "${L:?}/kern.tmp"; mkdir $L/kern.tmp && tar xzf kern840.tgz -C $L/kern.tmp && mv $L/kern.tmp $L/kern; } || exit 3
[ -d masks ] || { mkdir masks.tmp && tar xzf masks767.tgz -C masks.tmp && mv masks.tmp masks; } || exit 3
DN=test_t840_j${J}_profile.py
trap 'rc=$?; rm -f $W1/$TD/$DN $W2/$TD/$DN; rm -rf "${TMPDIR:?}"; [ $rc = 75 ] || rm -rf "${L:?}"' EXIT
trap 'exit 143' TERM INT
left() { echo $((FH_DEADLINE - $(date +%s))); }
log() { echo "[t840] $*" | tee -a $FH_OUT/exa840.log; }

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
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$L/jit/t840_${n}_$h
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

sess() {  # sess <arm> <cases> <out name> <cap s>: one pytest session; 0 = every case has its row, 75 = cases left, 1 = it failed
  local n=$1 cases=$2 out=$FH_OUT/$3 cap=$4 t0=$(date +%s) lim z
  root $n || return 3; profenv $n; mkdir -p $out
  lim=$(( $(left) - 60 )); [ $lim -le $cap ] || lim=$cap
  export T767_LOGICAL_N=${ROWS#*:} T767_ROWS=${ROWS%:*} T767_CASES=$cases T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "session arm=$n tree=$(basename $W) cases=$cases out=$3 lim=$lim s left=$(left) s aiclk=$(fh_aiclk)"
  [ -z "$CSV" ] || echo "{\"session\": \"j$J.$t0\"}" >> $out/prof_order.jsonl
  timeout --foreground -k 10 $((lim + 35)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider \
    --timeout=$lim -sv $DRV 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  if [ -n "$CSV" ] && [ -s $CSV ]; then  # only the rows the reducer reads: the marks and the kernel zones
    z=$out/profile_log_device.j$J.$t0.csv.gz
    LC_ALL=C grep -a -E '^ARCH|^PCIe|T767|-KERNEL' $CSV | gzip -1 > $z; rm -f $CSV; log "profiler CSV $(stat -c %s $z) bytes gzipped"
  fi
  log "session arm=$n out=$3 rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null) errors=$(grep -c . $out/errors.jsonl 2>/dev/null)"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

prof() {  # the ltx-rt op's profile: one case first (a hang then costs 4 minutes, not the job), then the rest
  local a=rtprofg rc e
  [ ! -e fail.arm.rtprofg ] || a=rtprof
  if [ ! -s out_$a/results.jsonl ]; then
    sess $a ${PROFC%%,*} out_$a 240; rc=$?
    if [ ! -s out_$a/results.jsonl ]; then
      [ $a = rtprofg ] || return 1
      touch fail.arm.rtprofg; a=rtprof; log "rtprofg gave no row (rc $rc): falling back to rtprof"
      [ "$(left)" -ge 250 ] || return 75
      sess $a ${PROFC%%,*} out_$a 240; rc=$?
      [ -s out_$a/results.jsonl ] || return 1
    fi
  fi
  [ "$(left)" -ge 200 ] || return 75
  sess $a $PROFC out_$a 560; rc=$?
  [ $rc = 0 ] && [ $a = rtprofg ] || return $rc
  e=$(python3 -c "import json, sys; done = {json.loads(l)['case'] for l in open(sys.argv[1]) if l.strip()}; print(','.join(c for c in sys.argv[2].split(',') if '9600/' + c not in done))" out_$a/results.jsonl $PROFC)
  [ -n "$e" ] || return 0  # cases its marks broke twice (the dense kernels, say) run on rtprof
  log "rtprofg gave up on $e: on rtprof"; [ "$(left)" -ge 200 ] || return 75
  sess rtprof $e out_rtprof 300
}

log "job $J host=$(hostname -s) tree1=$(basename $W1) tree2=$(basename $W2) units='$UNITS' aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
for pass in 1 2 3; do
  pending=0
  for u in $UNITS; do
    [ ! -e done.$u ] && [ ! -e fail.$u ] || continue
    case $u in rt|cut) need=300;; prof) need=330;; base) need=200;; *) need=260;; esac
    [ "$(left)" -ge $need ] || { log "unit $u needs $need s, $(left) s left: later"; pending=1; continue; }
    case $u in
      rt) sess rt $ALL out_rt 420; rc=$?;;
      prof) prof; rc=$?;;
      cut) sess cut $ALL out_cut 420; rc=$?;;
      base) sess base sparse:sol:s5l24,kept:diag,dense,sparse:rand0.4 out_base 300; rc=$?;;
      mprof) sess mprofg sparse:sol:s5l24,kept:diag,sparse:rand0.4,dense out_mprofg 400; rc=$?;;
      *) log "unknown unit $u"; rc=2;;
    esac
    if [ $rc = 0 ]; then echo j$J > done.$u; log "unit $u done"
    elif [ $rc = 75 ] || [ "$(left)" -lt 70 ]; then pending=1; log "unit $u has cases left (rc $rc): a later pass or job goes on"
    else  # a failure gets one more try
      echo "rc=$rc job=$J" >> try.$u
      if [ "$(grep -c . try.$u)" -ge 2 ]; then mv try.$u fail.$u; log "unit $u FAILED twice (rc $rc)"; else pending=1; log "unit $u failed rc=$rc: one more try"; fi
    fi
  done
  [ $pending = 1 ] && [ "$(left)" -ge 200 ] || break
done
log "job $J ends: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] pending=$pending aiclk=$(fh_aiclk)"
[ $pending = 0 ] || { echo "T840_EXIT=75"; exit 75; }
if ls fail.[!a]* > /dev/null 2>&1; then echo "T840_EXIT=1"; exit 1; fi
echo "T840_EXIT=0"; exit 0
