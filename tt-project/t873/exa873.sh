#!/bin/bash
# exa873.sh: t873's exabox device job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): the sparse ring
# SDPA call at the 10 s point with the cross-chip row-block swap on and off, unprofiled and under the DRAM device
# profiler, every arm on one node in one job. Made from tt-project/t840/exa840.sh.
# Tree: FH_TREE_DIR = main base (d149eaae9a9c, the head #840 profiled). An arm is that tree plus kernel folders from
# --with kern873.tgz (<arm>/sdpa and, where patched, <arm>/gather), run in its own pytest session on its own runtime
# root (mkroot873.py: symlinks into the tree, those folders swapped in).
# Arms (tt-project/t873/mkpack873.py): cut (#840's control: row-max cut, swap on), nsw (cut, swap off),
#   sprofg (#840's mprofg marks plus t873's, swap on), nprofg (sprofg, swap off).
# Units (T873_UNITS, in order; up to 3 passes; one that does not fit the time left is passed over for a later one):
#   cut, nsw      unprofiled timings          sprof, nprof   profiles
#   nswb, cutb    the unprofiled timings once more after the profiles (drift check; left out when time is short)
# A job ends before FH_DEADLINE; units left over make it exit 75 and submit.sh --repeat runs it again (finished cases
# are skipped). --with: kern873.tgz masks767.tgz test_t873_profile.py mkroot873.py.
set -o pipefail
. $FH_BIN/fh-lib.sh
W=$FH_TREE_DIR; J=${SLURM_JOB_ID:-$$}
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
KG=ttnn/cpp/ttnn/operations/experimental/ccl/ring_attention_all_gather_async/device/kernels
TD=tests/nightly/blackhole/sdpa
UNITS=${T873_UNITS:-cut nsw sprof nprof nswb cutb}; ROWS=9600:73419
ALL=sparse:sol:s5l24,kept:diag,sparse:rand0.1,sparse:rand0.4,sparse:rand1.0,sparse:sol:t100s5l24
PROFC=sparse:sol:s5l24,kept:diag,sparse:rand0.4,sparse:sol:t100s5l24
for f in $W/ttnn/ttnn/_ttnn.so $W/build_Release/lib/_ttnncpp.so \
  $FH_OUT/kern873.tgz $FH_OUT/masks767.tgz $FH_OUT/test_t873_profile.py $FH_OUT/mkroot873.py; do
  [ -r $f ] || { echo "[t873] missing $f"; exit 3; }; done
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env PYTHONDONTWRITEBYTECODE=1
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $FH_OUT/home $FH_OUT/tmp $TMPDIR; export TMPDIR HOME=$FH_OUT/home
# /data is short of inodes: the kernel arms, the masks, the runtime roots and the JIT caches live on the node's own
# disk; it is kept for the repeat job (exit 75) and removed otherwise.
L=/tmp/fh-$USER-$(basename $FH_OUT); mkdir -p $L || exit 3
unset CI
cd $FH_OUT || exit 3
[ -d $L/kern ] || { rm -rf "${L:?}/kern.tmp"; mkdir $L/kern.tmp && tar xzf kern873.tgz -C $L/kern.tmp && mv $L/kern.tmp $L/kern; } || exit 3
[ -d $L/masks ] || { rm -rf "${L:?}/masks.tmp"; mkdir $L/masks.tmp && tar xzf masks767.tgz -C $L/masks.tmp && mv $L/masks.tmp $L/masks; } || exit 3
export T767_MASKS=$L/masks
DN=test_t873_j${J}_profile.py
trap 'rc=$?; rm -f $W/$TD/$DN; rm -rf "${TMPDIR:?}"; [ $rc = 75 ] || rm -rf "${L:?}"' EXIT
trap 'exit 143' TERM INT
left() { echo $((FH_DEADLINE - $(date +%s))); }
log() { echo "[t873] $*" | tee -a $FH_OUT/exa873.log; }

root() {  # root <arm>: sets S (the arm's runtime root), DRV (the driver in the tree) and the JIT cache
  local n=$1 h a
  [ -d $L/kern/$n/sdpa ] || { log "no kernels for arm $n"; return 3; }
  S=$L/snap/$n; mkdir -p $L/snap
  if [ ! -d $S/ttnn ]; then
    a=("$KS=$L/kern/$n/sdpa"); [ ! -d $L/kern/$n/gather ] || a+=("$KG=$L/kern/$n/gather")
    rm -rf "${S:?}.tmp"; python3 $FH_OUT/mkroot873.py $W $S.tmp "${a[@]}" && mv $S.tmp $S || { log "no runtime root for $n"; return 3; }
  fi
  h=$(cd $L/kern/$n && find . -type f | sort | xargs md5sum | md5sum | cut -c1-10)
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$L/jit/t873_${n}_$h
  export LD_LIBRARY_PATH=$W/build_Release/lib PYTHONPATH=$W:$W/ttnn:$W/tools
  mkdir -p $TT_METAL_CACHE; DRV=$W/$TD/$DN; cp $FH_OUT/test_t873_profile.py $DRV
}

profenv() {  # DRAM device profiler for *prof* arms, off for the others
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

sess() {  # sess <arm> <cases> <out name> <cap s>: 0 = every case has its row, 75 = cases left, 1 = failed
  local n=$1 cases=$2 out=$FH_OUT/$3 cap=$4 t0=$(date +%s) lim z
  root $n || return 3; profenv $n; mkdir -p $out
  lim=$(( $(left) - 60 )); [ $lim -le $cap ] || lim=$cap
  export T767_LOGICAL_N=${ROWS#*:} T767_ROWS=${ROWS%:*} T767_CASES=$cases T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "session arm=$n cases=$cases out=$3 lim=$lim s left=$(left) s aiclk=$(fh_aiclk) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  [ -z "$CSV" ] || echo "{\"session\": \"j$J.$t0\"}" >> $out/prof_order.jsonl
  timeout --foreground -k 10 $((lim + 35)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider \
    --timeout=$lim -sv $DRV 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  if [ -n "$CSV" ] && [ -s $CSV ]; then
    z=$out/profile_log_device.j$J.$t0.csv.gz
    LC_ALL=C grep -a -E '^ARCH|^PCIe|T767|-KERNEL' $CSV | gzip -1 > $z; rm -f $CSV; log "profiler CSV $(stat -c %s $z) bytes gzipped"
  fi
  log "session arm=$n out=$3 rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null) errors=$(grep -c . $out/errors.jsonl 2>/dev/null)"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

log "job $J host=$(hostname -s) tree=$(basename $W) units='$UNITS' aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
for pass in 1 2 3; do
  pending=0
  for u in $UNITS; do
    [ ! -e done.$u ] && [ ! -e fail.$u ] && [ ! -e skip.$u ] || continue
    case $u in cut|nsw) need=300;; sprof|nprof) need=330;; *) need=230;; esac
    if [ "$(left)" -lt $need ]; then
      case $u in
        nswb|cutb) echo j$J > skip.$u; log "unit $u (drift check) needs $need s, $(left) s left: left out";;
        *) log "unit $u needs $need s, $(left) s left: later"; pending=1;;
      esac
      continue
    fi
    case $u in
      cut) sess cut $ALL out_cut 420; rc=$?;;
      nsw) sess nsw $ALL out_nsw 420; rc=$?;;
      sprof) sess sprofg $PROFC out_sprofg 420; rc=$?;;
      nprof) sess nprofg $PROFC out_nprofg 420; rc=$?;;
      nswb) sess nsw $ALL out_nswb 300; rc=$?;;
      cutb) sess cut $ALL out_cutb 300; rc=$?;;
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
log "job $J ends: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] skipped [$(ls skip.* 2>/dev/null | tr '\n' ' ')] pending=$pending aiclk=$(fh_aiclk)"
[ $pending = 0 ] || { echo "T873_EXIT=75"; exit 75; }
if ls fail.* > /dev/null 2>&1; then echo "T873_EXIT=1"; exit 1; fi
echo "T873_EXIT=0"; exit 0
