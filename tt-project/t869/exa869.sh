#!/bin/bash
# exa869.sh: t869's exabox device job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch), cut down from
# t840's exa840.sh: the sparse ring SDPA call at the 10 s point, unprofiled, on VSA cube-order fixed-k masks
# (vsa869.py) beside the Sol mask control, both arms on one node in one job.
# Trees: FH_TREE_DIR = main base with the row-max cut (d149eaae9a9c), FH_TREE2_DIR = the ltx-rt op (f5a3c0431f34).
# An arm is a tree plus t840's kernel folders from --with kern840.tgz (<arm>/sdpa), run in its own pytest session on
# its own runtime root (mkroot840.py). Arms: cut (tree 1), rt (tree 2).
# A job ends before FH_DEADLINE; cases left over make it exit 75 and submit.sh --repeat runs it again (finished cases
# are skipped). --with: kern840.tgz masks767.tgz mkroot840.py test_t869_vsa.py vsa869.py.
set -o pipefail
. $FH_BIN/fh-lib.sh
W1=$FH_TREE_DIR; W2=$FH_TREE2_DIR; J=${SLURM_JOB_ID:-$$}
KS=ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels
TD=tests/nightly/blackhole/sdpa
UNITS=${T869_UNITS:-cut rt}; ROWS=9600:73419
# raster cases first, then the cube-order ones: the shape (and its Q, K, V upload) changes once a session
CUT=sparse:sol:s5l24,sparse:solsub0.1,kept:solsub0.1,kept:vsa:sol,kept:vsa:rand,kept:vsa:near,sparse:vsa:sol,kept:vsa20:sol,kept:vsa:diag
RT=sparse:sol:s5l24,sparse:solsub0.1,kept:vsa:sol,kept:vsa:rand,sparse:vsa:sol
[ -n "$W2" ] || { echo "[t869] no second tree"; exit 3; }
for f in $W1/ttnn/ttnn/_ttnn.so $W1/build_Release/lib/_ttnncpp.so $W2/ttnn/ttnn/_ttnn.so $W2/build_Release/lib/_ttnncpp.so \
  $FH_OUT/kern840.tgz $FH_OUT/masks767.tgz $FH_OUT/test_t869_vsa.py $FH_OUT/vsa869.py $FH_OUT/mkroot840.py; do
  [ -r $f ] || { echo "[t869] missing $f"; exit 3; }; done
export PATH=$F/python_env/bin:$PATH VIRTUAL_ENV=$F/python_env PYTHONDONTWRITEBYTECODE=1 T767_MASKS=$FH_OUT/masks T869_LIB=$FH_OUT
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $FH_OUT/home $FH_OUT/tmp $TMPDIR; export TMPDIR HOME=$FH_OUT/home
# as t840: the kernel arms, their runtime roots and the JIT caches live on the node's own disk (/data ran out of
# inodes on 11-27); kept for the repeat job (exit 75) and removed otherwise.
L=/tmp/fh-$USER-$(basename $FH_OUT); mkdir -p $L || exit 3
unset CI
cd $FH_OUT || exit 3
[ -d $L/kern ] || { rm -rf "${L:?}/kern.tmp"; mkdir $L/kern.tmp && tar xzf kern840.tgz -C $L/kern.tmp && mv $L/kern.tmp $L/kern; } || exit 3
[ -d masks ] || { mkdir masks.tmp && tar xzf masks767.tgz -C masks.tmp && mv masks.tmp masks; } || exit 3
DN=test_t869_j${J}_vsa.py
trap 'rc=$?; rm -f $W1/$TD/$DN $W2/$TD/$DN; rm -rf "${TMPDIR:?}"; [ $rc = 75 ] || rm -rf "${L:?}"' EXIT
trap 'exit 143' TERM INT
left() { echo $((FH_DEADLINE - $(date +%s))); }
log() { echo "[t869] $*" | tee -a $FH_OUT/exa869.log; }

root() {  # root <arm>: sets W (the arm's tree), S (its runtime root), DRV (the driver in that tree) and the JIT cache
  local n=$1 h
  case $n in rt*) W=$W2;; *) W=$W1;; esac
  [ -d $L/kern/$n/sdpa ] || { log "no kernels for arm $n"; return 3; }
  S=$L/snap/$n; mkdir -p $L/snap
  if [ ! -d $S/ttnn ]; then
    rm -rf "${S:?}.tmp"; python3 $FH_OUT/mkroot840.py $W $S.tmp "$KS=$L/kern/$n/sdpa" && mv $S.tmp $S || { log "no runtime root for $n"; return 3; }
  fi
  h=$(cd $L/kern/$n && find . -type f | sort | xargs md5sum | md5sum | cut -c1-10)
  export TT_METAL_RUNTIME_ROOT=$S TT_METAL_HOME=$S TT_METAL_CACHE=$L/jit/t869_${n}_$h
  export LD_LIBRARY_PATH=$W/build_Release/lib PYTHONPATH=$W:$W/ttnn:$W/tools
  unset TT_METAL_DEVICE_PROFILER TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY T767_PROF TT_METAL_PROFILER_DIR
  mkdir -p $TT_METAL_CACHE; DRV=$W/$TD/$DN; cp $FH_OUT/test_t869_vsa.py $DRV
}

sess() {  # sess <arm> <cases> <out name> <cap s>: one pytest session; 0 = every case has its row, 75 = cases left, 1 = it failed
  local n=$1 cases=$2 out=$FH_OUT/$3 cap=$4 t0=$(date +%s) lim
  root $n || return 3; mkdir -p $out
  lim=$(( $(left) - 60 )); [ $lim -le $cap ] || lim=$cap
  export T767_LOGICAL_N=${ROWS#*:} T767_ROWS=${ROWS%:*} T767_CASES=$cases T767_OUT=$out T767_DEADLINE=$((t0 + lim - 30))
  log "session arm=$n tree=$(basename $W) cases=$cases out=$3 lim=$lim s left=$(left) s aiclk=$(fh_aiclk)"
  timeout --foreground -k 10 $((lim + 35)) python -u -m pytest -c $W/pytest.ini --rootdir=$W -p no:cacheprovider \
    --timeout=$lim -sv $DRV 2>&1 | tee -a $out/run.log; prc=${PIPESTATUS[0]}
  log "session arm=$n out=$3 rc=$prc $(( $(date +%s) - t0 )) s rows=$(grep -c . $out/results.jsonl 2>/dev/null) errors=$(grep -c . $out/errors.jsonl 2>/dev/null)"
  [ "$prc" = 0 ] || return 1
  [ -z "$(grep -a '^T767_LEFT=' $out/run.log | tail -1 | cut -d= -f2)" ] || return 75
}

log "job $J host=$(hostname -s) tree1=$(basename $W1) tree2=$(basename $W2) units='$UNITS' aiclk=$(fh_aiclk) $(date -u '+%F %T') UTC, $(left) s"
for pass in 1 2 3 4; do
  pending=0
  for u in $UNITS; do
    [ ! -e done.$u ] && [ ! -e fail.$u ] || continue
    [ "$(left)" -ge 240 ] || { log "unit $u needs 240 s, $(left) s left: later"; pending=1; continue; }
    case $u in
      cut) sess cut $CUT out_cut 560; rc=$?;;
      rt) sess rt $RT out_rt 560; rc=$?;;
      *) log "unknown unit $u"; rc=2;;
    esac
    if [ $rc = 0 ]; then echo j$J > done.$u; log "unit $u done"
    elif [ $rc = 75 ] || [ "$(left)" -lt 70 ]; then pending=1; log "unit $u has cases left (rc $rc): a later pass or job goes on"
    else  # a failure gets one more try
      echo "rc=$rc job=$J" >> try.$u
      if [ "$(grep -c . try.$u)" -ge 2 ]; then mv try.$u fail.$u; log "unit $u FAILED twice (rc $rc)"; else pending=1; log "unit $u failed rc=$rc: one more try"; fi
    fi
  done
  [ $pending = 1 ] && [ "$(left)" -ge 240 ] || break
done
log "job $J ends: done [$(ls done.* 2>/dev/null | tr '\n' ' ')] failed [$(ls fail.* 2>/dev/null | tr '\n' ' ')] pending=$pending aiclk=$(fh_aiclk)"
[ $pending = 0 ] || { echo "T869_EXIT=75"; exit 75; }
if ls fail.* > /dev/null 2>&1; then echo "T869_EXIT=1"; exit 1; fi
echo "T869_EXIT=0"; exit 0
