#!/bin/bash
# exa-run1424.sh: task #1424's exabox job for tt-project/exabox/submit.sh (runs inside fh-job.sbatch): old Eros
# (file q7a) start-picture clips of case ex4, 4 s 1344x768, seeds 44/42/43, raw frames, on EARLIER ltx-rt python
# trees, the same request and start noise as arm S on blx04 (drive_old1424.py, want-S.json). Picture rows only:
# no speed number is read from this job.
# Tree 1 (FH_TREE_DIR) = t764tip (f5a3c0431f34, the ltx-rt tip of 11-27, built on exabox): its ttnn build runs
# every arm. Arms (T1424X_ARMS, default "X1115 X1127"), one process each:
#   X1115  the python of ltx-rt 6796f8d2b3e8 (11-15), unpacked from /data/smarton/fasth3/t1424/in/tree-6796f8d2b3e8.tgz
#          (sha256 checked) onto the node's own disk
#   X1127  tree 1's own python (f5a3c0431f34)
# Weights: the shared exabox cache is only read. Each arm sees it through a symlink mirror on the node's own disk
# (json files as real copies) and the driver saves nothing (T1424_READONLY_CACHE=1); the transformer loads as a
# cache hit or the arm fails. Kernels compile onto the node's own disk. Under /data only the run folder is written.
# Exit 75 = arms left (submit.sh --repeat runs it again on the same node); 0 = every arm kept; 1 = an arm failed twice.
# --with tt-project/t1424/drive_old1424.py, cases.json, ex4-first.png, tt-project/t1424/want-S.json.
set -o pipefail
. $FH_BIN/fh-h3-env.sh
W1=$FH_TREE_DIR; J=${SLURM_JOB_ID:-$$}; JOB_DEADLINE=$FH_DEADLINE; RUN=$FH_OUT; X=$F/t1424
ARMS=${T1424X_ARMS:-X1115 X1127}; PLAN=${T1424X_PLAN:-ex4-4-srv-s44,ex4-4-srv-s42,ex4-4-srv-s43}
for f in drive_old1424.py cases.json ex4-first.png want-S.json; do
  [ -r $RUN/$f ] || { echo "[t1424x] no $f in the run folder"; exit 3; }
done
TMPDIR=/tmp/fh-$USER-$J; mkdir -p $RUN/home $TMPDIR; export TMPDIR HOME=$RUN/home
L=/tmp/fh-$USER-$(basename $RUN)-t1424; mkdir -p $L || exit 3
DRVS=
trap 'rc=$?; rm -f $DRVS; rm -rf "${TMPDIR:?}"; [ $rc = 75 ] || rm -rf "${L:?}"' EXIT
trap 'exit 143' TERM INT
cd $RUN || exit 3
left() { echo $((JOB_DEADLINE - $(date +%s))); }
log() { echo "[t1424x] $*" | tee -a $RUN/exa-run1424.log; }
fp() { find $F/dit_cache/eros/minimax-h3 -type f -printf '%T@ %s %p\n' 2>/dev/null | sort | sha1sum | cut -c1-16; }

tree1115() {  # the 11-15 python tree on the node's own disk: sets PY
  local sha=6796f8d2b3e84f3a32e8d7f91db65ad39496d0b3 tgz=$X/in/tree-6796f8d2b3e8.tgz d=$L/tree-6796f8d2b3e8
  if [ ! -e $d/.unpacked ] || [ "$(cat $d/COMMIT 2>/dev/null)" != $sha ]; then
    rm -rf "${d:?}"; mkdir -p $d || return 3
    echo "20252fd607d34fec3e1ec462b5082d2064c29aae308880424439a366f8af0c8a  $tgz" | sha256sum -c - > /dev/null \
      || { log "the packed 11-15 tree is missing or its sha256 differs"; return 3; }
    tar -xzf $tgz -C $d || return 3
    [ "$(cat $d/COMMIT 2>/dev/null)" = $sha ] || { log "the unpacked tree is not $sha"; return 3; }
    touch $d/.unpacked
  fi
  PY=$d
}

mirror() {  # mirror <dir>: a symlink mirror of the shared weight cache; json files and folders are real
  local m=$1 s=$F/dit_cache/eros/minimax-h3 f t i
  [ ! -e $m/.mirror-ok ] || return 0
  rm -rf "${m:?}"; mkdir -p $m || return 3
  cp -as $s $m/minimax-h3 || return 3
  for i in 1 2 3 4 5; do  # a link to a folder would let a write through: mirror the folder instead
    f=$(find $m -type l -xtype d | head -n 1); [ -n "$f" ] || break
    t=$(readlink -f "$f"); rm -f "$f"; cp -as "$t" "$f" || return 3
  done
  [ -z "$(find $m -type l -xtype d | head -n 1)" ] || return 3
  find $m -type l -name '*.json' | while read -r f; do
    cp --remove-destination "$(readlink -f "$f")" "$f" || exit 3
  done || return 3
  touch $m/.mirror-ok
}

arm() {  # arm <label>: 0 = the plan is kept, 75 = later, other = failed
  local lab=$1 py sha drv prc h m=$L/dit_cache_$1 o=$RUN/$1
  case $lab in
    X1115) tree1115 || return 3; py=$PY; sha=6796f8d2b3e84f3a32e8d7f91db65ad39496d0b3 ;;
    X1127) py=$W1; sha=f5a3c0431f34d25d940accc7888c3b645238a984
      h=$(git -C $W1 rev-parse HEAD 2>/dev/null)
      [ -z "$h" ] || [ "$h" = $sha ] || { log "tree 1 is at $h, not $sha"; return 3; } ;;
    *) log "unknown arm $lab"; return 3 ;;
  esac
  [ "$(left)" -ge 300 ] || { log "arm $lab: $(left) s left: later"; return 75; }
  mirror $m || { log "arm $lab: no cache mirror"; return 3; }
  mkdir -p $o $L/jit || return 3
  drv=$py/models/tt_dit/tests/models/minimax_h3/test_fh${J}_$lab.py
  cp $RUN/drive_old1424.py $drv || return 3
  DRVS="$DRVS $drv"
  log "arm $lab python $py ($sha) build $W1 node $(hostname -s) left $(left) s shared cache $(fp)"
  (
    for k in $(env | grep -oE '^(H3|MINIMAX_H3|TT_DIT|LTX)_[A-Z0-9_]+'); do unset $k; done
    unset FH_SHARE_KERNELS; fh_h3_env $W1 || exit 3
    export PYTHONPATH=$py:$W1/ttnn:$W1/tools TT_METAL_CACHE=$L/jit TT_DIT_CACHE_DIR=$m
    export T1424_ROOT=$o T1424_LABEL=$lab T1424_JOB=$J T1424_PLAN=$PLAN T1424_OPT=- T1424_CASES=$RUN/cases.json \
      T1424_FRAMES=$RUN T1424_COMMIT=$sha T1424_WANT=$RUN/want-S.json T1424_READONLY_CACHE=1
    cd $o || exit 3
    env | grep -E '^(H3|MINIMAX_H3|TT_DIT|LTX|T1424|TT_METAL)_|^(PYTHONPATH|LD_LIBRARY_PATH)=' | sort > env.txt
    python - "$W1" "$py" <<'EOF' || exit 3
import importlib.util
import sys

import ttnn

build, tree = sys.argv[1], sys.argv[2]
origin = importlib.util.find_spec("models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3").origin
print("[t1424x] ttnn", ttnn.__file__, "pipeline", origin)
sys.exit(0 if ttnn.__file__.startswith(build + "/") and origin.startswith(tree + "/") else 3)
EOF
    lf=$(left); export T1424_DEADLINE=$((JOB_DEADLINE - 90))
    timeout --foreground -k 10 $((lf - 25)) python -u -m pytest -c $py/pytest.ini --rootdir=$py -sv -p no:cacheprovider \
      --timeout=$((lf - 60)) "$drv" -k test_t1424 2>&1 | tee run.last.log | tee -a run.log
    prc=${PIPESTATUS[0]}
    if [ $prc = 0 ] && grep -qE '^=+ 1 passed' run.last.log && ! grep -qE '^=+ .*(failed|error|skipped)' run.last.log; then
      [ ! -e done ] || exit 0
      echo "[t1424x] $lab: the test passed, the plan is not all kept ($(cat stopped 2>/dev/null)): later"; exit 75
    elif [ $prc = 124 ] || [ $prc = 130 ] || [ $prc = 143 ]; then
      echo "[t1424x] $lab: stopped by the clock or a signal (rc $prc): later"; exit 75
    elif grep -aqE 'Failed: Timeout \(>[0-9.]+s\) from pytest-timeout' run.last.log && grep -aqE '(^|[^0-9])1 failed' run.last.log \
      && ! grep -aqE '[0-9]+ error' run.last.log; then
      echo "[t1424x] $lab: cut by the test's own timeout (rc $prc): later"; exit 75
    fi
    echo "T1424X_PYTEST_FAIL $lab rc=$prc"; exit 6
  ); prc=$?
  rm -f $drv
  log "arm $lab rc=$prc clips $(ls $o/*.yuv 2>/dev/null | wc -l) shared cache $(fp)"
  return $prc
}

phase() {  # phase <name> <command...>: 0 done, 75 later, 1 failed twice
  local p=$1 rc; shift
  [ ! -e done.$p ] || return 0
  [ ! -e fail.$p ] || return 1
  "$@"; rc=$?
  if [ $rc = 0 ]; then echo j$J > done.$p; log "phase $p done"; return 0; fi
  [ $rc != 75 ] && [ "$(left)" -ge 90 ] || { log "phase $p out of time (rc $rc)"; return 75; }
  echo "rc=$rc job=$J" >> try.$p
  [ "$(grep -c . try.$p)" -lt 2 ] || { mv try.$p fail.$p; log "phase $p FAILED twice (rc $rc)"; return 1; }
  log "phase $p failed rc=$rc: one more try"; return 75
}

log "job $J node $(hostname -s) arms '$ARMS' plan $PLAN tree 1 $W1 left $(left) s"
pend=0; bad=0
for a in $ARMS; do
  phase $a arm $a; rc=$?
  if [ $rc = 75 ]; then pend=1; elif [ $rc != 0 ]; then bad=1; fi
done
sha256sum X*/*.yuv > clips.sha256 2>/dev/null
log "clips kept: $(grep -c . clips.sha256) on node $(hostname -s)"
rc=0; [ $bad = 0 ] || rc=1; [ $pend = 0 ] || rc=75
echo "T1424X_EXIT=$rc"; exit $rc
