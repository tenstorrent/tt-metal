#!/bin/bash
# sprobe.sh: the sign config Blackhole measured +7.1% (mul_scalar_lhs_sign, bfloat16, 2048x2048 in DRAM) and four
# neighbours, main's device sources (sign commit 0) against the branch's (sign HEAD), on one host build: 3 runs per side
# in the order main, branch, branch, main, main, branch; 100 calls per config; each core timer group timed separately.
# Writes $OUT/BH_SIGN_PROBE.md, one file to send back. Never resets the card; holds LOCK for every card command.
#   REPO=<built tt-metal checkout> [BUILD=$REPO] [PY=$BUILD/python_env/bin/python] [LOCK=<card lock>] [OUT=<dir>] bash sprobe.sh
set -u
die() { echo "sprobe: $*" >&2; exit 1; }
H=$(cd "$(dirname "$0")" && pwd); L=$H/lib
REPO=$(cd "${REPO:?set REPO}" && pwd) || die "REPO not found"
BUILD=$(cd "${BUILD:-$REPO}" && pwd) || die "BUILD not found"
PY=${PY:-$BUILD/python_env/bin/python}; [[ -x $PY ]] || die "PY=$PY is not executable"
[[ -d $BUILD/runtime && -d $BUILD/ttnn/ttnn ]] || die "BUILD=$BUILD has no runtime/ or ttnn/ttnn"
OUT=${OUT:-$H/sprobe_out}; LOCK=${LOCK:-}; ARCH_NAME=${ARCH_NAME:-blackhole}
C0=172bad5deb49345dcf37a97a0cb8140cd6b1ed2a      # sign commit 0: main's sign kernel
HEAD=38ecc1d85a7deccbc1936b0d980d34c82cce568a    # sign HEAD (#72094)
for c in $C0 $HEAD; do
    git -C "$REPO" cat-file -e "$c^{commit}" 2>/dev/null || die "$c missing: git -C $REPO fetch origin virdhatchani/sign_sfpu_op_class"
done
mkdir -p "$OUT"; WORK=$OUT/work; mkdir -p "$WORK"
card() { if [[ -n $LOCK ]]; then flock "$LOCK" "$@"; else "$@"; fi; }
mk() {  # mk <dir> <commit>
    git -C "$REPO" worktree remove --force "$1" > /dev/null 2>&1; rm -rf "$1"
    git -C "$REPO" worktree add -f --detach "$1" "$2" > /dev/null 2>&1 || die "worktree add $2 failed"
    ln -sfn "$BUILD/runtime" "$1/runtime"
}
cleanup() { for d in "$WORK/main" "$WORK/branch"; do git -C "$REPO" worktree remove --force "$d" > /dev/null 2>&1; rm -rf "$d"; done
            git -C "$REPO" worktree prune > /dev/null 2>&1; rm -rf "$WORK"; }
trap cleanup EXIT
mk "$WORK/main" $C0; mk "$WORK/branch" $HEAD
echo "[$(date -u +%H:%M:%S)] sprobe: REPO=$REPO BUILD=$BUILD ($(git -C "$BUILD" rev-parse --short=11 HEAD)) OUT=$OUT LOCK=$LOCK" | tee "$OUT/run.log"
i=0
for side in main branch branch main main branch; do
    i=$((i + 1)); tree=$WORK/$side; prof=$WORK/prof_$i; rm -rf "$prof"; mkdir -p "$prof" "$WORK/cache_$side"
    t0=$SECONDS
    ( export TT_METAL_RUNTIME_ROOT=$tree TT_METAL_HOME=$tree ARCH_NAME=$ARCH_NAME TT_METAL_PROFILER_DIR=$prof \
             PYTHONPATH=$BUILD/ttnn:$BUILD:$BUILD/tools TT_METAL_CACHE=$WORK/cache_$side \
             TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1
      unset TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES TT_METAL_WATCHER TT_METAL_DPRINT_CORES TT_METAL_SLOW_DISPATCH_MODE
      cd "$tree" && card timeout -k 60 3600 "$PY" "$L/sprobe.py" "$OUT/${side}_$i.json" ) < /dev/null > "$OUT/${side}_$i.log" 2>&1
    rc=$?; rm -rf "$prof"
    echo "[$(date -u +%H:%M:%S)] run $i ($side): rc=$rc, $((SECONDS - t0)) s" | tee -a "$OUT/run.log"
    [[ $rc == 0 ]] || { tail -30 "$OUT/${side}_$i.log"; die "run $i failed, see $OUT/${side}_$i.log"; }
done
"$PY" "$L/sprobe_sum.py" "$OUT" "$C0" "$HEAD" "$(git -C "$BUILD" rev-parse HEAD)" > "$OUT/BH_SIGN_PROBE.md" || die "summary failed"
echo "[$(date -u +%H:%M:%S)] done: $OUT/BH_SIGN_PROBE.md ($(wc -c < "$OUT/BH_SIGN_PROBE.md") bytes)" | tee -a "$OUT/run.log"
