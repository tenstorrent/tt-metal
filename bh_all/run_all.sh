#!/bin/bash
# run_all.sh: Blackhole perf and bit-exactness of twelve SFPU op-class port PRs, main against branch.
#
#   REPO=/path/to/tt-metal bash run_all.sh [key ...]             (default: all twelve, in this order)
#   REPO=/path/to/tt-metal bash run_all.sh sbw elubw hsbw hwbw asbw acbw ahbw lbw   (the eight backward ops)
#
#   ln     #72052  logical_not           virdhatchani/logical_not_sfpu_op_class
#   shift  #72055  binary shifts         virdhatchani/binary_shift_sfpu_op_class
#   cmp    #72081  comparisons to zero   virdhatchani/zero_comparison_sfpu_op_class
#   sign   #72094  sign                  virdhatchani/sign_sfpu_op_class
#   sbw    #72129  sigmoid_bw            virdhatchani/sigmoid_bw_sfpu_op_class
#   elubw  #72130  elu_bw                virdhatchani/elu_bw_sfpu_op_class
#   hsbw   #72131  hardsigmoid_bw        virdhatchani/hardsigmoid_bw_sfpu_op_class
#   hwbw   #72132  hardswish_bw          virdhatchani/hardswish_bw_sfpu_op_class
#   asbw   #72141  asin_bw               virdhatchani/asin_bw_sfpu_op_class
#   acbw   #72142  acos_bw               virdhatchani/acos_bw_sfpu_op_class
#   ahbw   #72140  asinh_bw              virdhatchani/asinh_bw_sfpu_op_class
#   lbw    #72139  logit_bw              virdhatchani/logit_bw_sfpu_op_class
#
# Per PR (README.md has the details):
#   1. tt-llk perf: the op's slice of the LLK perf harness, the branch's first commit ("commit 0": main's kernel plus
#      the new test cases) against its HEAD, interleaved runs; INIT and TILE_LOOP, L1_TO_L1 and MATH_ISOLATE.
#   2. ttnn kernel time (lib/kspan.py: per core timer group) of the op and of the ops that fuse it, main's device sources against the branch's on
#      one host build, alternating runs, median of 40 calls per config per run.
#   3. Bit-exactness of the same ttnn ops, main against branch.
# Results: $OUT/<pr>/{llk_perf.md, ttnn_perf.md, bits.txt}, $OUT/SUMMARY.md and $OUT/results.tgz.
#
# REPO is used for git only: the script fetches each branch and adds detached worktrees of its HEAD and commit 0
# under $OUT/work (removed at the end). REPO's checkout and files are never changed. BUILD (default REPO) supplies
# the host build: python ttnn and _ttnn.so, runtime/ (SFPI for the JIT), and the tt-llk test venv and SFPI if it has
# them. Main's device sources are commit 0's tree, whose device code is main's.
#
# Knobs:  ARCH=blackhole|wormhole   OUT (default ./results_<arch> next to this script)   PY (python with ttnn,
#         default $BUILD/python_env/bin/python)   BUILD   REMOTE (default origin)   SKIP_LLK=1  SKIP_TTNN_PERF=1
#         SKIP_BITS=1   LOCK=<flock file> for a shared card (each card command holds it from outside; the tt-llk
#         runner gets a private lock, since its silence watchdog would count a long lock wait as a hang and reset the
#         card)   NO_CARD_RESET=1 (default; the tt-llk hang watchdog may not run tt-smi -r; 0 allows it)   DRY_SHORT=1 (1 run per side, 2
#         shapes, small bit-exact sets: a smoke test of the pipeline, not numbers for the PRs)   MIN_FREE_GB (default
#         8)   TTNN_TIMEOUT (seconds per ttnn run, default 5400)   KEEP_WORKTREES=1   ALLOW_HOST_DIFF=1
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
L=$HERE/lib
die() { echo "ERROR: $*" >&2; exit 2; }

REPO=$(cd "${REPO:?set REPO to a tt-metal git checkout (see README.md)}" && pwd) || die "REPO not found"
git -C "$REPO" rev-parse --git-dir > /dev/null 2>&1 || die "REPO=$REPO is not a git checkout"
BUILD=$(cd "${BUILD:-$REPO}" && pwd) || die "BUILD not found"
ARCH=${ARCH:-blackhole}
case $ARCH in blackhole) ARCH_NAME=blackhole ;; wormhole) ARCH_NAME=wormhole_b0 ;; *) die "ARCH must be blackhole or wormhole" ;; esac
PY=${PY:-$BUILD/python_env/bin/python}
[[ -x $PY ]] || die "PY=$PY is not executable; set PY to the python that has ttnn (python_env/bin/python)"
[[ -d $BUILD/runtime && -d $BUILD/ttnn/ttnn ]] || die "BUILD=$BUILD has no runtime/ or ttnn/ttnn: build it with ./build_metal.sh"
OUT=${OUT:-$HERE/results_$ARCH}
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
LOCK=${LOCK:-}
REMOTE=${REMOTE:-origin}
export DRY_SHORT=${DRY_SHORT:-0}
MIN_FREE_GB=${MIN_FREE_GB:-8}
TTNN_TIMEOUT=${TTNN_TIMEOUT:-5400}
WORK=$OUT/work
CACHE=$WORK/cache
TAG=$([[ $ARCH == blackhole ]] && echo bh || echo wh)$(date -u +%m%d%H%M%S)
if [[ $DRY_SHORT == 1 ]]; then RUNS=1; else RUNS=3; fi

ALL=(ln shift cmp sign sbw elubw hsbw hwbw asbw acbw ahbw lbw)
PRS=("$@")
(( ${#PRS[@]} )) || PRS=("${ALL[@]}")
for p in "${PRS[@]}"; do [[ " ${ALL[*]} " == *" $p "* ]] || die "unknown PR '$p' (use: ${ALL[*]})"; done

declare -A NUM=([ln]=72052 [shift]=72055 [cmp]=72081 [sign]=72094 [sbw]=72129 [elubw]=72130 [hsbw]=72131 [hwbw]=72132
                [asbw]=72141 [acbw]=72142 [ahbw]=72140 [lbw]=72139)
declare -A NAME=([ln]=logical_not [shift]="binary shifts" [cmp]="comparisons to zero" [sign]=sign
                 [sbw]=sigmoid_bw [elubw]=elu_bw [hsbw]=hardsigmoid_bw [hwbw]=hardswish_bw
                 [asbw]=asin_bw [acbw]=acos_bw [ahbw]=asinh_bw [lbw]=logit_bw)
declare -A BRANCH=([ln]=virdhatchani/logical_not_sfpu_op_class [shift]=virdhatchani/binary_shift_sfpu_op_class
                   [cmp]=virdhatchani/zero_comparison_sfpu_op_class [sign]=virdhatchani/sign_sfpu_op_class
                   [sbw]=virdhatchani/sigmoid_bw_sfpu_op_class [elubw]=virdhatchani/elu_bw_sfpu_op_class
                   [hsbw]=virdhatchani/hardsigmoid_bw_sfpu_op_class [hwbw]=virdhatchani/hardswish_bw_sfpu_op_class
                   [asbw]=virdhatchani/asin_bw_sfpu_op_class [acbw]=virdhatchani/acos_bw_sfpu_op_class
                   [ahbw]=virdhatchani/asinh_bw_sfpu_op_class [lbw]=virdhatchani/logit_bw_sfpu_op_class)
declare -A EXPECT=([ln]=79f730253fd [shift]=31431676eec [cmp]=8698c6a2f8f [sign]=8c578e9103a
                   [sbw]=f10f5390f2e [elubw]=469f043337e [hsbw]=6958e284a22 [hwbw]=8486d166721
                   [asbw]=55043439c53 [acbw]=72df0aecfdf [ahbw]=1ee40ca497a [lbw]=5ea4cea2607)
# tt-llk perf slice: test module, selection, and the mathop names the report keeps. The backward ops select by
# MathOperation (--op, exact): each has one perf test, and a -k substring like "sigmoid_bw" would also pick
# hardsigmoid_bw's test once both are on main.
declare -A LLK_TEST=([ln]=perf_eltwise_unary_sfpu.py [shift]=perf_eltwise_binary_sfpu.py
                     [cmp]=perf_eltwise_unary_sfpu.py [sign]=perf_eltwise_unary_sfpu.py
                     [sbw]=perf_eltwise_binary_sfpu.py [elubw]=perf_eltwise_binary_sfpu.py
                     [hsbw]=perf_eltwise_binary_sfpu.py [hwbw]=perf_eltwise_binary_sfpu.py
                     [asbw]=perf_eltwise_binary_sfpu.py [acbw]=perf_eltwise_binary_sfpu.py
                     [ahbw]=perf_eltwise_binary_sfpu.py [lbw]=perf_eltwise_binary_sfpu.py)
declare -A LLK_SEL=([ln]="--op LogicalNot" [shift]="--k test_perf_eltwise_binary_sfpu_shift"
                    [cmp]="--op EqualZero --op NotEqualZero --op LessThanZero --op GreaterThanZero --op LessThanEqualZero --op GreaterThanEqualZero"
                    [sign]="--op Sign" [sbw]="--op SfpuSigmoidBw" [elubw]="--op SfpuEluBw"
                    [hsbw]="--op SfpuHardsigmoidBw" [hwbw]="--op SfpuHardswishBw"
                    [asbw]="--op SfpuAsinBw" [acbw]="--op SfpuAcosBw" [ahbw]="--op SfpuAsinhBw" [lbw]="--op SfpuLogitBw")
declare -A LLK_RE=([ln]=LogicalNot [shift]='SfpuElw\w*Shift' [cmp]='\w*Zero' [sign]=Sign
                   [sbw]=SfpuSigmoidBw [elubw]=SfpuEluBw [hsbw]=SfpuHardsigmoidBw [hwbw]=SfpuHardswishBw
                   [asbw]=SfpuAsinBw [acbw]=SfpuAcosBw [ahbw]=SfpuAsinhBw [lbw]=SfpuLogitBw)

# ttnn timing groups, "name|label|script|op:dtype list": the ops, dtypes and fused users each PR timed on Wormhole.
groups_of() {
    case $1 in
    ln)
        echo "op|\`ttnn.logical_not\`|kperf_ln.py|bfloat16,int32"
        echo "fused|ops that fuse logical_not|fperf.py|add_post_lnot:bfloat16,add_post_lnot:int32,add_post_lnot:uint32,add_post_lnot:uint16,add_lhs_lnot:bfloat16,add_lhs_lnot:int32,add_lhs_lnot:uint32,add_lhs_lnot:uint16,mul_post_lnot:bfloat16,mul_post_lnot:int32,chain_abs_lnot:bfloat16" ;;
    shift)
        echo "op|\`ttnn.bitwise_left_shift\`, \`bitwise_right_shift\` and \`logical_right_shift\`|kperf_shift.py|lshift:int32,rshift:int32,rshift:uint32,rshift:uint16,lrshift:int32" ;;
    cmp)
        echo "op|\`ttnn.eqz\` ... \`ttnn.lez\` and \`ttnn.logical_and/or/xor\`|kperf_cmp.py|eqz:bfloat16,nez:bfloat16,gtz:bfloat16,gez:bfloat16,ltz:bfloat16,lez:bfloat16,eqz:int32,nez:int32,gtz:int32,gez:int32,ltz:int32,lez:int32,nez:float32,gez:float32,eqz:uint32,nez:uint16,logical_and:bfloat16,logical_or:bfloat16,logical_xor:bfloat16,logical_and:int32,logical_or:int32,logical_xor:int32"
        echo "fused|\`ttnn.eq\` ... \`ttnn.le\` on block floats and the fused uses|fperf.py|eq:bfloat8_b,ne:bfloat8_b,gt:bfloat8_b,ge:bfloat8_b,lt:bfloat8_b,le:bfloat8_b,eq_scalar:bfloat8_b,ne_scalar:bfloat8_b,gt_scalar:bfloat8_b,ge_scalar:bfloat8_b,lt_scalar:bfloat8_b,le_scalar:bfloat8_b,eq:bfloat4_b,gt:bfloat4_b,add_post_gtz:bfloat16,add_post_gtz:int32,add_post_eqz:bfloat16,add_post_eqz:int32,add_lhs_nez:bfloat16,add_lhs_nez:int32,chain_abs_eqz:bfloat16"
        echo "moe|\`ttnn.moe\`|moeperf.py|" ;;
    sign)
        echo "op|\`ttnn.sign\`|kperf_sign.py|bfloat16,float32"
        echo "fused|ops that fuse sign|fperf.py|add_post_sign:bfloat16,mul_lhs_sign:bfloat16,mul_scalar_lhs_sign:bfloat16,chain_neg_sign:bfloat16,add_post_sign:float32" ;;
    # The backward ops reach their tile API only through one fused bfloat16 program each (other dtypes run the
    # composite), so each PR timed bfloat16 alone; elu_bw also timed celu_bw, which runs the same kernel at alpha 1.
    sbw)
        echo "op|\`ttnn.sigmoid_bw\`|kperf_sbw.py|bfloat16" ;;
    elubw)
        echo "op|\`ttnn.elu_bw\` and \`ttnn.celu_bw\` (alpha 1)|kperf_elubw.py|elu_bw,celu_bw" ;;
    hsbw)
        echo "op|\`ttnn.hardsigmoid_bw\`|kperf_hsbw.py|bfloat16" ;;
    hwbw)
        echo "op|\`ttnn.hardswish_bw\`|kperf_hwbw.py|bfloat16" ;;
    asbw)
        echo "op|\`ttnn.asin_bw\`|kperf_asbw.py|bfloat16" ;;
    acbw)
        echo "op|\`ttnn.acos_bw\`|kperf_acbw.py|bfloat16" ;;
    ahbw)
        echo "op|\`ttnn.asinh_bw\`|kperf_ahbw.py|bfloat16" ;;
    lbw)
        echo "op|\`ttnn.logit_bw\`|kperf_lbw.py|bfloat16" ;;
    esac
}

# Start from empty caches: a run killed before its cleanup leaves JIT kernels (TT_METAL_CACHE) and tt-llk ELFs
# (RUNNER_TEMP) that are keyed by kernel path and variant, not by source, so a later run would load them.
rm -rf "$CACHE" "$WORK"/rt_* "$WORK"/prof_*
mkdir -p "$WORK" "$CACHE"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
card() { if [[ -n $LOCK ]]; then flock "$LOCK" "$@"; else "$@"; fi; }
set_status() {  # set_status <pr> <stage> <value>
    local f=$OUT/$1/status.txt
    touch "$f"
    { grep -v "^$2=" "$f"; echo "$2=$3"; } > "$f.tmp"
    mv "$f.tmp" "$f"
}
free_gb() { df -P -BG "$1" | awk 'NR == 2 { gsub("G", "", $4); print $4 }'; }
disk_ok() {
    local d f
    for d in "$OUT" /; do
        f=$(free_gb "$d")
        if (( f < MIN_FREE_GB )); then log "STOP: ${f} GB free on the filesystem of $d (MIN_FREE_GB=$MIN_FREE_GB)"; return 1; fi
    done
}

# Anything that would change the measured kernels or the device setup.
for v in TT_METAL_SIMULATOR TT_METAL_SIMULATOR_HOME TT_METAL_DISABLE_SFPLOADMACRO TT_METAL_SLOW_DISPATCH_MODE \
         TT_METAL_WATCHER TT_METAL_DPRINT_CORES TT_METAL_DEVICE_PROFILER TT_METAL_CACHE TT_METAL_PROFILER_DIR LLK_HOME; do
    if [[ -n ${!v:-} ]]; then log "unsetting $v=${!v}"; unset "$v"; fi
done
# NO_CARD_RESET=1: a tt-smi that refuses, first on the tt-llk runner's PATH.
LLK_PATH=$PATH
if [[ ${NO_CARD_RESET:-1} == 1 ]]; then
    mkdir -p "$WORK/shim"
    printf '#!/bin/sh\necho "tt-smi $* blocked by run_all.sh (NO_CARD_RESET=1)" >&2\nexit 1\n' > "$WORK/shim/tt-smi"
    chmod +x "$WORK/shim/tt-smi"
    LLK_PATH=$WORK/shim:$PATH
fi
if [[ -f $BUILD/build/CMakeCache.txt ]] && grep -q '^ENABLE_TRACY:BOOL=OFF' "$BUILD/build/CMakeCache.txt"; then
    log "BUILD has Tracy off (ENABLE_TRACY=OFF): the ttnn kernel-time stage needs it, skipping that stage"
    SKIP_TTNN_PERF=1
fi
BUILD_HEAD=$(git -C "$BUILD" rev-parse HEAD 2>/dev/null || echo unknown)
STARTED=$(date -u +'%Y-%m-%d %H:%M')
log "run_all: ARCH=$ARCH PRs=${PRS[*]} REPO=$REPO BUILD=$BUILD ($BUILD_HEAD) PY=$PY OUT=$OUT LOCK=${LOCK:-none} DRY_SHORT=$DRY_SHORT runs/side=$RUNS"
disk_ok || exit 3

# ---- worktrees and the tt-llk test environment -------------------------------------------------------------
CREATED=()
rm_worktree() {
    git -C "$REPO" worktree remove --force "$1" > /dev/null 2>&1 || rm -rf "$1"
    git -C "$REPO" worktree prune > /dev/null 2>&1 || true
}
VENV="" SFPI=""
llk_env() {  # llk_env <a worktree>: the tt-llk test venv and SFPI, BUILD's if it has them, else $OUT/llk_env
    [[ -n $VENV ]] && return 0
    local t=$1/tt_metal/tt-llk/tests b=$BUILD/tt_metal/tt-llk/tests
    if [[ -x $b/.venv/bin/pytest ]]; then VENV=$(readlink -f "$b/.venv")
    else
        VENV=$OUT/llk_env/.venv
        if [[ ! -x $VENV/bin/pytest ]]; then
            log "creating the tt-llk test venv in $VENV"
            python3 -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip uv \
                && "$VENV/bin/uv" pip install -q --python "$VENV/bin/python" --index-strategy unsafe-best-match -r "$t/requirements.txt" \
                >> "$OUT/llk_env.log" 2>&1 || { log "tt-llk venv setup FAILED, see llk_env.log"; VENV=""; return 1; }
        fi
    fi
    if [[ -f $b/sfpi/sfpi.version ]]; then SFPI=$(readlink -f "$b/sfpi")
    else
        SFPI=$OUT/llk_env/sfpi
        (cd "$t" && ./install_sfpi.sh --dest "$SFPI") >> "$OUT/llk_env.log" 2>&1 || { log "SFPI install FAILED, see llk_env.log"; VENV=""; return 1; }
    fi
    log "tt-llk venv $VENV, SFPI $SFPI ($(cat "$SFPI/sfpi.version" 2>/dev/null))"
}
add_worktree() {  # add_worktree <dir> <commit>
    [[ -e $1 ]] && rm_worktree "$1"
    git -C "$REPO" worktree add -f --detach "$1" "$2" > /dev/null 2>&1 || return 1
    CREATED+=("$1")
    ln -sfn "$BUILD/runtime" "$1/runtime"
    if [[ -n $VENV ]]; then
        ln -sfn "$VENV" "$1/tt_metal/tt-llk/tests/.venv"
        ln -sfn "$SFPI" "$1/tt_metal/tt-llk/tests/sfpi"
    fi
}

FINISHED=0
finish() {
    [[ $FINISHED == 1 ]] && return
    FINISHED=1
    if [[ ${KEEP_WORKTREES:-0} != 1 ]]; then for w in "${CREATED[@]}"; do rm_worktree "$w"; done; fi
    rm -rf "$CACHE" "$WORK"/rt_* "$WORK"/prof_*
    [[ ${KEEP_WORKTREES:-0} == 1 ]] || rm -rf "$WORK"
    local done_prs=()
    for p in "${ALL[@]}"; do [[ -f $OUT/$p/status.txt ]] && done_prs+=("$p"); done
    if (( ${#done_prs[@]} )); then
        "$PY" "$L/summary.py" "$OUT" "${done_prs[@]}" > /dev/null 2>> "$OUT/run.log" || log "summary.py failed"
        (cd "$OUT" && tar -czf results.tgz --exclude='*.pt' SUMMARY.md run.log "${done_prs[@]}" 2>/dev/null)
        log "done: $OUT/SUMMARY.md ($OUT/results.tgz)"
    fi
}
trap 'log "interrupted"; finish; exit 130' INT TERM
trap finish EXIT

# ---- per-stage runners -----------------------------------------------------------------------------------
tree_of() { if [[ $2 == main ]]; then echo "$WORK/$1_c0"; else echo "$WORK/$1_head"; fi; }
ttnn_py() {  # ttnn_py <perf|plain> <pr> <main|branch> <cache tag> <log> <python args...>
    local mode=$1 pr=$2 side=$3 ctag=$4 lg=$5
    shift 5
    local tree prof rc
    tree=$(tree_of "$pr" "$side")
    prof=$WORK/prof_${pr}_${ctag}_${side}_$$
    rm -rf "$prof"
    mkdir -p "$prof" "$CACHE/${pr}_${ctag}_$side"
    (
        export TT_METAL_RUNTIME_ROOT=$tree TT_METAL_HOME=$tree ARCH_NAME=$ARCH_NAME TT_METAL_PROFILER_DIR=$prof \
               PYTHONPATH=$BUILD/ttnn:$BUILD:$BUILD/tools TT_METAL_CACHE=$CACHE/${pr}_${ctag}_$side
        if [[ $mode == perf ]]; then
            # lib/kspan.py reads the raw device log after each read, so dumping to files stays on
            export TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1
            unset TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES
        fi
        cd "$tree" && card timeout -k 60 "$TTNN_TIMEOUT" "$PY" "$@"
    ) < /dev/null > "$lg" 2>&1
    rc=$?
    rm -rf "$prof"
    return $rc
}

llk() {  # llk <pr> <base|cur> <compile|simulate> <iter>
    local pr=$1 side=$2 cmd=$3 it=$4 wt hold=() sel=()
    if [[ $side == base ]]; then wt=$WORK/${pr}_c0/tt_metal/tt-llk; else wt=$WORK/${pr}_head/tt_metal/tt-llk; fi
    read -r -a sel <<< "${LLK_SEL[$pr]}"
    [[ $cmd == simulate && -n $LOCK ]] && hold=(flock "$LOCK")
    [[ $cmd == compile ]] && rm -rf "$WORK/rt_${pr}_$side"  # each side compiles from scratch
    mkdir -p "$WORK/rt_${pr}_$side"
    echo "=== $side $cmd $it $(date -u +%T)" >> "$D/logs/llk.log"
    (cd "$wt" && PATH=$LLK_PATH RUNNER_TEMP=$WORK/rt_${pr}_$side "${hold[@]}" bash .claude/scripts/run_test.sh "$cmd" \
        --worktree "$wt" --arch "$ARCH" --test "${LLK_TEST[$pr]}" --perf "${sel[@]}" --run-tag "${TAG}_${pr}_${side}_$it" \
        --lock "$WORK/private.lock") < /dev/null >> "$D/logs/llk.log" 2>&1
}

llk_stage() {  # tt-llk perf, commit 0 (base) against HEAD (cur)
    local pr=$1 s it order rc wt mod=${LLK_TEST[$1]%.py}
    [[ -n $VENV ]] || { set_status "$pr" llk "FAILED (no tt-llk venv)"; return 1; }
    mkdir -p "$D/llk_csv"
    for s in base cur; do
        llk "$pr" "$s" compile 0; rc=$?
        if (( rc )); then log "$pr tt-llk $s compile FAILED (exit $rc), see $pr/logs/llk.log"; set_status "$pr" llk "FAILED ($s compile)"; return 1; fi
        log "$pr tt-llk $s compile ok"
    done
    for ((it = 1; it <= RUNS; it++)); do
        if (( it % 2 )); then order="base cur"; else order="cur base"; fi
        for s in $order; do
            disk_ok || { set_status "$pr" llk "STOPPED (disk)"; return 3; }
            llk "$pr" "$s" simulate "$it"; rc=$?
            if [[ $s == base ]]; then wt=$WORK/${pr}_c0/tt_metal/tt-llk; else wt=$WORK/${pr}_head/tt_metal/tt-llk; fi
            cp "$wt/perf_data/runs/${TAG}_${pr}_${s}_$it/$mod/$mod.csv" "$D/llk_csv/${s}_$it.csv" 2> /dev/null
            if (( rc )); then log "$pr tt-llk $s simulate $it FAILED (exit $rc), see $pr/logs/llk.log"; set_status "$pr" llk "FAILED ($s simulate $it, exit $rc)"; return 1; fi
            log "$pr tt-llk $s simulate $it ok"
        done
    done
    rm -rf "$WORK/rt_${pr}"_*
    "$PY" "$L/llk_perf_cmp.py" "$D/llk_csv" "${LLK_RE[$pr]}" "#${NUM[$pr]} ${NAME[$pr]}: tt-llk perf ($ARCH), commit 0 -> HEAD" \
        "$D/llk_perf.md" "$D/llk.json" >> "$D/logs/llk.log" 2>&1 \
        && set_status "$pr" llk ok || { set_status "$pr" llk "FAILED (no rows)"; return 1; }
}

ttnn_group() {  # ttnn_group <pr> <name> <label> <script> <combos>
    local pr=$1 g=$2 label=$3 script=$4 combos=$5 i=0 s o t0 order mains=() branches=() args
    if (( RUNS == 1 )); then order="main branch"; else order="main branch branch main main branch"; fi
    mkdir -p "$D/ttnn"
    for s in $order; do
        i=$((i + 1))
        disk_ok || { set_status "$pr" "ttnn_$g" "STOPPED (disk)"; return 3; }
        o=$D/ttnn/${g}_${s}_$i
        args=("$L/$script" "$o.json")
        [[ -n $combos ]] && args+=("$combos")
        t0=$SECONDS
        if ! ttnn_py perf "$pr" "$s" "$g" "$o.log" "${args[@]}"; then
            log "$pr ttnn $g $s run $i FAILED, see $pr/ttnn/${g}_${s}_$i.log"
            set_status "$pr" "ttnn_$g" "FAILED ($s run $i)"
            rm -rf "$CACHE/${pr}_${g}"_*
            return 1
        fi
        log "$pr ttnn $g $s run $i ok ($((SECONDS - t0)) s)"
        if [[ $s == main ]]; then mains+=("$o.json"); else branches+=("$o.json"); fi
    done
    rm -rf "$CACHE/${pr}_${g}"_*
    "$PY" "$L/kcmp.py" "$D/ttnn_$g.md" "$D/ttnn_$g.json" "#${NUM[$pr]} ${NAME[$pr]}: $label ($ARCH)" "${mains[@]}" -- "${branches[@]}" \
        > /dev/null 2>> "$D/logs/ttnn.log" && set_status "$pr" "ttnn_$g" ok || set_status "$pr" "ttnn_$g" "FAILED (compare)"
}

bits_stage() {
    local pr=$1 s ok=1 small="" b=$D/bits
    mkdir -p "$b"
    : > "$D/bits.txt"
    for s in main branch; do
        disk_ok || { set_status "$pr" bits "STOPPED (disk)"; return 3; }
        case $pr in
        ln | sign)
            ttnn_py plain "$pr" "$s" bits "$b/bits_$s.log" "$L/bits_$pr.py" "$b/$s" || ok=0 ;;
        shift)
            [[ $DRY_SHORT == 1 ]] && small=small
            ttnn_py plain "$pr" "$s" bits "$b/bits_$s.log" "$L/bits_shift.py" "$b/$s" $small || ok=0
            ttnn_py plain "$pr" "$s" bits "$b/lls_$s.log" "$L/bits_shift_lls.py" "$b/lls_$s.pt" || ok=0 ;;
        cmp)
            [[ $DRY_SHORT == 1 ]] && small=quick
            ttnn_py plain "$pr" "$s" bits "$b/bits_$s.log" "$L/bits_cmp.py" "$b/cmp_$s.json" $small || ok=0
            ttnn_py plain "$pr" "$s" bits "$b/bf8_$s.log" "$L/bits_cmp_bf8.py" "$b/bf8_$s.json" || ok=0 ;;
        sbw | elubw | hsbw | hwbw | asbw | acbw | ahbw | lbw)
            # smaller sets for elubw, hwbw, asbw and acbw; sbw, hsbw, ahbw and lbw always run in full
            [[ $DRY_SHORT == 1 ]] && small=quick
            ttnn_py plain "$pr" "$s" bits "$b/bits_$s.log" "$L/bits_$pr.py" "$b/$s" $small || ok=0 ;;
        esac
        (( ok )) || { log "$pr bit-exact $s FAILED, see $pr/bits/"; set_status "$pr" bits "FAILED ($s run)"; rm -rf "$CACHE/${pr}_bits"_*; return 1; }
        log "$pr bit-exact $s ok"
    done
    rm -rf "$CACHE/${pr}_bits"_*
    case $pr in
    ln | sign | sbw | elubw | hsbw | hwbw | asbw | acbw | ahbw | lbw) "$PY" "$L/bitcmp_pt.py" "$b/main" "$b/branch" >> "$D/bits.txt" 2>&1 || ok=0 ;;
    shift)
        "$PY" "$L/bitcmp_shift.py" "$b/main" "$b/branch" >> "$D/bits.txt" 2>&1 || ok=0
        "$PY" "$L/bitcmp_extra.py" lls "$b/lls_main.pt" "$b/lls_branch.pt" >> "$D/bits.txt" 2>&1 || ok=0 ;;
    cmp)
        "$PY" "$L/bitcmp_cmp.py" "$b/cmp_main.json" "$b/cmp_branch.json" >> "$D/bits.txt" 2>&1 || ok=0
        "$PY" "$L/bitcmp_extra.py" bf8 "$b/bf8_main.json" "$b/bf8_branch.json" >> "$D/bits.txt" 2>&1 || ok=0 ;;
    esac
    rm -rf "$b/main" "$b/branch" "$b"/*.pt  # raw words: up to a few hundred MB per side
    if (( ok )); then echo BIT-EXACT > "$D/bits.status"; else echo MISMATCH > "$D/bits.status"; fi
    set_status "$pr" bits "$(cat "$D/bits.status")"
    log "$pr bit-exactness: $(cat "$D/bits.status")"
}

# ---- per PR ----------------------------------------------------------------------------------------------
# op_class_commit <head>: the branch's op-class commit. Its subject is "[LLK] [SFPU] <Class> [as an [SFPU]] op class,
# <what> through it" on all twelve branches ("as an SFPU op class" made two subjects too long). Only subjects are
# matched, newest first on the first-parent line, so a body that mentions the op class can't match. The later
# "<Class> tests through the op class" commit has no "op class," and main's own op-class ports ("Prelu as an SFPU op
# class (#71373)") have no ", ... through it". Optimization commits after the tests commit ("AsinhBw: unroll the row
# loop by eight") have no "op class," either. Commit 0 is this commit's parent; setup_pr checks that it changes only
# tt-llk tests.
op_class_commit() {
    git -C "$REPO" log --first-parent --format='%H %s' -n 40 "$1" \
        | grep -E -m1 '^[0-9a-f]{40} \[LLK\] \[SFPU\] [A-Za-z0-9]+ (as an (SFPU )?)?op class, .+ through it$' | cut -d' ' -f1
}

setup_pr() {  # resolve HEAD, commit 0 and main; add the two worktrees; write meta.txt
    local pr=$1 head oc c0 mainpt nontest defs hostdiff note="" g
    if git -C "$REPO" fetch -q --no-tags "$REMOTE" "${BRANCH[$pr]}" >> "$D/logs/git.log" 2>&1; then
        head=$(git -C "$REPO" rev-parse FETCH_HEAD)
    elif git -C "$REPO" cat-file -e "${EXPECT[$pr]}^{commit}" 2> /dev/null; then
        head=$(git -C "$REPO" rev-parse "${EXPECT[$pr]}")
        note="fetch of ${BRANCH[$pr]} failed; used ${EXPECT[$pr]}."
    else
        log "$pr: cannot fetch ${BRANCH[$pr]} from $REMOTE (see $pr/logs/git.log)"
        return 1
    fi
    [[ $head == "$(git -C "$REPO" rev-parse "${EXPECT[$pr]}" 2> /dev/null)" ]] || note+=" Branch head is not ${EXPECT[$pr]} (the head this script was written for)."
    # Commit 0 is the parent of the op-class commit. No fallback: a guessed commit 0 would measure the wrong pair.
    oc=$(op_class_commit "$head")
    [[ -n $oc ]] || { log "$pr: no op-class commit ('[LLK] [SFPU] <Class> ... op class, ... through it') in the last 40 commits of $head"; return 1; }
    c0=$(git -C "$REPO" rev-parse "$oc^")
    mainpt=$(git -C "$REPO" rev-parse "$c0^")
    # Commit 0 must be main's device code plus tests. The backward ops' commit 0 also adds the op to Wormhole's
    # BinaryOp enum in tt-llk's ckernel_defs.h (Blackhole's enum has it already). The new tests need the value; main's
    # kernels in commit 0 don't use it. That file may therefore gain enumerator and comment lines, and nothing else.
    defs=tt_metal/tt-llk/tt_llk_wormhole_b0/common/inc/ckernel_defs.h
    nontest=$(git -C "$REPO" diff --name-only "$mainpt" "$c0" -- . ':(exclude)tt_metal/tt-llk/tests' ":(exclude)$defs")
    if [[ -n $(git -C "$REPO" diff -U0 "$mainpt" "$c0" -- "$defs" | grep -E '^[-+]' | grep -v -E '^(\+\+\+|---) ' \
                | grep -v -E '^\+[[:space:]]*(//.*|[A-Z][A-Z0-9_]* *= *[0-9]+,)$') ]]; then
        nontest+=" $defs (more than added BinaryOp values)"
    fi
    if [[ -n $nontest ]]; then log "$pr: commit 0 $(git -C "$REPO" log -1 --format=%h "$c0") changes more than tt-llk tests: $nontest"; return 1; fi
    # The host build must match main's host code: the branches change only device code, tt-llk and docs. models/ is
    # left out too: no script here imports it and no kernel these ops compile is in it. Main's commits from
    # 8c74ac580a4 (the Blackhole build) to 84cf6a9540a (the main all twelve branches are on) change host files only in
    # models/, tt-train/, the MoE block op (ttnn/.../experimental/moe_block) and its tests, and a CI test list. No
    # script here loads them and none of the ops measured here calls the MoE block, so the check leaves them out.
    if git -C "$REPO" cat-file -e "$BUILD_HEAD^{commit}" 2> /dev/null; then
        hostdiff=$(git -C "$REPO" diff --name-only "$BUILD_HEAD" "$mainpt" -- . ':(exclude)tt_metal/hw' ':(exclude)tt_metal/tt-llk' ':(exclude)docs' \
            ':(exclude)models' ':(exclude)tt-train' ':(exclude)ttnn/cpp/ttnn/operations/experimental/moe_block' \
            ':(exclude)tests/ttnn/unit_tests/operations/experimental/moe_block' \
            ':(exclude)tests/ttnn/integration_tests/deepseek_moe' ':(exclude)tests/pipeline_reorg' | head -5)
        if [[ -n $hostdiff ]]; then
            log "$pr: BUILD ($BUILD_HEAD) host code differs from main $(git -C "$REPO" log -1 --format=%h "$mainpt"): $hostdiff ..."
            if [[ ${ALLOW_HOST_DIFF:-0} != 1 ]]; then log "$pr: build at main or one of the branches, or set ALLOW_HOST_DIFF=1"; return 1; fi
            note+=" Host build differs from main (ALLOW_HOST_DIFF=1)."
        fi
    else
        note+=" Could not check the host build against main."
    fi
    add_worktree "$WORK/${pr}_head" "$head" || { log "$pr: worktree add failed"; return 1; }
    if [[ ${SKIP_LLK:-0} != 1 && -z $VENV ]]; then
        llk_env "$WORK/${pr}_head" && ln -sfn "$VENV" "$WORK/${pr}_head/tt_metal/tt-llk/tests/.venv" \
            && ln -sfn "$SFPI" "$WORK/${pr}_head/tt_metal/tt-llk/tests/sfpi"
    fi
    add_worktree "$WORK/${pr}_c0" "$c0" || { log "$pr: worktree add failed"; return 1; }
    {
        echo "pr=${NUM[$pr]}"; echo "name=${NAME[$pr]}"; echo "branch=${BRANCH[$pr]}"
        echo "head=$head"; echo "c0=$c0"; echo "main=$mainpt"; echo "arch=$ARCH"; echo "dry_short=$DRY_SHORT"
        echo "runs_per_side=$RUNS"; echo "build_head=$BUILD_HEAD"; echo "started=$STARTED"; echo "note=${note# }"
        echo "groups=$(groups_of "$pr" | cut -d'|' -f1 | paste -sd,)"
        groups_of "$pr" | while IFS='|' read -r g label _; do echo "label_$g=$label"; done
    } > "$D/meta.txt"
    log "$pr #${NUM[$pr]}: HEAD $(git -C "$REPO" log -1 --format='%h %s' "$head")"
    log "$pr: commit 0 $(git -C "$REPO" log -1 --format='%h %s' "$c0"); main $(git -C "$REPO" log -1 --format=%h "$mainpt")${note:+; note:$note}"
}

for pr in "${PRS[@]}"; do
    D=$OUT/$pr
    rm -rf "$D"
    mkdir -p "$D/logs"
    : > "$D/status.txt"
    disk_ok || break
    if ! setup_pr "$pr"; then set_status "$pr" setup FAILED; continue; fi
    set_status "$pr" setup ok
    if [[ ${SKIP_LLK:-0} == 1 ]]; then set_status "$pr" llk skipped; else llk_stage "$pr"; fi
    if [[ ${SKIP_TTNN_PERF:-0} == 1 ]]; then
        set_status "$pr" ttnn skipped
    else
        : > "$D/ttnn_perf.md"
        mapfile -t TGROUPS < <(groups_of "$pr")
        for line in "${TGROUPS[@]}"; do
            IFS='|' read -r g label script combos <<< "$line"
            ttnn_group "$pr" "$g" "$label" "$script" "$combos"
            [[ -f $D/ttnn_$g.md ]] && { cat "$D/ttnn_$g.md"; echo; } >> "$D/ttnn_perf.md"
        done
    fi
    if [[ ${SKIP_BITS:-0} == 1 ]]; then set_status "$pr" bits skipped; else bits_stage "$pr"; fi
    if [[ ${KEEP_WORKTREES:-0} != 1 ]]; then rm_worktree "$WORK/${pr}_head"; rm_worktree "$WORK/${pr}_c0"; fi
    log "$pr finished: $(paste -sd' ' "$D/status.txt")"
done
finish
grep -q -E 'FAILED|STOPPED|MISMATCH' "$OUT"/*/status.txt 2> /dev/null && exit 1
exit 0
