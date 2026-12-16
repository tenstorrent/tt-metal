# v8 (D-775 follow-up): D (full served env, 1M ctx, reserve 2304) restored in vextra/ctx; run on the FIXED tree (stream_enabled honors moe_stream_forced_off). H2 variants via VX_<label> (default ctx 2304), e.g. VX_M="QWEN4_MOE_STREAM=1" VX_F="QWEN4_MF_DEAD_FOLD=1".
# v7 (D-774 follow-up): E1 = B2 + KV_FMT=e4m3 (ctx 2304); E2 = B2 + ctx 1048576 (reserve 2304); any other label X: extra env from VX_X, ctx from CTX_X (default 2304). Run: REF_DIR=<run_1216_v6> VARIANTS=E1 bash this.
# v5b: D1 = D with QWEN4_QSA_KSPLIT=0 (override).
# v5 (D-774 task): variant D = full served env + 1M ctx + reserve fix.
# v4: B2 now runs with the g2_run page reservation fix (wide_acc commit after d02de77eea1); the v3 paged cells never reserved pages (all lanes dead).
# v3 (D-772): isolate B.  B1 = static slab (PAGED_KV=0) + LIVE_LANES=1 + VERDICT_ADVANCE=0; B2 = B1 + paged bf16 pool (= old B); B3 = B1 + e4m3 pool on the static slab (wide-path e4m3 check); AR ref reused: REF_DIR=<old run> copies its ar_A + prompts.
#!/bin/bash
# v2: v1 failed all cells fast: context 1152 < topk 512 rows (QSA needs ctx 2304 as the e2e window), paged pool needs QWEN4_QSA_LIVE_LANES=1 (pool_users = live lanes) -> added to B/C.
# serve-spec corruption repro window v1 (D-770).  4 fixed GSM8K prompts, greedy, 272 new tokens, K = 7 (QWEN4_WIDE=8), spec_chunk vs the AR reference of the SAME build, one claimed window, cells ONE AT A TIME:
#   ar_A   plain AR (static slab, the reference for every variant: --path ar cannot take the paged pool, ModelOptions.best has no mtp lanes)
#   A  offline env (= the e2e spec_chunk env of D-766)          B  A + QWEN4_PAGED_KV / PAGED_IDX / PAGED_IDX_V2 (bf16 pool; QWEN4_VERDICT_ADVANCE=0 is required by paged: level 2 refuses)
#   C  B + QWEN4_KV_FMT=e4m3                                    D  C + every model-side QWEN4_* of the served spec json (KSPLIT, X=50, LIVE_LANES, FOLD, PAGES 14160, TAILFUSE 0, ...) + context 1048576
# Python = TREE (wide-acc: g2_run --path ar + requests; its JIT cache is the warm b7-serving one).  The served tree differs from it only in chunk_plan / devmerge / mesh / gdn_step (H3).
# Stop rule: DeviceTimeout / 'Setting power state failed' / a hang (cell timeout) -> SIGTERM only, no reset, the claim is kept if a process still holds a chip, exit 9.
# exit: 0 done | 3 preflight/load/claim (retry) | 4 CHIP_HOLD | 9 hang / device error | 2 a cell crashed (the window continues to the next variant, rc kept)
#   env: TREE BUILT PY CH OUT SPEC CELL_TO (3600) LOAD_MAX (4) VARIANTS ("A B C D") NO_AR=1
P=${P:-/home/ttuser/ssinghal/qwen4_program}; CH=${CH:-$P/bin/chips.sh}; TREE=${TREE:-/home/ttuser/ssinghal/wt/qwen4_wide_acc}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}
PY=${PY:-/home/ttuser/ssinghal/main/tt-metal/python_env/bin/python}; TASK=${TASK:-qwen4-ssrepro}; T=models/demos/blackhole/qwen4_35b_a3b; WD=$T/tests/perf/wide
HERE=$(cd "$(dirname "$0")" && pwd); SPEC=${SPEC:-$P/b7/b7-serving/s4/serve_spec/b4_1m_e4m3_tip_k7_vlm_l1s6144.spec.json}
SRVLOG=${SRVLOG:-$P/b7/b7-serving/serve_spec/eval_b4_1216_1013Z/server.log}
OUT=${OUT:-$P/serve_spec_repro/run_$(date -u +%m%d_%H%MZ)}; mkdir -p "$OUT/req" "$OUT/log" "$OUT/prompts"; LOG=$OUT/window.log
if [ -n "$REF_DIR" ]; then cp -n $REF_DIR/prompts/* $OUT/prompts/; cp -n $REF_DIR/req/ar_A.jsonl $OUT/req/; cp -n $REF_DIR/log/ar_A.* $OUT/log/; NO_AR=1; fi
CELL_TO=${CELL_TO:-3600}; LOAD_MAX=${LOAD_MAX:-4}; VARIANTS=${VARIANTS:-D}; KH_CACHE=${KH_CACHE-$P/cache/b7-serving}; TIME_CPUS=${TIME_CPUS:-0-3}
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a "$LOG"; }
host() { nice -n 19 taskset -c "${HOST_CPU:-13}" env OMP_NUM_THREADS=1 "$@"; }
[ -e $P/CHIP_HOLD ] && { say "CHIP_HOLD present"; exit 4; }
for f in $TREE/$WD/g2_run.py $TREE/$WD/e2e_prompts.py $SPEC $BUILT/build; do [ -e "$f" ] || { say "PREFLIGHT: $f missing"; exit 3; }; done
l=$(cut -d' ' -f1 /proc/loadavg); awk -v l=$l -v m=$LOAD_MAX 'BEGIN{exit !(l<=m)}' || [ "${FORCE:-0}" = 1 ] || { say "PREFLIGHT: load1 $l > $LOAD_MAX"; exit 3; }
say "repro window: tree=$TREE ($(git -C $TREE rev-parse --short HEAD)) out=$OUT spec=$SPEC load1=$l variants=$VARIANTS"
# prompts (host only, local data)
if [ ! -s $OUT/prompts/repro_prompts_v1.json ]; then
  host $PY -I $TREE/$WD/e2e_prompts.py --out $OUT/prompts --batch 4 --max-cut 64 2>&1 | tail -n 2 | tee -a "$LOG"
  host $PY -I $HERE/serve_spec_repro_prompts_v1.py $OUT/prompts $OUT/prompts 272 | tee -a "$LOG"
  [ -s $OUT/prompts/repro_prompts_v1.json ] || { say "prompt build failed"; exit 4; }
fi
PF=$OUT/prompts/repro_prompts_v1.json
# D extra env = the model-side QWEN4_* of the served spec json (server / path / admission keys and what the cells set themselves excluded)
DENV=$($PY -I - "$SPEC" <<'PYEOF'
import json, re, sys
e = json.load(open(sys.argv[1]))["device_model_spec"]["env_vars"]
skip = re.compile(r"QWEN4_(ADMISSION|BOOT_FACTS|DFL_|DRAFT_|DRAM_|PREFIX_|SERVER_ROUND_LOG|STEP_TIMING|VISION_ROOT|WEIGHTS_ROOT|PAGED_KV_ROW_BYTES|WIDE|V2_READ0)")
print(" ".join(f"{k}={v}" for k, v in sorted(e.items()) if k.startswith("QWEN4_") and not skip.match(k)))
PYEOF
)
WBASE="QWEN4_WIDE=8 QWEN4_WIDE_WIDTHS=8 QWEN4_QSA_INDEX_K2=1 QWEN4_DFL_TAPS=1 QWEN4_V2_READ0=8 QWEN4_WIDE_FEED=dev QWEN4_WIDE_PLE_BATCH=1 QWEN4_WIDE_COMMIT_BATCH=1 QWEN4_WIDE_GDN=chunk"
CHUNK="QWEN4_GDN_COMMIT_WIDE=1 QWEN4_GDN_DEPTH_OUT=1 QWEN4_GDN_DEPTH_IN_ITEMS=1 QWEN4_GDN_TAPS_PACKED=1 QWEN4_GDN_OUTLINE=1 QWEN4_GDN_CHUNK_OPT=127 QWEN4_GDN_FILL_UNROLL=1"
PG="QWEN4_QSA_LIVE_LANES=1 QWEN4_VERDICT_ADVANCE=0 QWEN4_PAGED_KV=1 QWEN4_PAGED_IDX=1 QWEN4_PAGED_IDX_V2=1"
NP="QWEN4_QSA_LIVE_LANES=1 QWEN4_VERDICT_ADVANCE=0"
vextra() { local x="VX_$1"; case $1 in D) echo "$PG QWEN4_KV_FMT=e4m3 $DENV QWEN4_G2_RESERVE_ROWS=2304";; E1) echo "$PG QWEN4_KV_FMT=e4m3";; E2) echo "$PG QWEN4_G2_RESERVE_ROWS=2304";; *) echo "$PG ${!x}";; esac; }
$CH acquire $TASK 240 0 1 2 3 | tee -a "$LOG"; [ "${PIPESTATUS[0]}" = 0 ] || { say "no claim"; exit 3; }
rel() { if fuser /dev/tenstorrent/* >/dev/null 2>&1; then say "a process still holds a chip: claim KEPT"; else $CH release $TASK | tee -a "$LOG"; fi; }
trap rel EXIT; trap 'exit 143' TERM INT
SCRUB=$(compgen -e | grep '^QWEN4_' | sed 's/^/-u /' | tr '\n' ' ')
CACHE=""; [ -n "$KH_CACHE" ] && CACHE="export TT_METAL_CACHE=$KH_CACHE;"
RC=0
cell() { # cell <label> <path> <context-or-0> <extra env...>
  local lab=$1 path=$2 ctx=$3; shift 3; local envs="$*"
  [ "$path" = ar ] && local wide="" || local wide="$WBASE $CHUNK"
  local ca=""; [ "$ctx" != 0 ] && ca="--context $ctx"
  local a="--path $path --users 4 --prompts-file $PF --kinds '' --new-tokens 272 $ca --ti-dir '' --al-gate 0 --token-gate info --requests-out $OUT/req/$lab.jsonl --out $OUT/log/$lab.jsonl --rounds-out $OUT/log/${lab}_rounds.jsonl"
  [ "$path" != ar ] && a="$a --ring prefill --cold-quartets 0 --drafter mesh --draft-merge host --trace-mb 1024 --trace-draft"
  rm -f $OUT/req/$lab.jsonl; $CH renew $TASK 240 >/dev/null 2>&1; local t1=$(date +%s)
  say "cell $lab ($path ctx=$ctx): $wide $envs"
  timeout -s TERM $CELL_TO $CH run $TASK -- bash -c ". $P/b5/b5-model/p0/p0_tree_env_v1.sh $TREE $BUILT && cd $TREE && $CACHE env $SCRUB TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 $wide $envs bash -c \"env | grep ^QWEN4_ | sort > $OUT/env_${lab#spec_}.txt\" && env $SCRUB TT_METAL_OPERATION_TIMEOUT_SECONDS=120 OMP_NUM_THREADS=1 $wide $envs taskset -c $TIME_CPUS $PY $TREE/$WD/g2_run.py $a" 2>&1 \
    | grep -v -E "UMD|info +\|" | tee $OUT/log/$lab.log | grep -E '^\{"ev": "(built|verdict)"|levers on|DeviceTimeout|power state|Traceback|FATAL' | cut -c1-500 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}; say "cell $lab rc=$RC $(( $(date +%s) - t1 )) s"
  if [ $RC = 124 ] || grep -qE "DeviceTimeout|Setting power state failed" $OUT/log/$lab.log; then
    say "STOP: hang / device error in $lab (SIGTERM only, no reset): see $OUT/log/$lab.log"; exit 9; fi
  grep -h "levers on" $OUT/log/$lab.log | head -n1 > $OUT/banner_${lab#spec_}.txt
}
[ "${NO_AR:-0}" = 1 ] || cell ar_A ar ${CTX_SMALL:-2304} ""
for v in $VARIANTS; do
  ctx=${CTX_SMALL:-2304}; [ "$v" = E2 -o "$v" = D ] && ctx=1048576; c=CTX_$v; [ -n "${!c}" ] && ctx=${!c}
  cell spec_$v spec_chunk $ctx $(vextra $v)
done
VARS="$VARIANTS" host $PY -I $HERE/serve_spec_repro_cmp_v3.py $OUT $SPEC $SRVLOG 2>&1 | tee $OUT/report.txt | tee -a "$LOG"
say "window done"; exit 0
