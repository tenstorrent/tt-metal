#!/bin/bash
# serve_spec_lib_v3.sh = lib_v2 copy (v2 frozen) whose preflight accepts a spec whose TT_METAL_KERNEL_PATH is the sidecar kp (a different tree sharing the pin tree kernel path = warm JIT cache); original header: serve_spec_lib_v2.sh (K-S, KS_B8_B16_SERVE.md, D-759; v1 stays frozen): v1 for any B (env SB = 4 | 8 | 16, SK = the K of the spec; defaults 4 / 7): sourced by serve_spec_boot_window_v2.sh and serve_spec_eval_window_v2.sh.  The claim / health / boot / guard / stop pattern of b7-serving's eval_final_v3.sh and image_eval_server_v1.sh, ONE copy.
# Needs from the caller: O (run dir), WIN (name), CLAIM_MIN, RUN_TO (boot timeout s), and then calls: start_window, boot_server, runc ..., finish via the EXIT trap (set by start_window).  Never edit while a window runs (fixes go in a v2 file).
# Stop rules: SIGTERM only (never SIGKILL, never a reset tool); a server still alive 120 s after SIGTERM is left alone, the claim is NOT released and the window says so (tell the user).
# exit: 0 PASS | 1 a gate FAILED (the run completed) | 2 the server never became ready | 3 no claim / preflight / load (RETRYABLE: the queue retries) | 4 CHIP_HOLD set (not retried) | 5 host data build failed | 6 a forbidden string in the server log / the server died | 7 health probe failed
#       | 8 a client step failed | 9 HANG (a step exceeded its limit) | 10 an eval did not finish its budget (partial)
P=${P:-/home/ttuser/ssinghal/qwen4_program}; B7=$P/b7/b7-serving; S4=$B7/s4; EV=$S4/eval_think; SRV=${SRV:-/home/ttuser/ssinghal/serving}; TIS=${TIS:-$SRV/tt-inference-server}; VENV=${VENV:-$SRV/venv_tis}; VPY=${VPY:-$SRV/venv/bin/python}; TPY=${TPY:-$SRV/venv_tau/bin/python}  # overridable: the dry run fakes them
T=${T:-/home/ttuser/ssinghal/wt/qwen4_serve_spec}; BUILT=${BUILT:-/home/ttuser/ssinghal/wt/qwen4_merged_build}; PYENV=/home/ttuser/ssinghal/main/tt-metal/python_env/bin
TS=$T/models/demos/blackhole/qwen4_35b_a3b/tests/perf/serve_spec; SB=${SB:-4}; SK=${SK:-$(case $SB in 4) echo 7;; 8) echo 3;; 16) echo 1;; esac)}; L1S=${L1S:-6144}; SPEC=${SPEC:-$S4/serve_spec/b${SB}_1m_e4m3_tip_k${SK}_vlm_l1s${L1S}.spec.json}
TASK=${TASK:-qwen4-ss}  # = the claim name AND the JIT cache dir ($P/cache/$TASK): the boot window and the eval window MUST share it (the first one pays the cold compile)
CPIN="nice -n 19 taskset -c 4-7,12-15"; URL=http://127.0.0.1:8000; LOAD_MAX=${LOAD_MAX:-4}
FORBID='Traceback|TT_FATAL|TT_THROW|no prefill slot|d2d fallback|recompute|persistent device allocation AFTER a decode trace|persist_guard|desync|Out of Memory'
say() { echo "$(date -u +%H:%M:%SZ) $*" | tee -a $W; }
CLAIMED=0; SPID=""; SLOG=/dev/null; RENEWER=""; stuck=0; POST=""; STRICT=${STRICT:-1}; WARNED=0
forbid_hit() { grep -naE "$FORBID" $SLOG 2>/dev/null | grep -v "prefix_cache.py.*APC loss" | head -n 1 | grep .; }
alive() { local s; s=$(ps -o state= -p $SPID 2>/dev/null | tr -d ' '); [ -n "$s" ] && [ "$s" != Z ]; }
forbid_check() {  # STRICT=1 (eval window): a forbidden string stops the window (rc 6); STRICT=0 (first boot: the goal is the facts, a benign line must not waste a cold boot): say it once, keep going
  forbid_hit > /dev/null || return 0
  [ $STRICT = 1 ] && stop_window 6 "forbidden string in the server log ($1): $(forbid_hit | cut -c1-200)"
  [ $WARNED = 1 ] || { WARNED=1; say "WARN forbidden string ($1; not stopping, STRICT=0): $(forbid_hit | cut -c1-200)"; grep -naE "$FORBID" $SLOG | grep -v "prefix_cache.py.*APC loss" | head -n 20 | cut -c1-300 > $O/forbid_seen.txt; }
}
mark() { echo "$1 $(wc -l < $SLOG)" >> $O/marks.txt; }
stop_server() {  # SIGTERM only
  [ -n "$SPID" ] || return 0
  say "stopping the server: SIGTERM $SPID"; kill -TERM $SPID 2>/dev/null; for i in $(seq 1 60); do alive || break; sleep 2; done
  stuck=0; alive && { stuck=1; say "SERVER $SPID STILL ALIVE 120 s after SIGTERM: NOT killed; the chips stay held: tell the user (no reset tool)"; }
  rel=$(grep -ac 'release_persistent_capture: done' $SLOG 2>/dev/null); fk=$(grep -ac 'Process manager: force killing remaining process' $SLOG 2>/dev/null)
  say "server stopped; release 'done' lines $rel (expect 1), force-kill lines $fk (expect 0), stuck $stuck"; echo "rel=$rel fk=$fk stuck=$stuck" >> $O/shutdown.txt
  [ -s $SLOG ] && cp -p $SLOG $O/server.log; SPID=""; return $stuck
}
stop_window() { say "STOP rc=$1: $2"; { echo "== STOP rc=$1: $2"; grep -naE "$FORBID" $SLOG | grep -v "prefix_cache.py.*APC loss" | head -n 5 | cut -c1-300; echo "== tail"; tail -n 60 $SLOG | cut -c1-300; } > $O/stop_context.txt 2>/dev/null; exit $1; }
fin() {
  rc=$?; trap - EXIT; [ -n "$RENEWER" ] && kill $RENEWER 2>/dev/null; stop_server; stuck=$?
  [ -n "$POST" ] && [ $rc != 2 ] && [ $rc != 3 ] && [ $rc != 7 ] && { $POST; prc=$?; [ $rc = 0 ] && rc=$prc; }  # the report / gates, also after a failed step (what ran is scored)
  if [ $CLAIMED = 1 ]; then if [ $stuck = 1 ]; then say "claim NOT released (server alive)"; else say "claim: $($P/bin/chips.sh release $TASK 2>&1)"; fi; fi
  say "WINDOW $WIN EXIT rc=$rc; run dir $O"; exit $rc
}
start_window() {  # preflight (rc 3 = retry), then the trap
  umask 077; mkdir -p -m 700 $O; W=$O/window.out; : > $W; : > $O/marks.txt; trap fin EXIT; trap 'exit 143' TERM INT HUP
  [ -e $P/CHIP_HOLD ] && { say "PREFLIGHT: $P/CHIP_HOLD exists (the coordinator's hold on every device): not starting"; exit 4; }
  for f in $SPEC $SPEC.gen.json $TS/serve_spec_facts_v2.py $TS/serve_spec_client_v2.py $T/models/demos/blackhole/qwen4_35b_a3b/ttnn/server/boot_facts.py $P/bin/chips.sh $P/bin/health_1x4.py $BUILT/build; do
    [ -e $f ] || { say "PREFLIGHT: $f missing"; exit 3; }; done
  python3 -I - <<EOF || { say "PREFLIGHT: the spec does not match the tree / its sidecar (regenerate: make_spec_runtime_v2.py gen --B $SB --k $SK --T $T --out $SPEC)"; exit 3; }
import hashlib, json, sys
g = json.load(open("$SPEC.gen.json")); s = json.load(open("$SPEC")); e = s["device_model_spec"]["env_vars"]
ok = hashlib.sha256(open("$SPEC", "rb").read()).hexdigest() == g["spec_sha256"] and g["T"] == "$(realpath $T)" and e["TT_METAL_KERNEL_PATH"] == g.get("kp", g["T"]) and e["QWEN4_DFL_K"] == "$SK" and g["B"] == $SB and int(s["device_model_spec"]["vllm_args"]["max_num_seqs"]) == $SB and (e.get("QWEN4_DFL_DRAFTER") == "1") == ($SK == 1) and json.loads(s["device_model_spec"]["vllm_args"]["additional_config"])["tt"]["l1_small_size"] == $L1S and e["QWEN4_KV_FMT"] == "e4m3" and s["device_model_spec"]["max_context"] == 1048576
sys.exit(0 if ok else 1)
EOF
  l=$(cut -d' ' -f1 /proc/loadavg); awk -v l=$l -v lm=$LOAD_MAX 'BEGIN{exit !(l<=lm)}' || { say "PREFLIGHT: load1 $l > $LOAD_MAX: not starting"; exit 3; }
  say "window $WIN: B=$SB K=$SK spec=$SPEC tree=$T ($(git -C $T rev-parse --short=11 HEAD)) task/cache=$TASK load1=$l claim ${CLAIM_MIN} min"
  [ -z "$(git -C $T status --porcelain --untracked-files=no 2>/dev/null)" ] || say "WARN: $T has uncommitted changes"
}
boot_server() {
  out=$($P/bin/chips.sh acquire $TASK $CLAIM_MIN 0 1 2 3 2>&1); rc=$?; say "$out"; [ $rc = 0 ] && echo "$out" | grep -q '^CLAIMED' || { say "NOT CLAIMED (rc $rc): retryable"; exit 3; }; CLAIMED=1
  ( while sleep 600; do $P/bin/chips.sh renew $TASK 60 > /dev/null 2>&1; done ) & RENEWER=$!
  ( cd $P; for v in $(env | grep -o '^QWEN4_[A-Z0-9_]*'); do unset $v; done; export PATH=$PYENV:$PATH; timeout 180 taskset -c 0-3 $P/bin/chips.sh run $TASK -- $PYENV/python $P/bin/health_1x4.py ) > $O/health.log 2>&1
  grep -q "^HEALTH all_gather ring 1x4 ok = True" $O/health.log && say "health ok" || { say "HEALTH PROBE FAILED: $(tail -n 2 $O/health.log | tr '\n' ';' | cut -c1-300)"; exit 7; }
  RUN_CMD="$VENV/bin/python $TIS/run.py --model Qwen/Qwen3.6-27B --runtime-model-spec-json $SPEC --tt-device p300x2 --workflow server --local-server --tt-metal-home $T --tt-metal-python-venv-dir $VENV --host-weights-dir $SRV/model_dir --no-auth --skip-system-sw-validation --service-port 8000"
  TB=$(date +%s)
  ( cd $TIS; for v in $(env | grep -o '^QWEN4_[A-Z0-9_]*'); do unset $v; done; unset TT_VISIBLE_DEVICES TT_METAL_CACHE TT_MESH_GRAPH_DESC_PATH TT_METAL_OPERATION_TIMEOUT_SECONDS
    export HF_TOKEN=unused-local-weights PYTHONPATH=$T:$BUILT/ttnn PATH=$VENV/bin:$PATH
    exec timeout ${RUN_TO:-7200} taskset -c 0-3 $P/bin/chips.sh run $TASK -- $RUN_CMD ) < /dev/null > $O/run_py.out 2>&1 &
  RP=$!
  while kill -0 $RP 2>/dev/null; do  # early stop: run.py waits for /health up to 5400 s even when the server died
    S0=$(grep -o 'log file: .*' $O/run_py.out 2>/dev/null | head -n 1 | sed 's/^log file: //')
    [ -n "$S0" ] && grep -qE "EngineCore failed to start|Failed to infer device|prefill warmup FAILED|RuntimeError: Engine core initialization failed|desync" "$S0" 2>/dev/null && { say "EARLY STOP: failure in the server log"; kill -TERM $RP; break; }
    sleep 10
  done
  wait $RP; rc=$?; SPID=$(grep -o 'Created local server process PID: [0-9]*' $O/run_py.out | tail -n 1 | grep -o '[0-9]*$'); SLOG=$(grep -o 'log file: .*' $O/run_py.out | head -n 1 | sed 's/^log file: //')
  BS=$(( $(date +%s) - TB )); say "run.py rc=$rc server pid '$SPID' log '$SLOG' boot $BS s"; echo "$SLOG" > $O/server_log_path.txt
  [ $rc = 0 ] && [ -n "$SPID" ] || { say "BOOT FAILED (the JIT cache keeps what compiled: a re-run boots faster): $(tail -n 3 $O/run_py.out | tr '\n' ';' | cut -c1-400)"; exit 2; }
  printf '{"ok": true, "boot_s": %s, "via": "TIS run.py"}\n' $BS > $O/boot_cold.json; mark booted
  forbid_check "boot"
}
runc() {  # runc <name> <timeout s> <out dir> <env KEY=VAL ...> -- <command words>: one guarded client step (stdout -> <out dir>/client_<name>.out); the step's own rc: 3 hang -> 9, anything else non-zero -> 8
  local name=$1 tmo=$2 od=$3; shift 3; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  $P/bin/chips.sh renew $TASK 60 > /dev/null 2>&1; mark $name; mkdir -p $od
  env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false LOGURU_LEVEL=WARNING "${envs[@]}" $CPIN "$@" > $od/client_$name.out 2>&1 & local cp=$! n=0
  while kill -0 $cp 2>/dev/null; do
    sleep 2; n=$((n + 2))
    forbid_hit > /dev/null && [ $STRICT = 1 ] && { kill -TERM $cp 2>/dev/null; wait $cp 2>/dev/null; stop_window 6 "forbidden string in the server log during $name: $(forbid_hit | cut -c1-200)"; }
    alive || { kill -TERM $cp 2>/dev/null; wait $cp 2>/dev/null; stop_window 6 "the server process died during $name"; }
    [ $((n % 300)) -eq 0 ] && say "$name running $n s: $(grep -aE 'EVAL_PROGRESS|TAU_PROGRESS' $od/client_$name.out | tail -n 1)"
    [ $n -ge $tmo ] && { kill -TERM $cp 2>/dev/null; wait $cp 2>/dev/null; stop_window 9 "$name still running after $tmo s: HANG (server SIGTERMed by the exit trap, no reset)"; }
  done
  wait $cp; local rc=$?; say "$(tail -n 1 $od/client_$name.out | cut -c1-300)"
  forbid_check "after $name"
  [ $rc = 0 ] || stop_window $([ $rc = 3 ] && echo 9 || echo 8) "client $name rc $rc: $(tail -n 3 $od/client_$name.out | tr '\n' ';' | cut -c1-300)"
}
