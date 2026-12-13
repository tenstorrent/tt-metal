#!/bin/bash
# serve_run.sh: ONE script that starts the vLLM TT server, waits healthy, runs requests, stops the server.
# It opens the boards, so run it ONLY under the device-job runner:
#   tools/devjob.sh serve_standin 1800 tools/serve_run.sh --profile standin [--tests] [--bench]
#   tools/devjob.sh serve_qwen4   3600 tools/serve_run.sh --profile qwen4   [--tests]
#
# Profiles (env overrides win over profile defaults):
#   standin : IFM/K2-Horizon-7B through its in-tree QB2 adapter (stand-in for plugin/infra checks).
#   qwen4   : Qwen/Qwen4-35B-A3B through tt/generator_vllm.py (skeleton now, real model later).
# Options: --tests  run the plugin tests/tt smoke suite against the live server
#          --keep   leave the server running after the probe (YOU must stop it; never leave it idle)
#          --probe-only  skip the plugin suite (default)
# Env: SERVE_WATCHDOG_S (0: off; > 0: engine-stall watchdog, restarts a stuck server, see watchdog()); SERVED_CHECK=1 (tools/served_check.py); HEARTBEAT_S (60: a metrics line while the server progresses); EVAL_CMD="..." runs an eval in eval_env against the live server ($URL,
#      $MODEL_NAME exported), output in eval.log, before the server stops
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL_DIR=$(cd "$HERE/.." && pwd)                    # .../models/autoports/qwen_qwen4_35b_a3b
BRINGUP=${BRINGUP:-/home/ubuntu/bringup}
TT_METAL_HOME=${TT_METAL_HOME:-$BRINGUP/tt-metal}
VENV=${VENV:-$BRINGUP/vllm_env}
PLUGIN=${PLUGIN:-$BRINGUP/plugin}
PROFILE=standin; RUN_TESTS=0; KEEP=0
while [ $# -gt 0 ]; do case $1 in
  --profile) PROFILE=$2; shift 2;;
  --tests) RUN_TESTS=1; shift;;
  --keep) KEEP=1; shift;;
  --probe-only) RUN_TESTS=0; shift;;
  *) echo "unknown arg $1"; exit 2;; esac; done

export HF_HOME=${HF_HOME:-$BRINGUP/hf}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# devjob SNAPSHOT=1 puts the frozen model folder first on PYTHONPATH: keep it first, so the server (and its EngineCore)
# import the snapshot's model code, not the live tree (which other agents edit while the server runs)
SNAP_PP=""; case "${PYTHONPATH:-}" in "$BRINGUP"/snapshots/*) SNAP_PP="${PYTHONPATH%%:*}:";; esac
# SERVE_PP (tbperf A): extra entries put first (e.g. a plugin copy's src, the offload spec dir); unset: unchanged
export TT_METAL_HOME PYTHONPATH="${SERVE_PP:+$SERVE_PP:}$SNAP_PP$TT_METAL_HOME:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools"
[ -n "$SNAP_PP" ] && echo "[serve_run] model code from snapshot ${SNAP_PP%:}"
export MESH_DEVICE=${MESH_DEVICE:-P300x2}
export TT_METAL_TRACE_ALLOC_TRACKING=1            # before ttnn is imported (ttnn-traps)
export VLLM_SERVER_DEV_MODE=${VLLM_SERVER_DEV_MODE:-1}   # POST /reset_prefix_cache
export VLLM_ENABLE_V1_MULTIPROCESSING=${VLLM_ENABLE_V1_MULTIPROCESSING:-1}
PORT=${PORT:-8000}
# plugin tests that need the server's max_num_batched_tokens (chunked prefill budget; vllm serve default 2048)
PYTEST_ARGS=${PYTEST_ARGS:---tt-chunked-prefill-budget ${MAX_BATCHED:-2048}}
RUNID=$(date -u +%Y%m%dT%H%M%S)_$PROFILE
OUT=${OUT:-$BRINGUP/serve_logs/$RUNID}; mkdir -p "$OUT"
SERVER_LOG=$OUT/server.log; REPLY_LOG=$OUT/reply_log.jsonl   # reply log: see tools/serve_probe.py / SERVING.md
export TT_SERVE_REPLY_LOG=$REPLY_LOG

case $PROFILE in
standin)
  MODEL=${MODEL:-$HF_HOME/hub/models--IFM--K2-Horizon-7B/snapshots/036114ce8d46c32b24c15423211069abb9c5d25e}
  SERVED=${SERVED:-IFM/K2-Horizon-7B}
  export EXTRA_MODELS_DIR=${EXTRA_MODELS_DIR:-$TT_METAL_HOME/models/demos}
  ARCH_OVERRIDE='{"architectures":["TTK2HorizonForCausalLM"]}'
  MAXLEN=${MAXLEN:-16384}; MAXSEQS=${MAXSEQS:-8}; BLOCK=${BLOCK:-32}
  PREFIX_FLAG=--no-enable-prefix-caching          # K2 adapter declares supports_prefix_caching False
  TTCFG='{"tt":{"sample_on_device_mode":"all","trace_region_size":200000000,"fabric_config":"FABRIC_1D_RING"}}'
  PARSERS=""
  TRUST=--trust-remote-code
  ;;
qwen4)
  MODEL=${MODEL:-$HF_HOME/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920}
  SERVED=${SERVED:-Qwen/Qwen4-35B-A3B}
  export TT_MODEL_CLASS_OVERRIDES=${TT_MODEL_CLASS_OVERRIDES:-Qwen4TTForCausalLM=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:Qwen4TTForCausalLM}
  ARCH_OVERRIDE='{"architectures":["Qwen4TTForCausalLM"]}'
  MAXLEN_SET=${MAXLEN:-}
  MAXLEN=${MAXLEN:-32768}; MAXSEQS=${MAXSEQS:-16}; BLOCK=${BLOCK:-32}
  PREFIX_FLAG=${PREFIX_FLAG:---enable-prefix-caching}   # skeleton declares False -> plugin disables it (logged)
  export QWEN4_BACKEND=${QWEN4_BACKEND:-real}
  if [ "$QWEN4_BACKEND" = real ]; then
    # the fused decode programs (tt/mk/mesh.py open_mesh): 1x4 ring descriptor + 2D torus fabric, 200 KB kernel config
    # window (worker_l1_size = 1536 KiB - 41888 - 256 KiB: the served stacks (B <= 8) fit; 256 vs 200 KB served C1 +1..+2.4 %,
    # bitwise equal, prefill fits to 480K (wsb 12-09); dev stacks B 16 / 32 keep QMK_KERNEL_CONFIG_KB 200), l1_small 24 KiB, 256 MiB trace region (42 programs)
    export TT_MESH_GRAPH_DESC_PATH=${TT_MESH_GRAPH_DESC_PATH:-$MODEL_DIR/tools/qb2_1x4_ring_mgd.textproto}
    TTCFG=${TTCFG:-'{"tt":{"sample_on_device_mode":"all","trace_mode":"decode_only","trace_region_size":268435456,"fabric_config":"FABRIC_2D_TORUS_X","worker_l1_size":1268832,"l1_small_size":24576}}'}
    # release max_model_len 172032: the served ceiling (QSA prefill select scratch L1; ctx168k_20261205T1325 served checks
    # B=8 / 16 ALL PASS, DRAM measured at 172032). The card's 393K is not servable until QSA_PF_LONG passes its gates
    MAXSEQS=${MAXSEQS_REAL:-$MAXSEQS}; MAXLEN=${MAXLEN_REAL:-${MAXLEN_SET:-172032}}
    PREFIX_FLAG=${PREFIX_FLAG_REAL:---enable-prefix-caching}   # QWEN4_PREFIX_CACHING default 1 (pfx_val2 + pfx_exact)
  fi
  TTCFG=${TTCFG:-'{"tt":{"sample_on_device_mode":"all","trace_region_size":200000000,"fabric_config":"FABRIC_1D_RING"}}'}
  # The checkpoint's own tokenizer (tiktoken, trust_remote_code) carries no jinja chat_template: without --chat-template every
  # /v1/chat/completions request is a 400 ("default chat template is no longer allowed"). The jinja in tokenizer-compat/
  # renders text identical to encoding_qwen4.py; the custom tokenizer then encodes it to the same ids (except user text that
  # contains a literal "<think>", see doc/SERVING.md).
  # EFFORT_MAP_OR=1 (provider serving): the checkpoint's encoder (encoding_qwen4.py, not the jinja) accepts efforts
  # xhigh/high/low/off only and answers 400 to the other OpenAI/OpenRouter names; map max->xhigh, medium->high,
  # minimal->low. "none" cannot be mapped here (vLLM then adds enable_thinking=true, a conflict with off): the provider
  # gate (tbperf k1/or_gate.py) rewrites it to chat_template_kwargs {enable_thinking: false, reasoning_effort: off}.
  EFFORT_MAP=
  [ "${EFFORT_MAP_OR:-0}" = 1 ] && EFFORT_MAP=' --reasoning-effort-map {"max":"xhigh","medium":"high","minimal":"low"}'
  # Tool parser qwen4_coder (tools/qwen4_tool_parser.py) = vLLM's qwen3_coder + local JSON-schema $ref normalization of
  # tool parameters / response_format: escaped refs ("#/$defs/a~1b%20c") made strict tools a 400 (XGrammar "Cannot find
  # field", no Guidance fallback for this tokenizer). Schemas without such refs are passed unchanged.
  PARSERS=${PARSERS_OVERRIDE-"--chat-template $MODEL/tokenizer-compat/chat_template.jinja$EFFORT_MAP --reasoning-parser qwen3 --enable-auto-tool-choice --tool-parser-plugin $HERE/qwen4_tool_parser.py --tool-call-parser qwen4_coder"}
  TRUST=--trust-remote-code                       # tokenization_qwen4.py (tiktoken) needs it
  export QWEN4_STEP_LOG=${QWEN4_STEP_LOG:-$OUT/steps.jsonl}   # adapter: one line per prefill/decode step
  ;;
*) echo "unknown profile $PROFILE"; exit 2;;
esac

source "$VENV/bin/activate"
# Only on the qwen4 profile: the Qwen4 HF config type is unknown to transformers 5.16.x (vllm.general_plugins shim).
SERVER_ARGS=(
  --model "$MODEL" --served-model-name "$SERVED" $TRUST
  --hf-overrides "$ARCH_OVERRIDE"
  --port "$PORT" --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --block-size "$BLOCK"
  ${ASYNC_FLAG:---async-scheduling} $PREFIX_FLAG   # ASYNC_FLAG=--no-async-scheduling: speculative decoding (workstream S)
  --override-generation-config '{"top_k": 20}'      # <=32: keeps default-sampling requests on the device sampler
  --enable-prompt-tokens-details
  --enable-log-requests --enable-log-outputs
  --additional-config "$TTCFG"
  $PARSERS ${EXTRA_SERVER_ARGS:-}
)
echo "[serve_run] profile=$PROFILE out=$OUT"
echo "[serve_run] vllm serve ${SERVER_ARGS[*]}" | tee "$OUT/cmd.txt"
T0=$(date +%s)
PIDF=$OUT/server.pid
start_server() {  # the server's process group leader pid -> $PIDF (the watchdog restarts it with the same args)
  setsid vllm serve "${SERVER_ARGS[@]}" >> "$SERVER_LOG" 2>&1 &
  echo $! > "$PIDF"
}
kill_server() {  # the process group this script started (vllm serve + EngineCore); 0 once no process of it is left
  local p; p=$(cat "$PIDF" 2>/dev/null) || return 0
  if pgrep -g "$p" >/dev/null 2>&1; then
    kill -INT -- -"$p" 2>/dev/null
    for i in $(seq 1 ${1:-60}); do pgrep -g "$p" >/dev/null 2>&1 || break; sleep 1; done
    kill -KILL -- -"$p" 2>/dev/null
    for i in $(seq 1 30); do pgrep -g "$p" >/dev/null 2>&1 || break; sleep 1; done
  fi
  wait "$p" 2>/dev/null
  ! pgrep -g "$p" >/dev/null 2>&1
}
WDPID=""
stop_server() {
  [ -n "$WDPID" ] && { kill "$WDPID" 2>/dev/null; wait "$WDPID" 2>/dev/null; }
  kill_server 60
  sleep 3
  if lsof -t /dev/tenstorrent/* 2>/dev/null | grep -q .; then echo "[serve_run] WARNING: boards still held:"; lsof /dev/tenstorrent/* 2>/dev/null | grep -v WARNING | head; else echo "[serve_run] boards free"; fi
}
wait_healthy() {  # 0 once /health answers; 1 if the server died or HEALTH_TIMEOUT passed
  local p; p=$(cat "$PIDF")
  for i in $(seq 1 "$HEALTH_TIMEOUT"); do
    if ! kill -0 "$p" 2>/dev/null; then echo "[serve_run] server died"; tail -40 "$SERVER_LOG"; return 1; fi
    if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then return 0; fi
    sleep 1
    [ $((i % 60)) = 0 ] && echo "[serve_run] still loading ($i s)"
  done
  echo "[serve_run] not healthy after ${HEALTH_TIMEOUT}s"; tail -40 "$SERVER_LOG"; return 1
}
start_server
[ $KEEP = 1 ] || trap stop_server EXIT

echo "[serve_run] waiting healthy (log $SERVER_LOG)"
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-1500}
wait_healthy || exit 1
echo "[serve_run] healthy after $(( $(date +%s) - T0 ))s"
grep -E "Applied TT_MODEL_CLASS_OVERRIDES|prefix caching|Prefix caching|async|supports_" "$SERVER_LOG" | head -12

# Engine-stall watchdog (SERVE_WATCHDOG_S > 0, qwen4 profile; the decode hang: traced decode stops with no error, see
# REPORT "Open defect: traced decode hangs"). Progress = a new line in the adapter's step log (QWEN4_STEP_LOG):
# prefill_start before a prefill chunk, prefill after it, decode after a decode step is dispatched, read after a decode
# output reached the host. Work in flight, from the last line: prefill_start = a prefill (limit
# SERVE_WATCHDOG_PREFILL_S, default 3600: a long prefill chunk is progress, not a stall); decode = a dispatched step not
# yet read (limit SERVE_WATCHDOG_S, default 300 when on); prefill / read = the engine finished its step, so it has work
# only if /metrics says running + waiting > 0 (those gauges are published after each finished step, so they are not
# stale here; during a step in flight they are, which is why the step lines decide). Stalled = work in flight and no
# new line for its limit, or the server process gone. Then: kill the server's process group, tt-smi -r, wait 60 s,
# start it again with the same args, wait healthy; clients see connection errors meanwhile and must retry. At most
# SERVE_WATCHDOG_MAX restarts (default 30). One line per event in $OUT/watchdog.log and stdout; a line every 120 s
# while a long prefill or a restart runs (devjob's HANG_S then only fires if the watchdog itself is stuck).
watchdog() {
  local stall=$SERVE_WATCHDOG_S pstall=${SERVE_WATCHDOG_PREFILL_S:-3600} max=${SERVE_WATCHDOG_MAX:-30} poll=${SERVE_WATCHDOG_POLL_S:-10}
  local sl=$QWEN4_STEP_LOG last_n=-1 last_t=$(date +%s) restarts=0 note_t=0
  wlog() { echo "[watchdog] $(date -u +%FT%TZ) $*" | tee -a "$OUT/watchdog.log"; }
  wlog "armed: stall ${stall}s (prefill ${pstall}s), step log $sl, server pid $(cat "$PIDF")"
  while sleep "$poll"; do
    local now n p why="" age lim kind work m
    now=$(date +%s); p=$(cat "$PIDF")
    n=$(wc -l < "$sl" 2>/dev/null || echo 0)
    if [ "$n" != "$last_n" ]; then last_n=$n; last_t=$now; continue; fi
    age=$((now - last_t))
    kind=$(tail -n 1 "$sl" 2>/dev/null | grep -o '"kind": "[a-z_]*"' | cut -d'"' -f4)
    if ! kill -0 "$p" 2>/dev/null; then
      why="server process gone"
    elif [ $age -ge "$stall" ]; then
      case "$kind" in
      prefill_start) lim=$pstall; work="a prefill chunk";;
      decode) lim=$stall; work="a dispatched decode step";;
      *) lim=$stall
         m=$(curl -sf --max-time 10 "http://localhost:$PORT/metrics")
         work=$(awk '/^vllm:num_requests_(running|waiting)[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
         if [ -z "$m" ]; then work="unknown (/metrics does not answer)"
         elif [ "$work" = 0 ]; then work=""; last_t=$now  # idle: no requests, no steps expected
         else work="$work requests (metrics)"; fi;;
      esac
      if [ -n "$work" ] && [ $age -ge "$lim" ]; then
        why="no step for ${age}s, in flight: $work (last step line: ${kind:-none})"
      elif [ -n "$work" ] && [ $((now - note_t)) -ge 120 ]; then
        note_t=$now; wlog "no step for ${age}s (limit ${lim}s), in flight: $work"
      fi
    fi
    [ -z "$why" ] && continue
    restarts=$((restarts + 1))
    wlog "STALL ($why): restart $restarts of $max, step log lines $n, pid $p"
    if [ $restarts -gt "$max" ]; then wlog "too many restarts: giving up (server left down)"; kill_server 20; return 1; fi
    # the stuck process's Python stacks for the record (best effort, py-spy if present)
    command -v py-spy >/dev/null && for q in $(pgrep -g "$p"); do timeout 30 py-spy dump --pid "$q" >> "$OUT/watchdog_stacks_$restarts.txt" 2>&1; done
    kill_server 20 || wlog "WARNING: processes of group $p survive SIGKILL"
    wlog "resetting boards (tt-smi -r)"
    tt-smi -r >> "$OUT/watchdog.log" 2>&1 || wlog "WARNING: tt-smi -r rc=$?"
    sleep 60
    echo "===== [watchdog] restart $restarts $(date -u +%FT%TZ) =====" >> "$SERVER_LOG"
    start_server
    wlog "server restarted (pid $(cat "$PIDF")), waiting healthy"
    local t1=$(date +%s)
    if ! wait_healthy; then
      wlog "restart $restarts not healthy; next poll retries"; last_t=0; continue
    fi
    wlog "healthy again after $(( $(date +%s) - t1 ))s"
    # the dead server's last line (an unread decode, a prefill_start) must not read as work in flight of the new one
    echo "{\"t\": $(date +%s), \"kind\": \"watchdog_restart\", \"n\": $restarts}" >> "$sl"
    last_n=$(wc -l < "$sl" 2>/dev/null || echo 0); last_t=$(date +%s)
  done
}
if [ "${SERVE_WATCHDOG_S:-0}" -gt 0 ]; then
  if [ "$PROFILE" = qwen4 ] && [ -n "${QWEN4_STEP_LOG:-}" ]; then watchdog & WDPID=$!
  else echo "[serve_run] SERVE_WATCHDOG_S needs the qwen4 profile's step log: watchdog off"; fi
fi

RC=0
if [ "$PROFILE" = qwen4 ]; then   # the adapter logs the backend class it built; no PASS from the wrong backend
  WANT=${QWEN4_BACKEND:-real}; WANT_CLS=$([ "$WANT" = real ] && echo Qwen4Generator || echo Qwen4StubModel)
  GOT=$(grep -o "QWEN4_BACKEND_CLASS=[A-Za-z0-9_]* backend=[a-z]*" "$SERVER_LOG" | tail -1)
  if [ "$GOT" != "QWEN4_BACKEND_CLASS=$WANT_CLS backend=$WANT" ]; then
    echo "[serve_run] FAIL: server reported '${GOT:-no backend line}', expected $WANT_CLS backend=$WANT; no checks run"
    exit 1
  fi
  echo "[serve_run] backend: $GOT"
  CHECK_ARGS="--server-log $SERVER_LOG --expect-backend $WANT ${CHECK_ARGS:-}"
fi
python "$HERE/serve_probe.py" --url "http://localhost:$PORT" --model "$SERVED" --reply-log "$REPLY_LOG" \
   ${PROBE_ARGS:-} 2>&1 | tee "$OUT/probe.log"
[ ${PIPESTATUS[0]} = 0 ] || RC=1
if [ "${SERVED_CHECK:-0}" = 1 ]; then   # batched == solo, reuse == cold, seeds, speed (tools/served_check.py)
  python "$HERE/served_check.py" --url "http://localhost:$PORT" --model "$SERVED" --out "$OUT/served_check.jsonl" \
     --conc "$MAXSEQS" ${CHECK_ARGS:-} 2>&1 | tee "$OUT/served_check.log"
  [ ${PIPESTATUS[0]} = 0 ] || RC=1
fi
if [ $RUN_TESTS = 1 ]; then
  ( cd "$PLUGIN" && python -m pytest tests/tt -q -rsfE -p no:cacheprovider \
      --tt-server-url "http://localhost:$PORT" --tt-model-name "$SERVED" --tt-max-num-seqs "$MAXSEQS" \
      ${PYTEST_ARGS:-} 2>&1 | tee "$OUT/pytest.log" )
  [ ${PIPESTATUS[0]} = 0 ] || RC=1
fi
heartbeat() {   # one line per HEARTBEAT_S while the server makes progress (generated tokens or finished requests grew):
  # a stuck server prints nothing, so devjob's hang watchdog (HANG_S) still fires on a real hang during a quiet eval
  local p_gen=-1 p_fin=-1 p_t=$(date +%s)
  while sleep "${HEARTBEAT_S:-60}"; do
    local m; m=$(curl -sf --max-time 10 "http://localhost:$PORT/metrics") || continue
    local run gen fin now
    run=$(awk '/^vllm:num_requests_running[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    gen=$(awk '/^vllm:generation_tokens_total[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    fin=$(awk '/^vllm:request_success_total[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    # KV pool pressure: waiting requests, preemptions, prompt tokens (all / served from the prefix cache / prefilled)
    local wait pre ptok pcach pcomp
    wait=$(awk '/^vllm:num_requests_waiting[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    pre=$(awk '/^vllm:num_preemptions_total[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    ptok=$(awk '/^vllm:prompt_tokens_total[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    pcach=$(awk '/^vllm:prompt_tokens_cached_total[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    pcomp=$(awk '/^vllm:request_prefill_kv_computed_tokens_sum[{ ]/{s+=$NF} END{printf "%d", s}' <<<"$m")
    now=$(date +%s)
    if [ "$gen" != "$p_gen" ] || [ "$fin" != "$p_fin" ]; then
      [ $p_gen -ge 0 ] && echo "[heartbeat] $(date -u +%H:%M:%S) running $run finished $fin generated $gen tok ($(( (gen - p_gen) / (now - p_t > 0 ? now - p_t : 1) )) tok/s) waiting $wait preemptions $pre prompt_tok $ptok cached $pcach prefilled $pcomp"
      p_gen=$gen; p_fin=$fin; p_t=$now
    fi
  done
}
if [ -n "${EVAL_CMD:-}" ]; then   # an eval against the live server (eval_env; URL / MODEL exported), then the server stops
  TE=$(date +%s)
  heartbeat & HBPID=$!
  ( export URL="http://127.0.0.1:$PORT/v1" MODEL_NAME="$SERVED"; source "$BRINGUP/eval_env/bin/activate" && bash -c "$EVAL_CMD" ) \
     2>&1 | tee "$OUT/eval.log"
  [ ${PIPESTATUS[0]} = 0 ] || RC=1
  echo "[serve_run] eval wall $(( $(date +%s) - TE ))s"
  kill $HBPID 2>/dev/null; wait $HBPID 2>/dev/null
fi
echo "[serve_run] steps run in $(( $(date +%s) - T0 ))s total, rc=$RC"
if [ $KEEP = 1 ]; then echo "[serve_run] --keep: server pid $(cat "$PIDF") left running (stop it yourself)"; fi
exit $RC
