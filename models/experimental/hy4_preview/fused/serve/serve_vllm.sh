#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# tencent/Hy4-preview behind `vllm serve` with the Tenstorrent vLLM plugin (vllm_tt_plugin) as a long-running BOARD
# job: it holds the Galaxy lock from before the device is opened until every process of the server is gone, as
# serve_engine_board.sh does for server.py (the same lock file, the same quiet check).
#
#   serve_vllm.sh <log-name> [port] [vllm serve arguments ...]
#
#   HY4_VLLM_MODEL_ARGS='{"layers": 78, ...}' HY4_VLLM_SERVE='{"policy": "guard", ...}' serve_vllm.sh g50v_serve 18770
#   kill -TERM <pid of this script>     ONE SIGTERM, at any time (while the expert files are built it ends that build
#                                       and this script, before the lock is taken; before the server is ready it is
#                                       HELD until it is: see stop() below): it is passed to vLLM's front process,
#                                       whose engine process then ends its requests, releases the model (the
#                                       class's release_persistent_capture) and closes the mesh; this script waits
#                                       for the whole process group to be gone and only then releases the lock.
#                                       Never kill -9 (vLLM itself force-kills its engine process only after
#                                       VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS, set to 900 here).
# Ready when /health answers 200 (nothing answers while the model is built); a waiter must also watch this pid.
# The log is $HY4_LOGS/<log-name>.log (appended).
#
# Env:
#   HY4_VLLM_CLASS      sched (default: the class the plugin registers for the model), generator_vllm_board.
#                       HYV4BoardEngine: the model is the ENGINE on the device and the PLUGIN's serving loop
#                       (vllm_tt_plugin.hy4: the Scheduler server.py runs) decides every device pass.
#                       HY4_VLLM_SERVE: ServeConfig fields as JSON; HY4_VLLM_ADMIN_PORT: /stats and /admin on a
#                       second port; HY4_VLLM_OUT: the loop's records (all three read by the plugin). SEQS is then the
#                       requests vLLM hands the loop at once (default 64), and BLOCK, MNBT and --speculative-config
#                       have no meaning. HY4_PLUGIN must be a checkout that has the loop (vllm_tt_plugin/hy4).
#                       engine: generator_vllm_engine.HYV4EngineForCausalLM (the prefill stack, the pool,
#                       the fused decode model); topup: generator_vllm_topup.HYV4EngineTopUp (the same, and the lower
#                       half of a freed frame copied instead of prefilled again); decode: generator_vllm.HYV4ForCausalLM
#                       (decode-only: a prompt is fed token by token); or module.path:Class
#   verify blocks       HY4_VLLM_MODEL_ARGS with "draft_steps" (0 .. 2: blocks of up to 2 + draft_steps rows) and, as
#                       an argument, --speculative-config '{"method": "custom_class", "model":
#                       "vllm_tt_plugin.model_owned_drafter", "num_speculative_tokens": K}' (K = 1 .. 1 + draft_steps);
#                       HY4_VLLM_BLOCK_RULE auto (default: short with the plugin's output budgets) | short | young |
#                       equal; HY4_VLLM_ACCEPT_HIST, HY4_VLLM_DRAFT_PASS_S, HY4_VLLM_DEAL_LOG (generator_vllm_engine.py)
#   HY4_VLLM_MODEL, HY4_VLLM_MODEL_ARGS     the class's model factory and its keyword arguments (JSON)
#   HY4_FAMILY=hy4      tencent/Hy4: the host's family file is sourced first (HY4_FAMILY_FILE, default
#                       $HY4_HOST_ROOT/hy4/tools/hy4_family.sh: HY4_HF_MODEL, the expert roots, the DFly2 drafter's
#                       HY4_DFLY_SHARD / HY4_DFLY2_WEIGHTS, PREFILL_TTNN_CACHE, ...; HY4_FAMILY_KEEP as for
#                       agentx/serve_hy4.sh) and nothing of the preview's MTP form is exported (no MTP layer). The form
#                       (DFly2 drafter on the device or plain, the switches, the model's and the loop's arguments) is
#                       agentx/serve_hy4_vllm.sh's, which execs this script. Unset: the preview's defaults below.
#   HY4_VLLM_MOCK=1     the simulated 32-chip mesh (TT_METAL_MOCK_CLUSTER_DESC_PATH): no board, no lock
#   HY4_PREPARE_EXPERTS=0, HY4_PREPARE_WORKERS   the expert files are NOT built when missing (an error names
#                       them); the processes that build them (3); prepare_on_start.py. HY4_PREPARE_EXPERTS=rebuild:
#                       also a layer of another container stamp, in place. HY4_PREPARE_LAYER_TIMEOUT_S (1800),
#                       HY4_PREPARE_LOCK_TIMEOUT_S (7200): a builder's longest run, the longest wait for another start
#   HY4_KTREE           the tt-metal worktree with the model's Python and kernels (default: this file's)
#   HY4_KBUILD          the tt-metal BUILD for Python >= 3.11 whose python_env has vLLM and the plugin installed
#                       (default $HY4_HOST_ROOT/hy4/kernel/tt-metal-py312)
#   HY4_PLUGIN          a checkout of the plugin to use INSTEAD of the one the env has installed (its src/ goes first
#                       on PYTHONPATH; the env is not changed)
#   HY4_VLLM_CPUS       the server's processes at nice 19 on these cores (taskset -c list; mock runs beside others)
#   MAX_LEN (65536), SEQS (64; 8 with another class), BLOCK (8192: a pool frame), MNBT (4096: a pass a step),
#   TT_EXTRA            JSON merged into --additional-config's "tt" (decode_interleave_*, sample_on_device_mode, ...)
#   TRACE_REGION        bytes (default 268435456), GEN_CONFIG (--override-generation-config JSON), REASONING (1)
#   HY4_LOCK_PRIO       the lock's tier (tools/galaxy_lock.sh; default 3: a server is a long job)
#   HY4_LOCK_WAIT=0     do not wait for the lock; tests only: HY4_LOGS, HY4_LOCK, HY4_QUIET_CMD, HY4_GALAXY_LOCK_SH
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
[ $# -ge 1 ] || { sed -n '5,44p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
name=$1; PORT=${2:-18770}
shift $(( $# >= 2 ? 2 : 1 ))
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD=${HY4_KBUILD:-$HY4_HOST_ROOT/hy4/kernel/tt-metal-py312}
tree=$(readlink -f "${HY4_KTREE:-$HERE/../../../../..}")
LOGS=${HY4_LOGS:-$HY4_HOST_ROOT/hy4/logs}
LOCK=${HY4_LOCK:-$LOGS/galaxy.lock}
log=$LOGS/$name.log
MOCK=${HY4_VLLM_MOCK:-0}
[ -f "$tree/conftest.py" ] || { echo "[vllm] $tree is not a tt-metal tree"; exit 2; }
[ -x "$BUILD/python_env/bin/vllm" ] || { echo "[vllm] no vllm in $BUILD/python_env"; exit 2; }
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "[vllm] port $PORT is in use"; exit 2; }
cd "$tree" || exit 2  # (the model's kernel sources resolve against the CWD first)
source "$BUILD/python_env/bin/activate"
export TT_METAL_HOME=$BUILD TT_METAL_RUNTIME_ROOT=$BUILD PYTHONPATH=$tree:$BUILD/ttnn:$BUILD/tools
if [ -n "${HY4_PLUGIN:-}" ]; then  # (a checkout of the plugin in front of the one the env has installed)
    [ -d "$HY4_PLUGIN/src/vllm_tt_plugin" ] || { echo "[vllm] no plugin in $HY4_PLUGIN"; exit 2; }
    export PYTHONPATH=$HY4_PLUGIN/src:$PYTHONPATH
fi
export TT_METAL_CACHE=$HY4_HOST_ROOT/hy4/kernel/jit-cache
# tencent/Hy4 (HY4_FAMILY=hy4): the family file's directories, before the preview's defaults below (which then keep
# what it set); the MTP layer's variables are unset after it and not given defaults
case "${HY4_FAMILY:-}" in
    hy4)
        export HY4_FAMILY_KEEP=${HY4_FAMILY_KEEP:-}  # (the family file reads it under this script's set -u)
        FAMILY_FILE=${HY4_FAMILY_FILE:-$HY4_HOST_ROOT/hy4/tools/hy4_family.sh}
        [ -r "$FAMILY_FILE" ] || { echo "[vllm] HY4_FAMILY=hy4: no family file $FAMILY_FILE (HY4_FAMILY_FILE)"; exit 2; }
        source "$FAMILY_FILE" || { echo "[vllm] HY4_FAMILY=hy4: the family file $FAMILY_FILE refused to run"; exit 2; }
        unset HY4_MTP_STREAMS HY4_MTP_SHARED_STREAMS HY4_MTP_TABLE_DIR HY4_PROMPT_ENTRIES HY4_DRAFT_HEAD_BFP8 ;;
    "" | preview) ;;
    *) echo "[vllm] HY4_FAMILY=$HY4_FAMILY: hy4 or preview"; exit 2 ;;
esac
export HY4_HF_MODEL=${HY4_HF_MODEL:-$HY4_HOST_ROOT/models/Hy4-preview}
export PREFILL_TTNN_CACHE=${PREFILL_TTNN_CACHE:-$HY4_HOST_ROOT/hy4/prefill-cache/weights}
# The experts' files (the model logs the directory it loaded each from: "weight sources", "shared experts"):
# HY4_MOE_STREAMS: the dense FFN of layer 0, and every MoE layer of a model WITHOUT shared layers. A model with
# shared_layers (the serving form) reads its MoE layers' shared-order files from HY4_SHARED_STREAMS and its MTP
# layer's (draft_steps) from HY4_MTP_SHARED_STREAMS; HY4_MTP_STREAMS is the MTP layer's of a model without them.
export HY4_MOE_STREAMS=${HY4_MOE_STREAMS:-$HY4_HOST_ROOT/hy4/kernel/weights/moe}
export HY4_SHARED_STREAMS=${HY4_SHARED_STREAMS:-$HY4_HOST_ROOT/hy4/kernel/weights/moe_shared}
if [ "${HY4_FAMILY:-}" != hy4 ]; then
    export HY4_MTP_SHARED_STREAMS=${HY4_MTP_SHARED_STREAMS:-$HY4_HOST_ROOT/hy4/kernel/weights/moe_mtp_shared}
    export HY4_MTP_STREAMS=${HY4_MTP_STREAMS:-$HY4_HOST_ROOT/hy4/kernel/weights/moe_mtp}
fi
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-120}
export HY4_ROPE_PAIRING=${HY4_ROPE_PAIRING:-interleaved}
export TOKENIZERS_PARALLELISM=false
# nothing leaves the host: no hub, no usage statistics
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_PLUGINS=tt,tt_model_registry MESH_DEVICE="(8,4)"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-900}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
case "${HY4_VLLM_CLASS:-sched}" in
    engine) cls=models.experimental.hy4_preview.fused.serve.generator_vllm_engine:HYV4EngineForCausalLM ;;
    topup) cls=models.experimental.hy4_preview.fused.serve.generator_vllm_topup:HYV4EngineTopUp ;;
    decode) cls=models.experimental.hy4_preview.fused.serve.generator_vllm:HYV4ForCausalLM ;;
    sched) cls=models.experimental.hy4_preview.fused.serve.generator_vllm_board:HYV4BoardEngine ;;
    *) cls=$HY4_VLLM_CLASS ;;
esac
# (TT_MODEL_CLASS_OVERRIDES is exported once the checkpoint is named: checkpoint_names below)
MAX_LEN=${MAX_LEN:-65536}; BLOCK=${BLOCK:-8192}; MNBT=${MNBT:-4096}
# class sched: the loop owns the store, the prefix reuse, the passes and the drafts: vLLM gets no KV block, no prefix
# cache, no chunked prefill and no sampling mode, and hands a request to the loop when it arrives (SEQS at once)
if [ "${HY4_VLLM_CLASS:-sched}" = sched ]; then SEQS=${SEQS:-64}; export HY4_TT_OWN=1; else SEQS=${SEQS:-8}; export HY4_TT_OWN=0; fi
TT=$(python - <<EOF
import json, os
tt = {"trace_mode": "decode_only", "trace_region_size": int(os.environ.get("TRACE_REGION", 268435456)),
      "l1_small_size": 32768, "dispatch_core_axis": "col"}
if os.environ["HY4_TT_OWN"] == "1":
    tt.update(enable_model_warmup=False)
else:
    tt.update(sample_on_device_mode="all", prefill_chunk_alignment=4096)
tt.update(json.loads(os.environ.get("TT_EXTRA", "{}")))
print(json.dumps({"tt": tt}))
EOF
)
GEN_CONFIG=${GEN_CONFIG:-'{"temperature": 0.0, "max_new_tokens": null}'}
# (ARGS[3], the served name, is the checkpoint's: set by checkpoint_names below; a later --served-model-name of the
# caller's arguments wins)
ARGS=(serve "$HY4_HF_MODEL" --served-model-name "" --port "$PORT"
      --data-parallel-size 1 --max-num-seqs "$SEQS" --max-model-len "$MAX_LEN"
      --additional-config "$TT" --override-generation-config "$GEN_CONFIG" --enable-prompt-tokens-details)
if [ "$HY4_TT_OWN" = 1 ]; then
    # TOKENIZER_MODE (default hy4_incremental: vllm_renderer.py, the host's incremental tokenising inside vLLM's
    # renderer; "hf": vLLM's own, every prompt whole); RENDER_WORKERS: the API server's template / tokenising threads
    # (server.py's host_workers: 4)
    ARGS+=(--no-async-scheduling --tokenizer-mode "${TOKENIZER_MODE:-hy4_incremental}" --renderer-num-workers "${RENDER_WORKERS:-4}")
elif [ "${HY4_VLLM_CLASS:-sched}" != decode ]; then
    ARGS+=(--block-size "$BLOCK" --enable-chunked-prefill --max-num-batched-tokens "$MNBT" --enable-prefix-caching)
else
    ARGS+=(--block-size "$BLOCK")
fi
# REASONING=0: no reasoning / tool-call parsers (everything the model writes is streamed as content, as server.py does)
[ "${REASONING:-1}" = 1 ] && ARGS+=(--reasoning-parser hy_v4 --tool-call-parser hy_v4 --enable-auto-tool-choice)
ARGS+=("$@")

# What the checkpoint in $HY4_HF_MODEL is, from its config.json (checkpoint.py): the name the server answers with
# (model_name: CheckpointInfo.name; tencent/Hy4-preview for the preview) and the class override's key, the
# checkpoint's architecture with the plugin's TT prefix (TTHYV4ForCausalLM for the preview). $HY4_HF_MODEL must hold
# a config.json that model_name names (on the mock paths too: a stand-in model, HY4_VLLM_MODEL, is still launched
# under a checkpoint's name); anything else ends the start (exit 2). Where vLLM is installed, the architecture must
# be one the plugin registers and the config's model_type one vLLM (or transformers) has a config class for: today
# the preview, and tencent/Hy4 (HYV4VLForConditionalGeneration, model_type hy_v4_vl; the plugin's registration of
# TTHYV4VLForConditionalGeneration and its hy_v4_vl config class, text only) with a plugin that registers them
# (tenstorrent/vllm-tt-plugin-hy4 from eaa608d1ac): agentx/serve_hy4_vllm.sh (HY4_FAMILY=hy4, DFly2 or plain). With a
# plugin that does not, tencent/Hy4 is refused here, before the Galaxy lock (the standalone agentx/serve_hy4.sh
# serves it without vLLM). Only the last line
# of the lookup's stdout is read; its stderr goes to the log. Read after the expert files' step, before the Galaxy
# lock. A SIGTERM / SIGINT while it reads is noted (``early``): the board path then ends before the lock, the mock
# path hands it to stop() once the front exists (held until the server is ready, as below); a lookup ended by the
# signal itself (status 130 / 143) is the same stop.
checkpoint_names() {
    local names rc
    early=0
    trap 'early=1' TERM INT
    names=$(python - "$HY4_HF_MODEL" 2>> "$log" <<'EOF'
import sys

from models.experimental.hy4_preview import checkpoint as C

config = C.read_config(sys.argv[1])
name, arch = C.model_name(config), "TT" + list(config["architectures"])[0]
try:
    import vllm  # noqa: F401
except ImportError:
    vllm = None  # (no vLLM in this environment: its own start fails first)
if vllm is not None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.plugins import load_general_plugins
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    except ImportError:
        CONFIG_MAPPING = {}
    load_general_plugins()
    kind = config.get("model_type")
    missing = [
        what
        for what, ok in (
            (f"the architecture {arch} (the plugin's models)", arch in ModelRegistry.get_supported_archs()),
            (f"the model_type {kind} (a config class)", kind in _CONFIG_REGISTRY or kind in CONFIG_MAPPING),
        )
        if not ok
    ]
    if missing:
        sys.exit(
            f"{name}: this vLLM and plugin register neither {' nor '.join(missing)}; serve it with "
            "agentx/serve_hy4.sh (the plugin's loop over BoardEngine, no vLLM)"
        )
print(name, arch)
EOF
    ); rc=$?
    names=${names##*$'\n'}
    if [ $rc != 0 ] || [ -z "$names" ]; then
        if [ "$early" = 1 ] || [ $rc = 130 ] || [ $rc = 143 ]; then
            echo "==== $(date -u +%FT%TZ) serve_vllm.sh: SIGTERM while the checkpoint was read; nothing was started" >> "$log"
            echo "[vllm] stopped before the Galaxy lock was taken; nothing was started (exit 143)"
            exit 143
        fi
        echo "[vllm] $HY4_HF_MODEL/config.json does not name a checkpoint this engine and this vLLM serve; not starting (exit 2):"
        tail -1 "$log" 2>/dev/null  # (the error: the last line of the lookup's stderr)
        exit 2
    fi
    ARGS[3]=${names% *}
    export TT_MODEL_CLASS_OVERRIDES="${names##* }=$cls"
}

if [ "$MOCK" = 1 ]; then
    export TT_METAL_MOCK_CLUSTER_DESC_PATH=$BUILD/tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml
    unset TT_METAL_WATCHER
    checkpoint_names
    quiet="mock mesh: no board, no lock"
else
    unset TT_METAL_MOCK_CLUSTER_DESC_PATH
    # The prepared expert files (prepare_on_start.py), built when missing or incomplete, on the simulated mesh and
    # BEFORE the Galaxy lock is taken (a first start: about 30 minutes for 432 GB); HY4_PREPARE_EXPERTS=0: checked
    # only. A launch without this script sets HY4_PREPARE_ON_IMPORT=1: the model's import in vLLM's front does it.
    # In the background with a trap that passes a SIGTERM / SIGINT / SIGHUP on (bash runs no trap while a FOREGROUND
    # child runs): the ONE SIGTERM ends the build (prepare_on_start ends its builders and releases its locks) and this
    # script, before the Galaxy lock is taken; a second one changes nothing.
    echo "[vllm] the expert files (and the DFly2 drafter's conversion): checked, and built where missing (log $log)"
    prep_stop=0; prep=
    trap '[ $prep_stop = 1 ] || { prep_stop=1; [ -z "$prep" ] || kill -TERM "$prep" 2>/dev/null; }' TERM INT HUP
    python -m models.experimental.hy4_preview.fused.serve.prepare_on_start >> "$log" 2>&1 &
    prep=$!
    [ $prep_stop = 0 ] || kill -TERM "$prep" 2>/dev/null  # (a signal before its pid was known)
    wait "$prep"; prep_rc=$?
    while [ $prep_stop = 1 ] && kill -0 "$prep" 2>/dev/null; do wait "$prep"; prep_rc=$?; done
    trap - TERM INT HUP
    if [ $prep_stop = 1 ]; then
        echo "==== $(date -u +%FT%TZ) serve_vllm.sh: SIGTERM while the expert files were checked or built: the build is ended (status $prep_rc); nothing was started" >> "$log"
        echo "[vllm] stopped while the expert files were checked or built; nothing was started (exit 143)"
        exit 143
    fi
    if [ $prep_rc != 0 ]; then
        echo "[vllm] the expert files are not ready; not starting (exit 2; the step's status $prep_rc):"
        # (the step's error; the end of the log when it ended without one, e.g. no python on PATH)
        grep "HY4_PREPARE error" -A8 "$log" 2>/dev/null | tail -9 | grep . || tail -5 "$log" 2>/dev/null
        exit 2
    fi
    checkpoint_names
    trap - TERM INT
    if [ $early = 1 ]; then
        echo "==== $(date -u +%FT%TZ) serve_vllm.sh: SIGTERM before the Galaxy lock was taken; nothing was started" >> "$log"
        echo "[vllm] stopped before the Galaxy lock was taken; nothing was started (exit 143)"
        exit 143
    fi
    exec 9>"$LOCK"
    # The lock by PRIORITY (tools/galaxy_lock.sh, the lead, 2026-12-01: the kernel agent first, short jobs, then long
    # ones): a server is a long job, tier 3 (HY4_LOCK_PRIO: another tier): it takes the lock only after it has seen it
    # free for that tier's grace time, so it does not jump the queue as a blocked `flock 9` does. Plain flock where
    # the helper is not readable.
    GALAXY_LOCK_SH=${HY4_GALAXY_LOCK_SH:-$HY4_HOST_ROOT/hy4/tools/galaxy_lock.sh}
    if [ "${HY4_LOCK_WAIT:-1}" = 0 ]; then
        if ! flock -n 9; then
            echo "[vllm] another Hy4 device job holds the Galaxy; not waiting (HY4_LOCK_WAIT=0)"
            exit 75
        fi
    elif [ -r "$GALAXY_LOCK_SH" ]; then
        source "$GALAXY_LOCK_SH"
        galaxy_lock_take 9 "$LOCK" "${HY4_LOCK_PRIO:-3}"
    elif ! flock -n 9; then
        echo "[vllm] another Hy4 device job holds the Galaxy; waiting for the lock"
        flock 9
    fi
    if [ -n "${HY4_QUIET_CMD:-}" ]; then
        quiet=$($HY4_QUIET_CMD "$tree" 2>&1); rc=$?
    else
        me=$(id -un)
        busy=$(ps -eo user:32,pid,etime,cmd | grep -E "pytest|vllm|tt-smi|ttnn" | grep -v grep | awk -v me="$me" '$1 != me' | cut -c1-200)
        if [ -n "$busy" ]; then
            quiet="the Galaxy is in use by another user:"$'\n'"$busy"; rc=75
        else
            quiet=""; rc=0
            for d in /proc/[0-9]*; do
                if ls -l $d/fd 2>/dev/null | grep -q "/dev/tenstorrent"; then
                    quiet="$quiet"$'\n'"pid ${d#/proc/} holds /dev/tenstorrent: $(tr '\0' ' ' < $d/cmdline 2>/dev/null | cut -c1-140)"; rc=75
                fi
            done
            jw=$(tmux ls 2>/dev/null | grep -E "^jw" | cut -c1-80)
            [ -n "$jw" ] && { quiet="$quiet"$'\n'"tmux $jw"; rc=75; }
            [ $rc -eq 0 ] && quiet="quiet at $(date -u +%H:%M:%S) (no device holder, no foreign tmux)"
        fi
    fi
    if [ $rc -ne 0 ]; then
        echo "[vllm] the board is not quiet; not starting (exit 75)"
        echo "$quiet"
        exit 75
    fi
fi
echo "$quiet"
{
    echo "==== $(date -u +%FT%TZ) serve_vllm.sh pid=$$ port=$PORT mock=$MOCK tree=$tree ($(git -C "$tree" rev-parse --short HEAD 2>/dev/null)) build=$BUILD class=$cls override=$TT_MODEL_CLASS_OVERRIDES"
    echo "$quiet"
    echo "vllm ${ARGS[*]}"
    echo "HY4_VLLM_MODEL=${HY4_VLLM_MODEL:-} HY4_VLLM_MODEL_ARGS=${HY4_VLLM_MODEL_ARGS:-}"
    echo "HY4_VLLM_SERVE=${HY4_VLLM_SERVE:-} HY4_VLLM_ADMIN_PORT=${HY4_VLLM_ADMIN_PORT:-} HY4_VLLM_OUT=${HY4_VLLM_OUT:-} plugin=${HY4_PLUGIN:-installed}"
    echo "switches: $(env | grep -E '^HY4_' | grep -vE '^HY4_(VLLM|KTREE|KBUILD|HF_MODEL|LOGS|LOCK|PLUGIN|TT_OWN)' | sort | tr '\n' ' ')PREFILL_TTNN_CACHE=$PREFILL_TTNN_CACHE"
} >> "$log"
PRE=()
[ -n "${HY4_VLLM_CPUS:-}" ] && PRE=(nice -n 19 taskset -c "$HY4_VLLM_CPUS")
# vLLM in a session of its own: its process group is what must be gone before the lock is released
setsid "${PRE[@]}" "$BUILD/python_env/bin/vllm" "${ARGS[@]}" >> "$log" 2>&1 < /dev/null &
front=$!
echo "[vllm] pid=$$ front=$front port=$PORT mock=$MOCK lock=$LOCK log=$log (SIGTERM to $$ ends it cleanly)"
stopping=0
ready() { curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; }
stop() {  # ONE SIGTERM to vLLM's front process; its engine process closes the device
    [ $stopping = 1 ] && return
    stopping=1
    if ready; then
        echo "==== $(date -u +%FT%TZ) serve_vllm.sh: SIGTERM to the front process $front" >> "$log"
        kill -TERM "$front" 2>/dev/null
        return
    fi
    # NOT READY YET: vLLM 0.33 loses a SIGTERM that arrives while its front waits for the engine to start. The front's
    # start-up handler raises KeyboardInterrupt (entrypoints/launchers/api_server/entry.py run_server), the wait runs
    # inside `with zmq_socket_ctx(...)` (v1/engine/utils.py launch_core_engines), and zmq_socket_ctx catches
    # KeyboardInterrupt (utils/network_utils.py). Before the engine's hello is answered the front then waits for an
    # engine that waits for the front (5 minutes, then VLLM_ENGINE_READY_TIMEOUT_S) and holds this lock; later in the
    # build the signal is simply gone and the server comes up and serves (goal50/vllm3/NOTES.md section 5). And a build
    # that has the device open is not to be interrupted anyway. So the ONE SIGTERM is HELD until /health answers (the
    # front's serving handler is installed by then) or the front is gone by itself (a failed build).
    echo "==== $(date -u +%FT%TZ) serve_vllm.sh: SIGTERM received before the server is ready: held until /health answers or the front $front is gone (the build is not interrupted)" >> "$log"
    (
        until ready || ! kill -0 "$front" 2>/dev/null; do sleep 2; done
        if kill -0 "$front" 2>/dev/null; then
            echo "==== $(date -u +%FT%TZ) serve_vllm.sh: the server is ready: the held SIGTERM goes to the front process $front" >> "$log"
            kill -TERM "$front" 2>/dev/null
        fi
    ) &
}
trap stop TERM INT
[ "${early:-0}" = 0 ] || stop  # (a SIGTERM that arrived while the checkpoint was read: the mock path)
while kill -0 "$front" 2>/dev/null; do wait "$front"; status=$?; done
# the engine process may outlive the front for its shutdown: wait for the whole group (session leader = $front)
while pgrep -g "$front" > /dev/null 2>&1; do sleep 1; done
echo "==== $(date -u +%FT%TZ) serve_vllm.sh: every process of the server is gone (front status ${status:-?}); the lock is released" >> "$log"
exit "${status:-0}"
