#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# tencent/Hy4 behind `vllm serve` (../serve_vllm.sh, the plugin's serving loop over generator_vllm_board.HYV4BoardEngine,
# class sched), in the forms of the standalone agentx/serve_hy4.sh: the same family file (HY4_FAMILY=hy4), the same
# switch file (hy4.env), the same model arguments and the same settings of the serving loop, handed to the vLLM route
# as HY4_VLLM_MODEL_ARGS (the engine's) and HY4_VLLM_SERVE (the loop's). serve_hy4.sh is not changed by this file.
#
#   serve_hy4_vllm.sh [log-name] [port] [vllm serve arguments ...]
#                                       (default hy4_vllm 18770; this script execs serve_vllm.sh: its pid is that
#                                        script's, which holds the Galaxy lock for the server's life. Wait for
#                                        /health = 200 and watch the pid)
#   kill -TERM <pid>                    ONE SIGTERM ends it cleanly (serve_vllm.sh's stop). Never kill -9.
#
# FORM   dfly2 (default): the DFly2 drafter on the device (HY4_VLLM_MODEL_ARGS dfly2=<HEAD>: BoardEngine._built attaches
#        the drafter in the serving form; every pass drafts and verifies exactly), blocks of up to BLOCK_MAX rows (7),
#        the loop's DFly2 terms (dfly2, block_rule short, accept ACCEPT, dfly_d0_s, dfly_step_s), the walk and the packs
#        on (HY4_DM_WALK=1 HY4_DM_PACK=1). plain: one row a conversation a pass, no drafts.
# Env (serve_hy4.sh's): HY4_HOST_ROOT (required); HY4_FAMILY_FILE, HY4_FAMILY_KEEP; LAYERS (78); SHARED (1..45 at 78
#      layers); HEAD (bf16 | bfp8); BLOCK_MAX (7); PASS_BASE_MS (27.2), PASS_ROW_MS (0.5); ACCEPT (hy4_s4);
#      DFLY_D0_S (0.0031), DFLY_STEP_S (0); GRID (512); PARK (1 | 0); SWITCHES (default hy4.env beside this file;
#      "none"); EXTRA_ENV ("HY4_A=1 HY4_B=2", after the form's and SWITCHES).
#      HY4_VLLM_MODEL_ARGS / HY4_VLLM_SERVE: JSON merged OVER this form's (a field named there wins).
#      Everything else is serve_vllm.sh's (HY4_KBUILD, HY4_PLUGIN, MAX_LEN, TRACE_REGION, HY4_VLLM_ADMIN_PORT,
#      HY4_VLLM_OUT, HY4_VLLM_MOCK, HY4_PREPARE_EXPERTS, ...). The longest conversation is --max-model-len (MAX_LEN):
#      the engine's max_positions follows it.
#      HY4_VLLM_MOCK=1 with HY4_VLLM_MODEL (a stand-in, e.g. scripted_pool:ScriptedPoolModel): the stand-in's DFly2
#      form (drafts_on_device) instead of the drafter; no drafter files are needed.
#      DRY=1: print the environment this script sets and serve_vllm.sh's command line; start nothing.
# Requests: text only (the plugin refuses a prompt with a vision token of the checkpoint at admission, HTTP 400).
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${1:-hy4_vllm}; PORT=${2:-18770}
shift $(( $# >= 2 ? 2 : $# ))
FORM=${FORM:-dfly2}
case "$FORM" in dfly2 | plain) ;; *) echo "[hy4-vllm] FORM=$FORM: dfly2 or plain"; exit 2 ;; esac
HEAD=${HEAD:-bf16}
case "$HEAD" in bf16 | bfp8) ;; *) echo "[hy4-vllm] HEAD=$HEAD: bf16 or bfp8"; exit 2 ;; esac
STANDIN=0
[ "${HY4_VLLM_MOCK:-0}" = 1 ] && [ -n "${HY4_VLLM_MODEL:-}" ] && STANDIN=1

# (as serve_hy4.sh: switches of other experiments and the preview's MTP form must not leak into this build)
unset HY4_RING_EXTRA HY4_MLP_ROLE_BUFFERS HY4_WALK_FAULT HY4_OPT_SIZE HY4_KEY_SLOTS HY4_SHARED_CAPACITY
unset HY4_MTP_STREAMS HY4_MTP_SHARED_STREAMS HY4_MTP_TABLE_DIR HY4_PROMPT_ENTRIES HY4_DRAFT_HEAD_BFP8 HY4_MLP2_PRE \
    HY4_MLP2_PRE_TABLE
export HY4_FAMILY=hy4 HY4_VLLM_CLASS=sched
export HY4_FAMILY_KEEP=${HY4_FAMILY_KEEP:-}
FAMILY_FILE=${HY4_FAMILY_FILE:-$HY4_HOST_ROOT/hy4/tools/hy4_family.sh}
[ -r "$FAMILY_FILE" ] || { echo "[hy4-vllm] no family file $FAMILY_FILE (HY4_FAMILY_FILE)"; exit 2; }
source "$FAMILY_FILE" || exit 2
export HY4_FAMILY_FILE=$FAMILY_FILE
SET=(HY4_FAMILY HY4_FAMILY_FILE HY4_VLLM_CLASS HY4_HF_MODEL HY4_MOE_STREAMS HY4_SHARED_STREAMS HY4_DFLY_SHARD
     HY4_DFLY2_WEIGHTS PREFILL_TTNN_CACHE HY4_ROPE_PAIRING HY4_DM_SPLIT)
if [ "$FORM" = dfly2 ]; then
    export HY4_DM_WALK=1 HY4_DM_PACK=1
    SET+=(HY4_DM_WALK HY4_DM_PACK)
fi
SWITCHES=${SWITCHES:-$HERE/hy4.env}
if [ "$SWITCHES" != none ]; then
    [ -r "$SWITCHES" ] || { echo "[hy4-vllm] no switch file $SWITCHES (SWITCHES)"; exit 2; }
    while IFS= read -r kv || [ -n "$kv" ]; do
        case "$kv" in '' | '#'*) continue ;; esac
        export "$kv"; SET+=("${kv%%=*}")
    done < "$SWITCHES"
fi
for kv in ${EXTRA_ENV:-}; do export "$kv"; SET+=("${kv%%=*}"); done

LAYERS=${LAYERS:-78}
if [ -z "${SHARED+x}" ]; then
    SHARED=""; [ "$LAYERS" -ge 78 ] && SHARED=$(seq -s, 1 45)
fi
PARK_ROWS=5; [ "${PARK:-1}" = 1 ] || PARK_ROWS=0
BLOCK_MAX=${BLOCK_MAX:-7}
[ "$FORM" = plain ] && BLOCK_MAX=1
export FORM HEAD STANDIN LAYERS SHARED PARK_ROWS BLOCK_MAX
# The engine's arguments (serve_hy4.sh's --engine-arg list; max_positions follows --max-model-len) and the loop's
# settings (its --set list), as JSON; the caller's JSON is merged over them.
read -r MODEL_ARGS SERVE_ARGS < <(python3 - <<'EOF'
import json, os

e = os.environ
model = dict(layers=int(e["LAYERS"]), check_every=4096, shard_tables=True, pass_clock=True, sync_before_read=False,
             prefill_grid=int(e.get("GRID", "512")), spin_wait=True,
             pass_base_ms=float(e.get("PASS_BASE_MS", "27.2")), pass_row_ms=float(e.get("PASS_ROW_MS", "0.5")))
if e["SHARED"]:
    model["shared_layers"] = [int(v) for v in e["SHARED"].split(",")]
serve = dict(policy="guard", policy_k=256, max_wait_s=7.0, queue="sjf", prefill_cap=8,
             park_rows=int(e["PARK_ROWS"]), park_short=256, park_max_s=2.0, block_max=int(e["BLOCK_MAX"]))
if e["FORM"] == "dfly2":
    if e["STANDIN"] == "1":  # (the stand-in's own DFly2 form: no drafter is built)
        model["drafts_on_device"] = True
    else:
        model["dfly2"] = e["HEAD"]
    model["block_max"] = int(e["BLOCK_MAX"])
    serve.update(dfly2=True, block_rule="short", accept=e.get("ACCEPT", "hy4_s4"),
                 dfly_d0_s=float(e.get("DFLY_D0_S", "0.0031")), dfly_step_s=float(e.get("DFLY_STEP_S", "0")))
model.update(json.loads(e.get("HY4_VLLM_MODEL_ARGS") or "{}"))
serve.update(json.loads(e.get("HY4_VLLM_SERVE") or "{}"))
print(json.dumps(model, separators=(",", ":")), json.dumps(serve, separators=(",", ":")))
EOF
)
[ -n "$MODEL_ARGS" ] && [ -n "$SERVE_ARGS" ] || { echo "[hy4-vllm] HY4_VLLM_MODEL_ARGS / HY4_VLLM_SERVE: not JSON"; exit 2; }
export HY4_VLLM_MODEL_ARGS=$MODEL_ARGS HY4_VLLM_SERVE=$SERVE_ARGS
SET+=(HY4_VLLM_MODEL_ARGS HY4_VLLM_SERVE)
unset STANDIN PARK_ROWS
if [ "${DRY:-0}" = 1 ]; then
    for n in $(printf '%s\n' "${SET[@]}" | sort -u); do echo "env $n=${!n-}"; done
    echo "cmd $HERE/../serve_vllm.sh $NAME $PORT${*:+ $*}"
    exit 0
fi
for d in "$HY4_MOE_STREAMS" "$HY4_SHARED_STREAMS"; do
    [ -d "$d" ] || { echo "[hy4-vllm] $d is missing: correct the path, or create the directory to have the files built at the start"; exit 2; }
done
if [ "$FORM" = dfly2 ] && ! { [ "${HY4_VLLM_MOCK:-0}" = 1 ] && [ -n "${HY4_VLLM_MODEL:-}" ]; }; then
    # (the drafter's conversion is checked, and converted where missing, by serve_vllm.sh's prepare step
    # (prepare_on_start.py) before the Galaxy lock, as the expert files: the directory must exist)
    [ -d "${HY4_DFLY2_WEIGHTS:-}" ] || { echo "[hy4-vllm] HY4_DFLY2_WEIGHTS=${HY4_DFLY2_WEIGHTS:-} is missing: correct the path, or create the directory to have the drafter converted at the start"; exit 2; }
    [ -f "${HY4_DFLY_SHARD:-}" ] || { echo "[hy4-vllm] HY4_DFLY_SHARD=${HY4_DFLY_SHARD:-} is not a file"; exit 2; }
fi
exec "$HERE/../serve_vllm.sh" "$NAME" "$PORT" "$@"
