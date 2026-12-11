#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The server of tencent/Hy4 as a long-running BOARD job, beside serve_r30.sh (the preview's form of record): the same
# server (serve_engine_board.sh: server.py --engine board, the plugin's serving loop over BoardEngine; it takes the
# Galaxy lock and holds it for the server's whole life), with the directories of the family file (HY4_FAMILY=hy4: the
# checkpoint, its expert roots, the drafter's weights, the prefill cache) and nothing of the preview's MTP form. What
# the model is follows $HY4_HF_MODEL/config.json (checkpoint.py), not this file: the family file only names the
# directories, and the server answers with the checkpoint's name.
#
#   serve_hy4.sh [log-name] [port] [server.py arguments ...]
#                                       (default hy4_serve 18780; this script execs the server: its pid is the
#                                        server's. Run it detached and wait for /health = 200. Arguments behind the
#                                        port go to the server BEHIND the form's: a later --engine-arg or --set of
#                                        the same name wins)
#   kill -TERM <pid>                    ONE SIGTERM ends it cleanly. Never kill -9.
#
# FORM   dfly2 (default): the DFly2 drafter on the device (BoardEngine.open's dfly2=<HEAD>: the drafter attached in
#        the serving form, its drafts made inside every pass, exact verify), verify blocks of up to BLOCK_MAX rows
#        (7: the drafter's block, fused/mtp/plan.py MAX_WIDTH), the scheduler's DFly2 cost terms; the walk and the
#        packs on (HY4_DM_WALK=1 HY4_DM_PACK=1, as the DFly2 board tests run them).
#        plain: one row a conversation a pass, no drafts (the prefill stack, the pool, the fused decode model).
# Env: HY4_HOST_ROOT (required, as for serve_engine_board.sh); HY4_FAMILY_FILE (default
#      $HY4_HOST_ROOT/hy4/tools/hy4_family.sh, sourced with HY4_FAMILY=hy4; a variable it owns that the caller set to
#      another value stops the start unless HY4_FAMILY_KEEP names it); LAYERS (78); MAX_POSITIONS (1048576); SHARED
#      (the MoE layers whose routed experts exist once, read by both programs, as a comma list; default 1,..,45 at 78
#      layers, none below 78); HEAD (bf16 | bfp8: the drafter's step head, default bf16); BLOCK_MAX (7); PASS_BASE_MS
#      (27.2) and PASS_ROW_MS (0.5: measured decode pass plane in the serving loop, ms); ACCEPT (hy4_s4: the acceptance
#      histogram the row rule's gains are of, the plugin's ACCEPT_HIST); DFLY_D0_S (0.0031) and DFLY_STEP_S (0: draft
#      section cost in the serving loop, s); GRID (512); PARK (1 | 0); OUT (default $HY4_HOST_ROOT/hy4/serve_runs/<log-name>/server);
#      SWITCHES (model-build switches file, default hy4.env beside this file; "none": no switch file, the build's
#      defaults; exported for both forms before EXTRA_ENV; if the caller's shell sets one of its names to another
#      value, the file wins and the script prints one line); EXTRA_ENV ("HY4_A=1 HY4_B=2": switches set after the
#      form's and SWITCHES); HY4_KBUILD and HY4_PLUGIN (serve_engine_board.sh's and the plugin finder's).
#      DRY=1: print the environment this script sets and the server's command, start nothing.
#      Every other HY4_* variable of the caller's shell (a switch of the preview's form of record, r30.env's, ...)
#      passes into the build: DRY prints each as "inherited NAME=value", a start as one line; HY4_MLP2_PRE without
#      HY4_MLP2_PRE_TABLE is refused (the tree's default table, agentx/pre_table.pt, holds the preview's pick counts).
# Requests: the engine runs text only. BoardEngine.prefill_pass refuses a prompt with a vision token of the checkpoint
#      (tencent/Hy4's image / video ids; an image part, or the token's literal in text) with a ValueError on the
#      device thread, which the plugin's loop does not catch: the server stops for every request in flight. Until the
#      plugin refuses such a prompt at admission (BoardEngine.text_only on the encoded ids, a 400), serve only clients
#      that send text.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${1:-hy4_serve}; PORT=${2:-18780}
shift $(( $# >= 2 ? 2 : $# ))
OUT=${OUT:-$HY4_HOST_ROOT/hy4/serve_runs/$NAME/server}
FORM=${FORM:-dfly2}
case "$FORM" in dfly2 | plain) ;; *) echo "[hy4] FORM=$FORM: dfly2 or plain"; exit 2 ;; esac
HEAD=${HEAD:-bf16}
case "$HEAD" in bf16 | bfp8) ;; *) echo "[hy4] HEAD=$HEAD: bf16 or bfp8"; exit 2 ;; esac

# switches of other experiments (and the preview's form of record) must not leak into this build
unset HY4_RING_EXTRA HY4_MLP_ROLE_BUFFERS HY4_WALK_FAULT HY4_OPT_SIZE HY4_KEY_SLOTS HY4_SHARED_CAPACITY
# nothing of the MTP form (tencent/Hy4 has no MTP layer) nor the preview router's pre-fetch table
MTP_VARS=(HY4_MTP_STREAMS HY4_MTP_SHARED_STREAMS HY4_MTP_TABLE_DIR HY4_PROMPT_ENTRIES HY4_DRAFT_HEAD_BFP8 HY4_MLP2_PRE
          HY4_MLP2_PRE_TABLE)
unset "${MTP_VARS[@]}"
# the caller's HY4_* variables that reach the build unless this script sets them (the launch's own are not listed)
OWN='^HY4_(HOST_ROOT|KBUILD|KTREE|PLUGIN|LOGS|LOCK|LOCK_[A-Z0-9_]+|QUIET_CMD|GALAXY_LOCK_SH|FAMILY|FAMILY_FILE|FAMILY_KEEP)$'
INHERITED=$(compgen -e | grep '^HY4_' | grep -vE "$OWN" | sort)
export HY4_FAMILY=hy4
export HY4_FAMILY_KEEP=${HY4_FAMILY_KEEP:-}  # (the family file reads it under this script's set -u)
FAMILY_FILE=${HY4_FAMILY_FILE:-$HY4_HOST_ROOT/hy4/tools/hy4_family.sh}
[ -r "$FAMILY_FILE" ] || { echo "[hy4] no family file $FAMILY_FILE (HY4_FAMILY_FILE)"; exit 2; }
# (the family's directories: HY4_HF_MODEL, HY4_MOE_STREAMS, HY4_SHARED_STREAMS, HY4_DFLY_SHARD, HY4_DFLY2_WEIGHTS,
# PREFILL_TTNN_CACHE, ...; it unsets the MTP layer's variables and the pre-fetch table)
source "$FAMILY_FILE" || exit 2
SET=(HY4_FAMILY HY4_HF_MODEL HY4_MOE_STREAMS HY4_SHARED_STREAMS HY4_DFLY_SHARD HY4_DFLY2_WEIGHTS PREFILL_TTNN_CACHE
     HY4_ROPE_PAIRING HY4_DM_SPLIT)
if [ "$FORM" = dfly2 ]; then
    export HY4_DM_WALK=1 HY4_DM_PACK=1
    SET+=(HY4_DM_WALK HY4_DM_PACK)
fi
SWITCHES=${SWITCHES:-$HERE/hy4.env}
OVERRIDDEN=()
if [ "$SWITCHES" != none ]; then
    [ -r "$SWITCHES" ] || { echo "[hy4] no switch file $SWITCHES (SWITCHES)"; exit 2; }
    while IFS= read -r kv || [ -n "$kv" ]; do
        case "$kv" in '' | '#'*) continue ;; esac
        k=${kv%%=*}; v=${kv#*=}
        if [ -n "${!k+x}" ] && [ "${!k}" != "$v" ]; then
            OVERRIDDEN+=("$k:${!k}->$v")
        fi
        export "$kv"; SET+=("$k")
    done < "$SWITCHES"
fi
[ ${#OVERRIDDEN[@]} = 0 ] || echo "[hy4] $SWITCHES overrode the caller's shell (use EXTRA_ENV to override): ${OVERRIDDEN[*]}"
for kv in ${EXTRA_ENV:-}; do export "$kv"; SET+=("${kv%%=*}"); done
if [ "${HY4_MLP2_PRE:-0}" != 0 ] && [ -z "${HY4_MLP2_PRE_TABLE:-}" ]; then
    echo "[hy4] HY4_MLP2_PRE=$HY4_MLP2_PRE without HY4_MLP2_PRE_TABLE: the default table holds the preview's pick counts;" \
        "name a table of this checkpoint's (EXTRA_ENV=\"HY4_MLP2_PRE=$HY4_MLP2_PRE HY4_MLP2_PRE_TABLE=<file>\")"
    exit 2
fi
# (the inherited variables this script did not set afterwards)
LEFT=()
for n in $INHERITED; do
    case " ${SET[*]} " in *" $n "*) ;; *) [ -z "${!n+x}" ] || LEFT+=("$n=${!n}") ;; esac
done

LAYERS=${LAYERS:-78}
if [ -z "${SHARED+x}" ]; then
    SHARED=""; [ "$LAYERS" -ge 78 ] && SHARED=$(seq -s, 1 45)
fi
PARK_ROWS=5; [ "${PARK:-1}" = 1 ] || PARK_ROWS=0
ARGS=(
    # the model: LAYERS layers, one conversation of up to MAX_POSITIONS positions, the device's status read behind
    # every 4,096th decode pass, the tables sharded, the host's spin wait, prefill passes on the GRID grid
    --engine-arg "layers=$LAYERS" --engine-arg "max_positions=${MAX_POSITIONS:-1048576}" --engine-arg check_every=4096
    --engine-arg shard_tables=true --engine-arg pass_clock=true --engine-arg sync_before_read=false
    --engine-arg "prefill_grid=${GRID:-512}" --engine-arg spin_wait=true
    # measured decode pass plane in the serving loop (ms): 25.2 ms + 0.50 ms/row on the board (official Hy4, 78
    # layers, short contexts: logs/pf_b_s8_time_hy4_L78.log) plus ~2.0 ms serving-loop overhead
    # (serve_runs/hy4_gpqa1/server/stats_final.json: 8x1 = 31.3 ms vs 29.2 ms in the test) -> 27.2 + 0.5 * rows
    --engine-arg "pass_base_ms=${PASS_BASE_MS:-27.2}" --engine-arg "pass_row_ms=${PASS_ROW_MS:-0.5}"
)
[ -n "$SHARED" ] && ARGS+=(--engine-arg "shared_layers=[$SHARED]")
if [ "$FORM" = dfly2 ]; then
    BLOCK_MAX=${BLOCK_MAX:-7}
    # measured DFly2 acceptance and draft-section cost:
    #   accept=hy4_s4     board acceptance by depth 1..6 on recorded AgentX requests (logs/wp9/b9_df9_L78_S4.json)
    #   dfly_d0_s=0.0031  draft-section overhead in the serving loop (serve_runs/hy4_gpqa1/server/stats_final.json;
    #                     2.25..3.60 ms in logs/pf_b_s8_time_hy4_L78.log)
    #   dfly_step_s=0     the measured layouts do not separate a per-step slope; the whole section price is in dfly_d0_s
    ARGS+=(--engine-arg "dfly2=$HEAD" --engine-arg "block_max=$BLOCK_MAX"
           --set dfly2=true --set "block_max=$BLOCK_MAX" --set block_rule=short
           --set "accept=${ACCEPT:-hy4_s4}"
           --set "dfly_d0_s=${DFLY_D0_S:-0.0031}" --set "dfly_step_s=${DFLY_STEP_S:-0}")
else
    ARGS+=(--set block_max=1)
fi
# the scheduler as the preview's form of record runs it (serve_r30.sh): no prefill pass while an answer of at most
# 256 tokens decodes, or after 7 s; the shortest job's prefill first; at most 8 prefill passes in a row; rows kept for
# short answers (5 rows, at most 256 tokens, 2 s)
ARGS+=(
    --set policy=guard --set policy_k=256 --set max_wait_s=7 --set queue=sjf --set prefill_cap=8
    --set "park_rows=$PARK_ROWS" --set park_short=256 --set park_max_s=2
    --out "$OUT"
)
if [ "${DRY:-0}" = 1 ]; then
    for n in $(printf '%s\n' "${SET[@]}" | sort -u); do echo "env $n=${!n-}"; done
    for n in "${MTP_VARS[@]}"; do [ -z "${!n+x}" ] || echo "env $n=${!n}"; done  # (set by the family file?)
    for kv in "${LEFT[@]}"; do echo "inherited $kv"; done
    echo "cmd $HERE/../serve_engine_board.sh $NAME $PORT ${ARGS[*]}${*:+ $*}"
    exit 0
fi
# The expert roots must be directories: a mistyped path ends the start here, at once. What is missing INSIDE them
# serve_engine_board.sh builds before it takes the Galaxy lock (../prepare_on_start.py); the drafter's weights are not
# built at the start: HY4_DFLY2_WEIGHTS must hold them (fused/dfly2/weights.py).
for d in "$HY4_MOE_STREAMS" "$HY4_SHARED_STREAMS"; do
    [ -d "$d" ] || { echo "[hy4] $d is missing: correct the path, or create the directory to have the files built at the start"; exit 2; }
done
if [ "$FORM" = dfly2 ]; then
    [ -d "${HY4_DFLY2_WEIGHTS:-}" ] || { echo "[hy4] HY4_DFLY2_WEIGHTS=${HY4_DFLY2_WEIGHTS:-} is not a directory"; exit 2; }
    [ -f "${HY4_DFLY_SHARD:-}" ] || { echo "[hy4] HY4_DFLY_SHARD=${HY4_DFLY_SHARD:-} is not a file"; exit 2; }
fi
[ ${#LEFT[@]} = 0 ] || echo "[hy4] from the caller's shell, not set by this script (they reach the build): ${LEFT[*]}"
mkdir -p "$OUT"
exec "$HERE/../serve_engine_board.sh" "$NAME" "$PORT" "${ARGS[@]}" "$@"
