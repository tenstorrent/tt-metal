#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The server of the serving form of record ("r30": the model-build switches of the AgentX runs of 2026-12-02, a
# context of up to 1,048,576 positions), as a long-running BOARD job: serve_engine_board.sh (server.py --engine
# board; it takes the Galaxy lock and holds it for the server's whole life) with the form's model-build switches
# (r30.env), its engine arguments, and the scheduler's settings of the runs given at the START. README.md says what
# has to be on the host first, and what the life of 2026-12-02 ("r29") literally ran where it differs.
#
#   serve_r30.sh [log-name] [port] [server.py arguments ...]
#                                       (default agentx_r30 18760; this script execs the server: its pid is the
#                                        server's. Run it detached and wait for /health = 200. Arguments behind the
#                                        port go to the server BEHIND the form's: a later --engine-arg or --set of
#                                        the same name wins, e.g. a 6-layer build on the simulated mesh)
#   kill -TERM <pid>                    ONE SIGTERM ends it cleanly. Never kill -9.
#
# Env: HY4_HOST_ROOT (required, as for serve_engine_board.sh), OUT (the server's record directory, default
#      $HY4_HOST_ROOT/hy4/serve_runs/<log-name>/server), EXTRA_ENV ("HY4_A=1 HY4_B=2": switches set AFTER r30.env),
#      PARK (1: rows kept for short answers, 5 / 256 tokens / 2 s; 0: the rule off at the start), GRID (512),
#      HY4_MOE_STREAMS, HY4_SHARED_STREAMS, HY4_MTP_SHARED_STREAMS, HY4_MTP_TABLE_DIR (the expert files and the token
#      table; defaults under $HY4_HOST_ROOT/hy4/kernel/weights), HY4_MLP2_PRE_TABLE (default pre_table.pt beside
#      this file), PREFILL_TTNN_CACHE, HY4_KBUILD and HY4_PLUGIN (serve_engine_board.sh's and the plugin finder's).
#      DRY=1: print the environment this script sets and the server's command, start nothing.
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${1:-agentx_r30}; PORT=${2:-18760}
shift $(( $# >= 2 ? 2 : $# ))
OUT=${OUT:-$HY4_HOST_ROOT/hy4/serve_runs/$NAME/server}

# switches of other experiments must not leak into this build
# (HY4_SHARED_CAPACITY: the form takes the code's default, the picks a token; EXTRA_ENV="HY4_SHARED_CAPACITY=4" is r29's)
unset HY4_RING_EXTRA HY4_MLP_ROLE_BUFFERS HY4_WALK_FAULT HY4_OPT_SIZE HY4_KEY_SLOTS HY4_SHARED_CAPACITY
SET=()
while read -r kv; do
    case "$kv" in '' | '#'*) continue ;; esac
    export "$kv"; SET+=("${kv%%=*}")
done < "$HERE/r30.env"
export HY4_MLP2_PRE_TABLE=${HY4_MLP2_PRE_TABLE:-$HERE/pre_table.pt}
for kv in ${EXTRA_ENV:-}; do export "$kv"; SET+=("${kv%%=*}"); done

W=$HY4_HOST_ROOT/hy4/kernel/weights
export HY4_MOE_STREAMS=${HY4_MOE_STREAMS:-$W/moe}                              # (the dense FFN of layer 0)
export HY4_SHARED_STREAMS=${HY4_SHARED_STREAMS:-$W/moe_shared}                 # (MoE layers 1 .. 77, shared order)
export HY4_MTP_SHARED_STREAMS=${HY4_MTP_SHARED_STREAMS:-$W/moe_mtp_shared}     # (the draft layer, shared order)
export HY4_MTP_TABLE_DIR=${HY4_MTP_TABLE_DIR:-$W/mtp}                          # (the draft layer's token table)
export HY4_ROPE_PAIRING=interleaved
SET+=(HY4_MLP2_PRE_TABLE HY4_MOE_STREAMS HY4_SHARED_STREAMS HY4_MTP_SHARED_STREAMS HY4_MTP_TABLE_DIR HY4_ROPE_PAIRING)

SHARED=$(seq -s, 1 45)  # (MoE layers 1 .. 45 on ONE copy of the routed experts, read by both programs)
PARK_ROWS=5; [ "${PARK:-1}" = 1 ] || PARK_ROWS=0
ARGS=(
    # the model: 78 layers, one conversation of up to 1,048,576 positions (the key store sized by the pool:
    # key_slots is "auto" by default), 2 draft steps, the experts of layers 1 .. 45 in one copy; the device's status
    # read behind every 4,096th decode pass (and behind every pass slower than the model's slow_pass_s)
    --engine-arg layers=78 --engine-arg max_positions=1048576 --engine-arg check_every=4096
    --engine-arg draft_steps=2 --engine-arg shard_tables=true --engine-arg "shared_layers=[$SHARED]"
    --engine-arg pass_clock=true --engine-arg sync_before_read=false
    # the runs' settings that the model takes at its build: prefill passes on the 512 grid, the host's spin wait
    # (share 0.9, margin 1.0 ms: SpinWait's defaults)
    --engine-arg "prefill_grid=${GRID:-512}" --engine-arg spin_wait=true
    # the scheduler: no prefill pass while an answer of at most 256 tokens decodes, or after 7 s; the shortest job's
    # prefill first; at most 8 prefill passes in a row; verify blocks of up to 4 rows, rule "short"; rows kept for
    # short answers (5 rows, at most 256 tokens, 2 s)
    --set policy=guard --set policy_k=256 --set max_wait_s=7 --set queue=sjf --set prefill_cap=8
    --set block_max=4 --set block_rule=short
    --set "park_rows=$PARK_ROWS" --set park_short=256 --set park_max_s=2
    --out "$OUT"
)
if [ "${DRY:-0}" = 1 ]; then
    for n in $(printf '%s\n' "${SET[@]}" | sort -u); do echo "env $n=${!n}"; done
    echo "cmd $HERE/../serve_engine_board.sh $NAME $PORT ${ARGS[*]}${*:+ $*}"
    exit 0
fi
# The three expert roots must be directories: a mistyped path ends the start here, at once (a new host: create them,
# empty). What is missing INSIDE them serve_engine_board.sh builds before it takes the Galaxy lock
# (../prepare_on_start.py; with HY4_PREPARE_EXPERTS=0 it names what is missing and ends the start).
for d in "$HY4_MOE_STREAMS" "$HY4_SHARED_STREAMS" "$HY4_MTP_SHARED_STREAMS"; do
    [ -d "$d" ] || { echo "[agentx] $d is missing: correct the path, or create the directory to have the files built at the start (README.md, \"Files the build reads\")"; exit 2; }
done
[ "${HY4_MLP2_PRE:-0}" = 0 ] || [ -f "$HY4_MLP2_PRE_TABLE" ] || { echo "[agentx] no $HY4_MLP2_PRE_TABLE"; exit 2; }
mkdir -p "$OUT"
exec "$HERE/../serve_engine_board.sh" "$NAME" "$PORT" "${ARGS[@]}" "$@"
