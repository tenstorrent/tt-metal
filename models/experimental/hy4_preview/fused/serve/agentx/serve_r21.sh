#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The server of the AgentX runs of 2026-11-29 ("r21": 8 users, 73.39 tokens/s per user, 44.62 E2E in run a), as a
# long-running BOARD job: serve_engine_board.sh (server.py --engine board; it holds the Galaxy lock for the server's
# whole life) with that life's model-build switches (r21.env), engine arguments and start policy. README.md beside
# this file says what has to be on the host first.
#
#   serve_r21.sh [log-name] [port]      (default agentx_r21 18760; this script execs the server: its pid is the
#                                        server's. Run it detached and wait for /health = 200, about 18 minutes)
#   kill -TERM <pid>                    ONE SIGTERM ends it cleanly. Never kill -9.
#
# Env: HY4_HOST_ROOT (required, as for serve_engine_board.sh), OUT (the server's record directory, default
#      $HY4_HOST_ROOT/hy4/serve_runs/<log-name>/server), EXTRA_ENV ("HY4_A=1 HY4_B=2": switches set AFTER r21.env),
#      HY4_MOE_STREAMS, HY4_SHARED_STREAMS, HY4_MTP_STREAMS, HY4_MTP_SHARED_STREAMS (the expert files; defaults under
#      $HY4_HOST_ROOT/hy4/kernel/weights), HY4_MLP2_PRE_TABLE (default pre_table.pt beside this file).
: "${HY4_HOST_ROOT:?set HY4_HOST_ROOT to the directory that holds the work area of this host}"
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME=${1:-agentx_r21}; PORT=${2:-18760}
OUT=${OUT:-$HY4_HOST_ROOT/hy4/serve_runs/$NAME/server}

# switches of other experiments must not leak into this build
unset HY4_RING_EXTRA HY4_MLP_ROLE_BUFFERS HY4_WALK_FAULT HY4_OPT_SIZE
while read -r kv; do
    case "$kv" in '' | '#'*) continue ;; esac
    export "$kv"
done < "$HERE/r21.env"
export HY4_MLP2_PRE_TABLE=${HY4_MLP2_PRE_TABLE:-$HERE/pre_table.pt}
export HY4_DM_PACK=1  # (one host write and one host read a decode pass)
for kv in ${EXTRA_ENV:-}; do export "$kv"; done

W=$HY4_HOST_ROOT/hy4/kernel/weights
export HY4_MOE_STREAMS=${HY4_MOE_STREAMS:-$W/moe}
export HY4_SHARED_STREAMS=${HY4_SHARED_STREAMS:-$W/moe_shared}
export HY4_MTP_STREAMS=${HY4_MTP_STREAMS:-$W/moe_mtp}
export HY4_MTP_SHARED_STREAMS=${HY4_MTP_SHARED_STREAMS:-$W/moe_mtp_shared}
export HY4_ROPE_PAIRING=interleaved
for d in "$HY4_SHARED_STREAMS" "$HY4_MTP_SHARED_STREAMS"; do
    [ -d "$d" ] || { echo "[agentx] $d is missing (README.md, \"Expert files\")"; exit 2; }
done
[ "${HY4_MLP2_PRE:-0}" = 0 ] || [ -f "$HY4_MLP2_PRE_TABLE" ] || { echo "[agentx] no $HY4_MLP2_PRE_TABLE"; exit 2; }

SHARED=$(seq -s, 1 45)  # (MoE layers 1 .. 45 on ONE copy of the routed experts, read by both programs)
mkdir -p "$OUT"
exec "$HERE/../serve_engine_board.sh" "$NAME" "$PORT" \
    --engine-arg layers=78 --engine-arg max_positions=786432 --engine-arg check_every=512 \
    --engine-arg draft_steps=2 --engine-arg shard_tables=true --engine-arg "shared_layers=[$SHARED]" \
    --engine-arg pass_clock=true --engine-arg sync_before_read=false \
    --set policy=few_rows --set policy_k=4 --set max_wait_s=5 --set prefill_cap=8 --set block_max=4 \
    --set block_rule=short \
    --out "$OUT"
