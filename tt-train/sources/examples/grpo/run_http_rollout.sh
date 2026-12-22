#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# Launches a single-process GRPO trainer configured with the zero-MPI
# `http_remote_sync` backend against an external HTTP rollout worker and
# disaggregated weight-transfer service (no MPI / tt-run required).
#
# Start your compatible HTTP rollout server (exposing /health, /generate or
# /v1/completions, /pause_generation, /commit_weights, /flush_cache,
# /resume_generation) and weight-transfer service (/health, /migrate) first,
# then run:
#   run_http_rollout.sh --example boolq [--config <yaml>] [--script <py>]

set -euo pipefail

if [[ -z "${TT_METAL_HOME:-}" ]]; then
    echo "TT_METAL_HOME is not set" >&2
    exit 1
fi

GRPO_DIR="${TT_METAL_HOME}/tt-train/sources/examples/grpo"
EXAMPLE="boolq"
SCRIPT=""
CONFIG=""

while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --example)
            shift; EXAMPLE="$1" ;;
        --script)
            shift; SCRIPT="$1" ;;
        --config)
            shift; CONFIG="$1" ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
    shift
done

case "${EXAMPLE}" in
    boolq)
        : "${SCRIPT:=${GRPO_DIR}/boolq/boolq_training_example.py}"
        : "${CONFIG:=tt-train/configs/training_configs/grpo_boolq_llama_1b_http_rollout.yaml}"
        ;;
    *)
        echo "--example must be boolq, got '${EXAMPLE}'" >&2
        exit 1
        ;;
esac

cd "${TT_METAL_HOME}"
exec python3 "${SCRIPT}" --config "${CONFIG}"
