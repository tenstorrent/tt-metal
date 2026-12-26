#!/usr/bin/env bash
# Start the Qwen3.8-Flash-Next chat server on one 1x4 mesh of Blackhole chips, from this checkout's build.
#
#   tools/run_qwen38_chat_server.sh --profile tt-quietbox|p150-line|qb2 --checkpoint DIR --cache-root DIR [options]
#
#   --profile tt-quietbox   QuietBox, 4x p150b in an ethernet ring (verified; opened as a 1x4 line through the shipped
#                           mesh graph descriptor)
#   --profile p150-line     4x p150 in one host as an ethernet line, ttnn's default descriptor; the route is
#                           derived at start
#   --profile qb2           p300-based box (QuietBox 2, or a 4x p300 host with --instance 0|1) -- UNTESTED, see README
#   --devices A,B,C,D       run p150-line (or tt-quietbox, for a ring) on these four KMD device nodes (four chips of a larger host); a container
#                           that presents exactly four nodes runs p150-line on them without it
#   --checkpoint DIR        the ModelScope checkpoint directory (tools/download_checkpoint.py)
#   --cache-root DIR        the converted weights, the BF4 expert cache, the model I/O cache, the JIT cache and the run
#                           directories (about 23 GB for 32k plus 69 GB of BF4 experts on the first start)
#   --allocated-context N   32768 (default) | 65536 | 131072 | 262144
#   --mtp K                 multi-token-prediction drafting depth, 3, 4 or 5 (off by default; greedy chunked-mode requests draft, and with --sampling sampled ones too)
#   --long-chunks           accepted for compatibility: the 128-row chunks are the server's default (combines with --mtp)
#   --prefill-slab ROWS     prefill in slabs of ROWS rows (a multiple of 128 in 256..2048; the MoE serves the multiples of 512)
#                           ahead of the 128-row chunks (off by default; implies --long-chunks; combines with --mtp)
#   --no-sampling           serve greedy requests only (the default server takes --sampling: a request naming no
#                           sampling field is still the bitwise greedy stream, temperature > 0 samples)
#   --stall-seconds N       a request with no completed device step for N seconds ends the server with exit 1 so a
#                           supervisor restarts it (default 300; every decode step, prefill event and admission from
#                           the queue restarts the clock, so a long prompt never trips it); 0 disables the watchdog
#   --lanes B               serve up to B concurrent greedy requests through the MTP lane chain (needs --mtp and
#                           --no-sampling; B x (K + 1) <= 32 rows)
#   --lanes-stall-budget S  with --lanes: the admission work (seconds) the decoding lanes wait for before their pass
#                           runs between two segments of an admission; off: every admission runs whole (default 0.5)
#   --port N --host ADDR    default 8000 on 0.0.0.0
#   --acceptance            replay the shipped CPU greedy records (tools/acceptance/greedy-prompts.jsonl) at startup
#   --acceptance-prompts F  replay the records in F instead
#   --require-json-96       refuse to serve unless the json record matches the CPU 96/96
#   --acceptance-only       replay acceptance, write evidence and stop (requires --acceptance or --acceptance-prompts)
#   --prepare-only          build the BF4 expert cache (convert the missing layers) and stop; --bf4-stage-limit N
#                           converts at most N layers per run (resumable)
#   --serve-seconds N       stop after N seconds (default: until SIGTERM)
#   --python PATH           the interpreter that imports ttnn (default: <checkout>/python_env/bin/python)
#   --validate-only         run the checks and the CPU preparation, do not open the mesh
#   --prefill-mode M        chunked (default) | teacher_forced (every prompt token through the decode step)
#   --agreement-reference F --agreement-parts "P Q" --agreement-items "ID ID" --agreement-full-logits DIR
#                           teacher-force the reference corpus Q38-REF-v1 through the chain before READY and write
#                           the agreement records, the device column and its score against F (needs the sampled
#                           server; see tools/qwen38_reference_corpus.py)
#   --agreement-verify [--agreement-verify-accept N,N,..]: score the MTP verify rows instead (needs --mtp)
#   QWEN38_DENSE_WEIGHT_DTYPE=bf8|bf16|bf4 (environment; default bf8): the resident dense matmul
#                           weights' dtype (ttnn/decode_matmul.py); the launcher passes it through and prints it
#
# The checkout this script lives in must be built (build_metal.sh, create_venv.sh); the server admits only a ttnn
# imported from it and records the checkout's commit, tree and extension digest as the runtime identity; a tree without
# git history (a CI image) names its commit in QWEN38_TT_METAL_SHA.
# Start it from any directory, the model directory included: relative path arguments are the
# caller's, and the interpreter runs from the repository root so the model's own ttnn/ package never shadows ttnn.
#
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

readonly HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly MODEL_DIR="$(cd -- "$HERE/.." && pwd -P)"
readonly REPO_ROOT="$(cd -- "$MODEL_DIR/../../../.." && pwd -P)"
readonly SERVER="$HERE/qwen38_chat_server.py"
readonly DEVICE_ROOT=/dev/tenstorrent

die() { printf 'run_qwen38_chat_server: %s\n' "$*" >&2; exit 2; }
usage() { sed -n '2,53p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

profile= instance=0 devices= checkpoint= cache_root= allocated_context=32768 mtp= port=8000 host=0.0.0.0 long_chunks=
prefill_slab=
acceptance= acceptance_prompts= require_json_96= acceptance_only= prepare_only= bf4_stage_limit=
serve_seconds= python= validate_only= prefill_mode=chunked sampling=1 stall_seconds=300 lanes= lanes_stall_budget=
agreement_reference= agreement_parts= agreement_items= agreement_full_logits= agreement_verify= agreement_verify_accept=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile) profile=${2-}; shift 2 ;;
        --instance) instance=${2-}; shift 2 ;;
        --devices) devices=${2-}; shift 2 ;;
        --checkpoint) checkpoint=${2-}; shift 2 ;;
        --cache-root) cache_root=${2-}; shift 2 ;;
        --allocated-context) allocated_context=${2-}; shift 2 ;;
        --mtp) mtp=${2-}; shift 2 ;;
        --long-chunks) long_chunks=1; shift ;;
        --prefill-slab) prefill_slab=${2-}; shift 2 ;;
        --no-sampling) sampling=; shift ;;
        --stall-seconds) stall_seconds=${2-}; shift 2 ;;
        --lanes) lanes=${2-}; shift 2 ;;
        --lanes-stall-budget) lanes_stall_budget=${2-}; shift 2 ;;
        --port) port=${2-}; shift 2 ;;
        --host) host=${2-}; shift 2 ;;
        --acceptance) acceptance=1; shift ;;
        --acceptance-prompts) acceptance_prompts=${2-}; shift 2 ;;
        --require-json-96) require_json_96=1; shift ;;
        --acceptance-only) acceptance_only=1; shift ;;
        --prepare-only) prepare_only=1; shift ;;
        --bf4-stage-limit) bf4_stage_limit=${2-}; shift 2 ;;
        --serve-seconds) serve_seconds=${2-}; shift 2 ;;
        --python) python=${2-}; shift 2 ;;
        --prefill-mode) prefill_mode=${2-}; shift 2 ;;
        --validate-only) validate_only=1; shift ;;
        --agreement-reference) agreement_reference=${2-}; shift 2 ;;
        --agreement-parts) agreement_parts=${2-}; shift 2 ;;
        --agreement-items) agreement_items=${2-}; shift 2 ;;
        --agreement-full-logits) agreement_full_logits=${2-}; shift 2 ;;
        --agreement-verify) agreement_verify=1; shift ;;
        --agreement-verify-accept) agreement_verify_accept=${2-}; shift 2 ;;
        -h|--help) usage ;;
        *) die "unknown argument $1 (see --help)" ;;
    esac
done
[[ -n "$profile" && -n "$checkpoint" && -n "$cache_root" ]] || usage
[[ -d "$checkpoint" ]] || die "--checkpoint $checkpoint is not a directory"
[[ "$allocated_context" =~ ^(32768|65536|131072|262144)$ ]] || die "--allocated-context must be 32768, 65536, 131072 or 262144"
[[ "$instance" =~ ^[01]$ ]] || die "--instance must be 0 or 1"
[[ -z "$devices" || "$devices" =~ ^[0-9]+,[0-9]+,[0-9]+,[0-9]+$ ]] || die "--devices must be four device nodes, e.g. 4,5,6,7"
[[ -z "$bf4_stage_limit" || "$bf4_stage_limit" =~ ^[1-9][0-9]*$ ]] || die "--bf4-stage-limit must be a positive integer"
[[ "$stall_seconds" =~ ^[0-9]+$ ]] || die "--stall-seconds must be a whole number of seconds (0 disables the watchdog)"
[[ -z "$lanes" || "$lanes" =~ ^[1-9][0-9]*$ ]] || die "--lanes must be a positive integer"
[[ -z "$acceptance" || -z "$acceptance_prompts" ]] || die "--acceptance and --acceptance-prompts are alternatives"
[[ -z "${TT_METAL_HOME:-}" || "$(cd -- "$TT_METAL_HOME" && pwd -P)" == "$REPO_ROOT" ]] \
    || die "TT_METAL_HOME=$TT_METAL_HOME is not this checkout ($REPO_ROOT); unset it or run that checkout's launcher"
for name in checkpoint cache_root acceptance_prompts python agreement_reference agreement_full_logits; do
    [[ -z "${!name}" || "${!name}" == /* ]] || printf -v "$name" '%s/%s' "$PWD" "${!name}"
done
cd "$REPO_ROOT"  # from here on the real ttnn package comes first, not the model's own ttnn/
python=${python:-$REPO_ROOT/python_env/bin/python}
[[ -x "$python" ]] || die "no python at $python: build this checkout (build_metal.sh, create_venv.sh) or pass --python"

case "$profile" in
    tt-quietbox)
        [[ "$instance" == 0 ]] || die "--instance applies to --profile qb2"
        # --devices: four chips of a larger host that form an ethernet ring
        hardware_profile=tt-quietbox visible_devices=${devices:-0,1,2,3}
        descriptor="$HERE/qb_p150_x4_1x4_line_mesh_graph_descriptor.textproto" ;;
    p150-line)
        [[ "$instance" == 0 ]] || die "--instance applies to --profile qb2"
        # UMD reads TT_VISIBLE_DEVICES as indices over the nodes present: 0..3 when the chips are all the host
        # presents (a container), else their node numbers (hardware_profiles.with_device_nodes; the server checks)
        present=$(ls -- "$DEVICE_ROOT" 2>/dev/null | grep -xE '[0-9]+' | sort -n | paste -sd, -) || present=
        if [[ -z "$devices" && "$present" =~ ^[0-9]+(,[0-9]+){3}$ && "$present" != 0,1,2,3 ]]; then devices=$present; fi
        visible_devices=${devices:-0,1,2,3}
        sorted=$(tr , '\n' <<<"$visible_devices" | sort -n | paste -sd, -)
        if [[ "$sorted" == "$present" ]]; then visible_devices=0,1,2,3; fi
        hardware_profile=p150-line descriptor= ;;
    qb2)
        [[ -z "$devices" ]] || die "--devices applies to --profile p150-line"
        printf 'run_qwen38_chat_server: the qb2 profile is UNTESTED (no QuietBox 2 was available); the first run prints the derived route to pin\n' >&2
        if [[ "$instance" == 0 ]]; then hardware_profile=tt-quietbox-2 visible_devices=0,1,2,3; else hardware_profile=tt-quietbox-2-instance-1 visible_devices=4,5,6,7; fi
        descriptor="$HERE/qb2_p300_1x4_line_mesh_graph_descriptor.textproto" ;;
    *) die "--profile must be tt-quietbox, p150-line or qb2" ;;
esac

# -- the checkout identity the server admits (printed here, proven there) -----------------------------------------
if [[ -e "$REPO_ROOT/.git" ]]; then
    head=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null) || die "$REPO_ROOT is not a git checkout"
    dirty=$(git -C "$REPO_ROOT" status --porcelain=v1 --untracked-files=no | wc -l | tr -d ' ')
else  # a tree without git history, such as a CI image: the server admits the head declared in QWEN38_TT_METAL_SHA
    head=${QWEN38_TT_METAL_SHA:-} dirty=0
    [[ "$head" =~ ^[0-9a-f]{40}$ ]] \
        || die "$REPO_ROOT has no git history: set QWEN38_TT_METAL_SHA to the commit it was built from"
fi
extension=$("$python" -c 'import ttnn._ttnn as m; print(m.__file__)') || die "$python cannot import ttnn"
case "$(readlink -f -- "$extension")" in
    "$REPO_ROOT"/*) ;;
    *) die "$python imports ttnn from $extension, not from this checkout; build it or pass the checkout's --python" ;;
esac

# -- caches, run directory, environment ---------------------------------------------------------------------------------
label="c$allocated_context-$hardware_profile"
caches="$cache_root/caches/$label"
run_dir="$cache_root/runs/q38-chat-server-$hardware_profile-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$caches/components" "$cache_root/caches/bf4-experts" "$caches/model-io" "$cache_root/jit-cache" "$run_dir/tmp"

export TT_METAL_HOME="$REPO_ROOT"
export TT_VISIBLE_DEVICES="$visible_devices"
[[ -z "$descriptor" ]] || export TT_MESH_GRAPH_DESC_PATH="$descriptor"
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_METAL_CACHE="${QWEN38_JIT_CACHE_DIR:-$cache_root/jit-cache}"
export TT_METAL_LOGS_PATH="$run_dir/metal-logs"
export TMPDIR="$run_dir/tmp"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

# the BF4 expert cache is keyed by the build identity inside; one root serves every allocated context
args=(
    --hardware-profile "$hardware_profile"
    --checkpoint "$checkpoint"
    --component-cache-root "$caches/components"
    --routed-bf4-scratch-root "$cache_root/caches/bf4-experts"
    --model-io-cache-root "$caches/model-io"
    --phase-log "$run_dir/phase-markers.jsonl"
    --evidence "$run_dir"
    --allocated-context "$allocated_context"
    --prefill-mode "$prefill_mode"
    --host "$host" --port "$port"
)
[[ -z "$devices" ]] || args+=(--device-nodes "$devices")
# measurement only: a device-profile session (the profiler variables set) serves through the MTP chain
[[ -n "$mtp" || -z "${QWEN38_MEAS_PROFILE_MTP:-}" || -z "${TT_METAL_DEVICE_PROFILER:-}" ]] || mtp=$QWEN38_MEAS_PROFILE_MTP
if [[ -n "$mtp" ]]; then
    [[ "$mtp" == 3 || "$mtp" == 4 || "$mtp" == 5 ]] || die "--mtp takes 3, 4 or 5, got $mtp"
    args+=(--mtp "$mtp")
fi
[[ -z "$long_chunks" ]] || args+=(--long-chunks)
if [[ -n "$prefill_slab" ]]; then
    [[ "$prefill_slab" =~ ^[0-9]+$ && $((prefill_slab % 128)) == 0 && "$prefill_slab" -ge 256 && "$prefill_slab" -le 2048 ]] \
        || die "--prefill-slab takes a multiple of 128 in 256..2048 (the MoE serves the multiples of 512; 2048 rows is the largest slab measured to serve), got $prefill_slab"
    args+=(--prefill-slab "$prefill_slab")
fi
[[ -z "$sampling" ]] || args+=(--sampling)
[[ "$stall_seconds" == 0 ]] || args+=(--stall-seconds "$stall_seconds")
[[ -z "$lanes" ]] || args+=(--lanes "$lanes")
if [[ -n "$lanes" ]]; then
    # The single-lane chain beside the lanes only checks them: its fast programs' persistent L1 (a stage on every core)
    # does not fit beside the lanes' own and the 2048-row prefill slab.
    single=gr_span,greedy_rows,gdn_rows_solve,mtp_mix,draft_glue,qsa_rows_attend
    export QWEN38_FUSED_OFF="${QWEN38_FUSED_OFF:+$QWEN38_FUSED_OFF,}$single"
    export QWEN38_GDN_IN_ROWS_STRIPS="${QWEN38_GDN_IN_ROWS_STRIPS:-core}"
    # two users of four rows: their pass runs its layer boundaries on gr_span's eight-row form
    if [[ -n "$mtp" ]] && (( lanes * (mtp + 1) == 8 )); then export QWEN38_LANES_SPAN="${QWEN38_LANES_SPAN:-1}"; fi
fi
[[ -z "$lanes_stall_budget" ]] || args+=(--lanes-stall-budget "$lanes_stall_budget")
[[ -z "$acceptance" ]] || args+=(--acceptance-prompts "$HERE/acceptance/greedy-prompts.jsonl")
[[ -z "$acceptance_prompts" ]] || args+=(--acceptance-prompts "$acceptance_prompts")
[[ -z "$acceptance_only" ]] || args+=(--acceptance-only)
[[ -z "$require_json_96" ]] || args+=(--require-json-96)
[[ -z "$prepare_only" ]] || args+=(--prepare-only)
[[ -z "$bf4_stage_limit" ]] || args+=(--bf4-stage-limit "$bf4_stage_limit")
[[ -z "$validate_only" ]] || args+=(--validate-only)
if [[ -n "$agreement_reference" ]]; then
    [[ -n "$sampling" ]] || die "--agreement-reference needs the sampled server (drop --no-sampling)"
    [[ -f "$agreement_reference" ]] || die "--agreement-reference $agreement_reference is not a file"
    args+=(--agreement-reference "$agreement_reference")
    if [[ -n "$agreement_parts" ]]; then read -r -a agreement_part_list <<<"$agreement_parts"; args+=(--agreement-parts "${agreement_part_list[@]}"); fi
    if [[ -n "$agreement_items" ]]; then read -r -a agreement_item_list <<<"$agreement_items"; args+=(--agreement-items "${agreement_item_list[@]}"); fi
    [[ -z "$agreement_full_logits" ]] || args+=(--agreement-full-logits "$agreement_full_logits")
    [[ -z "$agreement_verify" ]] || args+=(--agreement-verify)
    [[ -z "$agreement_verify_accept" ]] || args+=(--agreement-verify-accept "$agreement_verify_accept")
else
    [[ -z "$agreement_parts$agreement_items$agreement_full_logits" ]] || die "--agreement-parts, --agreement-items and --agreement-full-logits need --agreement-reference"
fi

printf 'run_qwen38_chat_server: checkout %s (%s) head %s%s\n' "$REPO_ROOT" "$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)" "$head" "$([[ "$dirty" == 0 ]] || printf ' (%s modified files)' "$dirty")" >&2
printf 'run_qwen38_chat_server: python %s, ttnn extension %s\n' "$python" "$extension" >&2
printf 'run_qwen38_chat_server: profile %s devices %s context %s run %s\n' "$hardware_profile" "$visible_devices" "$allocated_context" "$run_dir" >&2
[[ -z "${QWEN38_DENSE_WEIGHT_DTYPE:-}" ]] || printf 'run_qwen38_chat_server: QWEN38_DENSE_WEIGHT_DTYPE=%s (resident dense matmul weights; default bf8)\n' "$QWEN38_DENSE_WEIGHT_DTYPE" >&2
if [[ -n "$serve_seconds" ]]; then
    exec timeout --signal=TERM "$serve_seconds" "$python" "$SERVER" "${args[@]}"
fi
exec "$python" "$SERVER" "${args[@]}"
