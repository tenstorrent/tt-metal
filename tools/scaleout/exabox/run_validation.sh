#!/bin/bash

# Source MPI interface validation utility
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/utils/mpi_if_selection.sh"
source "$SCRIPT_DIR/utils/host_utils.sh"
# tag_stream: tags each line with [host][time] (see utils/log_utils.sh)
source "$SCRIPT_DIR/utils/log_utils.sh"

# Function to display help
show_help() {
    cat << EOF
Usage: $0 --hosts <comma-separated-host-list> [--image <docker-image>] [OPTIONS]

Run cluster validation commands for multiple iterations.

Required Options:
    --hosts <host-list>                     Comma-separated list of hosts

Optional:
    --image [docker-image]                  Docker image to use ("none" to use local build).
                                            If an image is given, uses it; if the flag is passed with
                                            no value, or omitted entirely, uses the default image:
                                            $DOCKER_IMAGE_DEFAULT
    --skip-version-check                     Skip the tt-smi/KMD/firmware version checks run on all hosts
                                            before validation (see minimum versions in utils/host_utils.sh)
    --skip-cross-host-port-down               Skip quiescing cross-host Ethernet ports before each reset
                                            (required for non-Blackhole systems)
    --cabling-descriptor-path <path>        Path to cabling descriptor file
                                            (default: /data/scaleout_configs/bh_glx_exabox/cabling_descriptor.textproto)
    --deployment-descriptor-path <path>     Path to deployment descriptor file
                                            (default: /data/scaleout_configs/bh_glx_exabox/deployment_descriptor.textproto)
    --iterations <number>                   Number of times to run the full validation sequence (default: 50)
                                            Each iteration runs run_cluster_validation with 10 internal iterations

    --factory-descriptor-path <path>        Path to pregenerated factory system descriptor (FSD) file (.textproto)
                                            (if provided, cabling and deployment descriptors are ignored)
    --output <directory>                    Output directory for log files
                                            (default: "<comma-separated-hosts>-<timestamp>")
    --volume <host-path>                    Additional volume mount for Docker containers (can be repeated)
                                            /data/scaleout_configs is mounted by default when it exists on
                                            the host; each host path is mounted at the same path inside
                                            the container
    --mpi-if <interface>                    Network interface for MPI TCP transport
                                            (auto-detected if not specified)
    --mpi-args <args>                       Extra arguments passed directly to mpirun (quoted string)
                                            e.g. --mpi-args "--tag-output"
    --validation-args <args>                Extra arguments passed verbatim to run_cluster_validation (quoted string)
                                            e.g. --validation-args "--min-connections 2 --hard-fail"
                                            Use this for any run_cluster_validation flag (relaxed validation, strict
                                            failure, connectivity prints, metrics logging, etc.)
    --qsfp-module-reset [tool-path]         On every link retrain iteration, each host first resets the QSFP-DD
                                            modules on its own side of the missing links (tt-qsfp reset over
                                            IPMI I2C; tt-qsfp ships in the tt-syseng-diag package >= 0.2.0), then
                                            the usual Ethernet link retrain runs. The tool must be at the same
                                            path on every host (default: \$QSFP_RESET_TOOL, else
                                            $QSFP_RESET_TOOL_DEFAULT) and each host needs passwordless sudo for
                                            ipmitool. tt-qsfp's per-cage result codes are logged and written to
                                            qsfp_module_reset_report_<host>.csv; a failed reset never stops the
                                            Ethernet link retrain. With a docker image the reset is
                                            issued on the host over ssh-to-self (the container cannot see the
                                            host's sudo rules), so key-based ssh to itself must work without an
                                            agent. Hosts missing any of this are named before the run and skip
                                            the module reset there. Tuning flags (--qsfp-reset-settle-s,
                                            --qsfp-reset-timeout-s, --qsfp-reset-dry-run) go through
                                            --validation-args.
    --help                                  Display this help message and exit

================================================================================
To see the full list of run_cluster_validation flags forwardable via
--validation-args, run (no cluster needed, --hosts is not required):

    $0 --image <image> --validation-args "--help"
================================================================================

Example:
    $0 --hosts bh-glx-c01u02,bh-glx-c01u08,bh-glx-c02u02,bh-glx-c02u08 \\
       --image ghcr.io/tenstorrent/tt-metal/upstream-tests-wh-6u:latest \\
       --iterations 100
EOF
}

# Parse command line arguments
HOSTS=""
DOCKER_IMAGE=""
# Default image used when --image is omitted (or passed with no value). The tag moves when the
# exabox-tools image workflow is run with "make latest" (see tools/scaleout/exabox/README.md).
DOCKER_IMAGE_DEFAULT="ghcr.io/tenstorrent/tt-metal/exabox-tools:latest"
SKIP_VERSION_CHECK=false
SKIP_CROSS_HOST_PORT_DOWN=false
# Host-side QSFP-DD module reset inside run_cluster_validation's retrain loop (--qsfp-module-reset).
QSFP_MODULE_RESET=false
QSFP_RESET_TOOL_DEFAULT="/usr/local/bin/tt-qsfp"
QSFP_RESET_TOOL="${QSFP_RESET_TOOL:-$QSFP_RESET_TOOL_DEFAULT}"
CABLING_DESCRIPTOR_PATH="/data/scaleout_configs/bh_glx_exabox/cabling_descriptor.textproto"
DEPLOYMENT_DESCRIPTOR_PATH="/data/scaleout_configs/bh_glx_exabox/deployment_descriptor.textproto"
ITERATIONS=50

FACTORY_DESCRIPTOR_PATH=""
OUTPUT_DIR=""  # default computed after --hosts is known: "<comma-separated-hosts>-<timestamp>"
# /data/scaleout_configs is a Markham-cluster convention. Only mount it when it
# actually exists locally; otherwise Docker fails trying to auto-create the
# missing bind-mount source path (mkdir: permission denied) and every rank dies
# before run_cluster_validation starts. Sites that keep configs elsewhere just
# pass them via --volume / the descriptor path flags.
EXTRA_VOLUMES=()
[[ -d /data/scaleout_configs ]] && EXTRA_VOLUMES+=(/data/scaleout_configs)
MPI_IF=""
MPI_IF_EXPLICIT=false
MPI_EXTRA_ARGS=()
VALIDATION_EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --hosts)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --hosts requires a non-empty value"
                exit 1
            fi
            HOSTS="$2"
            shift 2
            ;;
        --image)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                # No value provided: fall back to the default image.
                DOCKER_IMAGE="$DOCKER_IMAGE_DEFAULT"
                shift
            else
                DOCKER_IMAGE="$2"
                shift 2
            fi
            ;;
        --skip-version-check)
            SKIP_VERSION_CHECK=true
            shift
            ;;
        --skip-cross-host-port-down)
            SKIP_CROSS_HOST_PORT_DOWN=true
            shift
            ;;
        --cabling-descriptor-path)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --cabling-descriptor-path requires a non-empty value"
                exit 1
            fi
            CABLING_DESCRIPTOR_PATH="$2"
            shift 2
            ;;
        --deployment-descriptor-path)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --deployment-descriptor-path requires a non-empty value"
                exit 1
            fi
            DEPLOYMENT_DESCRIPTOR_PATH="$2"
            shift 2
            ;;
        --factory-descriptor-path)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --factory-descriptor-path requires a non-empty value"
                exit 1
            fi
            FACTORY_DESCRIPTOR_PATH="$2"
            shift 2
            ;;
        --iterations)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --iterations requires a non-empty value"
                exit 1
            fi
            if ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "Error: --iterations must be a positive integer, got '$2'"
                exit 1
            fi
            ITERATIONS="$2"
            shift 2
            ;;
        --output)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --output requires a non-empty value"
                exit 1
            fi
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --volume)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --volume requires a non-empty value"
                exit 1
            fi
            EXTRA_VOLUMES+=("$2")
            shift 2
            ;;
        --mpi-if)
            if [[ -z "$2" ]] || [[ "$2" == --* ]]; then
                echo "Error: --mpi-if requires a non-empty value"
                exit 1
            fi
            MPI_IF="$2"
            MPI_IF_EXPLICIT=true
            shift 2
            ;;
        --mpi-args)
            if [[ -z "$2" ]]; then
                echo "Error: --mpi-args requires a non-empty value"
                exit 1
            fi
            read -ra _extra <<< "$2"
            MPI_EXTRA_ARGS+=("${_extra[@]}")
            shift 2
            ;;
        --validation-args)
            if [[ -z "$2" ]]; then
                echo "Error: --validation-args requires a non-empty value"
                exit 1
            fi
            read -ra _extra <<< "$2"
            for _a in "${_extra[@]}"; do
                if [[ "$_a" == "--cross-host-port-down" || "$_a" == "--cross-host-port-down="* ]]; then
                    echo "Error: --cross-host-port-down is not allowed in --validation-args; it is handled automatically before each reset (disable with --skip-cross-host-port-down)."
                    exit 1
                fi
                if [[ "$_a" == "--qsfp-module-reset" || "$_a" == "--qsfp-module-reset="* || "$_a" == "--qsfp-reset-tool" || "$_a" == "--qsfp-reset-tool="* ]]; then
                    echo "Error: $_a is not allowed in --validation-args; use this script's --qsfp-module-reset [tool-path], which also checks each host for it."
                    exit 1
                fi
            done
            VALIDATION_EXTRA_ARGS+=("${_extra[@]}")
            shift 2
            ;;
        --qsfp-module-reset)
            QSFP_MODULE_RESET=true
            if [[ -n "$2" ]] && [[ "$2" != --* ]]; then
                QSFP_RESET_TOOL="$2"
                shift 2
            else
                shift
            fi
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            echo "Error: Unknown option: $1"
            echo ""
            show_help
            exit 1
            ;;
    esac
done

# --image is optional: fall back to the default image when omitted entirely.
if [[ -z "$DOCKER_IMAGE" ]]; then
    DOCKER_IMAGE="$DOCKER_IMAGE_DEFAULT"
fi

if [[ "$QSFP_MODULE_RESET" == true ]]; then
    for _arg in "${VALIDATION_EXTRA_ARGS[@]}"; do
        if [[ "$_arg" == "--skip-retrain" || "$_arg" == "--skip-retrain="* ]]; then
            echo "Error: --qsfp-module-reset runs inside the link retrain loop; drop --skip-retrain from --validation-args or drop --qsfp-module-reset."
            exit 1
        fi
    done
    if [[ "$QSFP_RESET_TOOL" != /* ]]; then
        echo "Error: --qsfp-module-reset tool path must be absolute (it is run on every host): $QSFP_RESET_TOOL"
        exit 1
    fi
    # Inside the container the binary runs as the caller's uid and cannot see the host's sudo
    # rules, so the module reset is issued on the host over ssh-to-self.
    VALIDATION_EXTRA_ARGS+=(--qsfp-module-reset --qsfp-reset-tool "$QSFP_RESET_TOOL")
    [[ "$DOCKER_IMAGE" != "none" ]] && VALIDATION_EXTRA_ARGS+=(--qsfp-reset-via-ssh)
fi

# If the operator forwarded --help / -h through --validation-args, just print
# run_cluster_validation --help from the docker image and exit. Short-circuits
# before --hosts validation since no cluster operation is performed.
for _arg in "${VALIDATION_EXTRA_ARGS[@]}"; do
    if [[ "$_arg" == "--help" || "$_arg" == "-h" ]]; then
        exec docker run --rm --entrypoint='' "$DOCKER_IMAGE" \
            ./build/tools/scaleout/run_cluster_validation --help
    fi
done

# Validate required arguments
if [[ -z "$HOSTS" ]]; then
    echo "Error: --hosts is required"
    echo ""
    show_help
    exit 1
fi

check_duplicate_hosts "$HOSTS" || exit 1

# Validate/auto-detect MPI interface with first host from the list
FIRST_HOST="${HOSTS%%,*}"
if [[ "$MPI_IF_EXPLICIT" == "true" ]]; then
    validate_mpi_interface "$MPI_IF" "true" "$FIRST_HOST"
else
    MPI_IF=$(validate_mpi_interface "" "false" "$FIRST_HOST")
    # Check if validation failed (command substitution only exits subshell, not parent)
    if [[ -z "$MPI_IF" ]]; then
        echo "Error: MPI interface auto-detection failed" >&2
        exit 1
    fi
fi

# Default output dir when not overridden by --output: the comma-separated host list followed by a
# timestamp, e.g. "bh-glx-c01u02,bh-glx-c01u08-20260720_131500". Keeps each run's artifacts distinct.
if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="${HOSTS}-$(date +%Y%m%d_%H%M%S)"
fi

run_cross_host_port_down() {
    if [[ -n "$FACTORY_DESCRIPTOR_PATH" ]]; then
        local descriptor_args=(--factory-descriptor-path "$FACTORY_DESCRIPTOR_PATH")
    else
        local descriptor_args=(--cabling-descriptor-path "$CABLING_DESCRIPTOR_PATH" --deployment-descriptor-path "$DEPLOYMENT_DESCRIPTOR_PATH")
    fi

    local volume_args=()
    for vol in "${EXTRA_VOLUMES[@]}"; do
        volume_args+=(--volume "$vol")
    done

    if [[ $DOCKER_IMAGE == "none" ]]; then
        local bin_cmd
        bin_cmd=$(printf '%q ' ./build/tools/scaleout/run_cluster_validation \
            "${descriptor_args[@]}" \
            --cross-host-port-down)
        mpirun --host "$HOSTS" --mca mpi_ft_enable 1 \
            --mca btl_tcp_if_include "$MPI_IF" \
            "${MPI_EXTRA_ARGS[@]}" \
            ./build/tools/scaleout/tt-run-rank -- bash -c "h=\$(hostname); exec $bin_cmd > >(while IFS= read -r l; do printf '[%s] %s\n' \"\$h\" \"\$l\"; done) 2>&1"
    else
        ./tools/scaleout/exabox/mpi-docker --image "$DOCKER_IMAGE" \
            --empty-entrypoint \
            --tag-host \
            --mpi-interface "$MPI_IF" \
            "${volume_args[@]}" \
            "${MPI_EXTRA_ARGS[@]}" \
            --host "$HOSTS" \
            --mca mpi_ft_enable 1 \
            ./build/tools/scaleout/tt-run-rank -- ./build/tools/scaleout/run_cluster_validation \
            "${descriptor_args[@]}" \
            --cross-host-port-down
    fi
}

run_cluster_validation() {
    local validation_output_path="$1"

    if [[ -n "$FACTORY_DESCRIPTOR_PATH" ]]; then
        local descriptor_args=(--factory-descriptor-path "$FACTORY_DESCRIPTOR_PATH")
    else
        local descriptor_args=(--cabling-descriptor-path "$CABLING_DESCRIPTOR_PATH" --deployment-descriptor-path "$DEPLOYMENT_DESCRIPTOR_PATH")
    fi

    local volume_args=()
    for vol in "${EXTRA_VOLUMES[@]}"; do
        volume_args+=(--volume "$vol")
    done

    if [[ $DOCKER_IMAGE == "none" ]]; then
        # Bare [host] tag on the rank (only the rank knows its hostname); tag_stream
        # adds the time. exec keeps the binary's exit code; tt-run-rank stops every rank when one fails.
        local bin_cmd
        bin_cmd=$(printf '%q ' ./build/tools/scaleout/run_cluster_validation \
            "${descriptor_args[@]}" \
            "${VALIDATION_EXTRA_ARGS[@]}" \
            --send-traffic \
            --num-iterations 10 \
            --output-path "$validation_output_path")
        mpirun --host "$HOSTS" --mca mpi_ft_enable 1 \
            --mca btl_tcp_if_include "$MPI_IF" \
            "${MPI_EXTRA_ARGS[@]}" \
            ./build/tools/scaleout/tt-run-rank -- bash -c "h=\$(hostname); exec $bin_cmd > >(while IFS= read -r l; do printf '[%s] %s\n' \"\$h\" \"\$l\"; done) 2>&1"
    else
        # --tag-host makes mpi-docker prefix each rank with [hostname]; tag_stream adds the time.
        ./tools/scaleout/exabox/mpi-docker --image "$DOCKER_IMAGE" \
            --empty-entrypoint \
            --tag-host \
            --mpi-interface "$MPI_IF" \
            "${volume_args[@]}" \
            "${MPI_EXTRA_ARGS[@]}" \
            --host "$HOSTS" \
            --mca mpi_ft_enable 1 \
            ./build/tools/scaleout/tt-run-rank -- ./build/tools/scaleout/run_cluster_validation \
            "${descriptor_args[@]}" \
            "${VALIDATION_EXTRA_ARGS[@]}" \
            --send-traffic \
            --num-iterations 10 \
            --output-path "$validation_output_path"
    fi
}

# Function to run reset on hosts and return hosts that failed reset
# Args: host_list (comma-separated), output_file, message_prefix
run_board_reset() {
    local host_list="$1"
    local output_file="$2"
    local msg_prefix="$3"

    # Each rank streams its host-tagged reset log to stderr and prints one
    # "RESET_RESULT|<host>|<exit_code>" line to stdout for the retry logic below.
    # tt-smi writes progress to the tty, so run under `script`; the tr/sed/awk
    # pipeline collapses its animated \r/spinner output and keeps colors.
    read -r -d '' RESET_CMD <<'RESET_CMD' || true
set -o pipefail
h=$(hostname)
script -qefc "tt-smi -glx_reset" /dev/null |
    tr -d '\000-\010\013\014\016-\032\034-\037' |
    sed -u 's/\r$//; s/.*\r//; s/\^@//g; /^\(\x1b\[[0-9;]*[a-zA-Z]\|[[:space:]]\)*$/d' |
    awk '{
        key = $0
        gsub(/\033\[[0-9;]*[a-zA-Z]/, "", key)    # ignore color codes when comparing
        sub(/[0-9]+[[:space:]]*$/, "", key)       # ignore trailing counter
        if (seen && key == prev) { buf = $0 }     # same template -> keep only the latest
        else { if (seen) print buf; buf = $0; prev = key; seen = 1 }
    }
    END { if (seen) print buf }' |
    while IFS= read -r line; do
        printf '[%s] %s\n' "$h" "$line"
    done >&2
ec=${PIPESTATUS[0]}
echo "RESET_RESULT|$h|$ec"
RESET_CMD
    mpirun --host "$host_list" \
        --mca btl_tcp_if_include "$MPI_IF" \
        "${MPI_EXTRA_ARGS[@]}" \
        bash -c "$RESET_CMD" > "$output_file"
    mpirun_exit_code=$?

   # Check if mpirun failed
    if [[ $mpirun_exit_code -ne 0 ]]; then
        echo "ERROR: mpirun failed with exit code $mpirun_exit_code" >&2
        rm -f "$output_file"
        return 1  # Signal mpirun infrastructure failure
    fi

    # Parse per-host results (RESET_RESULT|<host>|<exit_code>), collect failures
    local failed_hosts=()
    while IFS= read -r line; do
        if [[ $line =~ ^RESET_RESULT\|(.+)\|([0-9]+)$ ]]; then
            local hostname="${BASH_REMATCH[1]}"
            local exit_code="${BASH_REMATCH[2]}"
            if [[ $exit_code -eq 0 ]]; then
                echo "$hostname: ${msg_prefix}Reset completed successfully" >&2
            else
                echo "$hostname: ${msg_prefix}Reset failed | Exit code: $exit_code" >&2
                failed_hosts+=("$hostname")
            fi
        fi
    done < "$output_file"
    rm -f "$output_file"

    # Return comma-separated list of failed hosts (to stdout only)
    local IFS=','
    echo "${failed_hosts[*]}"
    return 0  # Success
}

# Reset every host, then retry any that failed the first glx_reset. Exit status is
# the last mpirun status (0 even if some hosts still failed after retry), matching
# the previous inline loop.
reset_cluster_hosts() {
    local output_file="$1"
    local retry_output_file="$2"
    local msg_prefix="$3"
    local failed_hosts_str
    failed_hosts_str=$(run_board_reset "$HOSTS" "$output_file" "$msg_prefix")
    local mpi_exit=$?
    if [[ $mpi_exit -ne 0 ]]; then
        return "$mpi_exit"
    fi
    if [[ -n "$failed_hosts_str" ]]; then
        echo ""
        echo "Retrying reset for failed hosts: $failed_hosts_str"
        run_board_reset "$failed_hosts_str" "$retry_output_file" "Retry: " > /dev/null
        return $?
    fi
    return 0
}


# Route all output through tag_stream. The per-iteration tee blocks below also
# pipe through tag_stream; those lines arrive here already tagged and pass through.
exec > >(tag_stream) 2>&1

echo "Using hosts: $HOSTS"
echo "Using docker image: $DOCKER_IMAGE"
if [[ -n "$FACTORY_DESCRIPTOR_PATH" ]]; then
    echo "Factory descriptor path: $FACTORY_DESCRIPTOR_PATH"
else
    echo "Cabling descriptor path: $CABLING_DESCRIPTOR_PATH"
    echo "Deployment descriptor path: $DEPLOYMENT_DESCRIPTOR_PATH"
fi
echo "MPI interface: $MPI_IF"
if [[ "${#MPI_EXTRA_ARGS[@]}" -gt 0 ]]; then
    echo "MPI extra args: ${MPI_EXTRA_ARGS[*]}"
fi
echo "Number of iterations: $ITERATIONS"
echo "Skip version check: $SKIP_VERSION_CHECK"
echo "Skip cross-host port down: $SKIP_CROSS_HOST_PORT_DOWN"
if [[ "$QSFP_MODULE_RESET" == true ]]; then
    echo "QSFP module reset: every retrain iteration, tool $QSFP_RESET_TOOL (tt-qsfp from tt-syseng-diag >= 0.2.0)"
else
    echo "QSFP module reset: off"
fi
echo "Output directory: $OUTPUT_DIR"
if [[ ${#VALIDATION_EXTRA_ARGS[@]} -gt 0 ]]; then
    echo "Extra validation args: ${VALIDATION_EXTRA_ARGS[*]}"
fi
echo ""

# Assert minimum tt-smi / KMD / firmware versions on every host before validation (see
# run_version_check_gate in utils/host_utils.sh). Host-level check, always via plain mpirun. A
# version below the minimum aborts; versions that can't be read only warn and continue.
if [[ "$SKIP_VERSION_CHECK" == false ]]; then
    if ! run_version_check_gate "$HOSTS" "$MPI_IF" "${MPI_EXTRA_ARGS[@]}"; then
        exit 1
    fi
fi

# With --qsfp-module-reset, name the hosts that can actually issue it (see
# run_qsfp_reset_preflight in utils/host_utils.sh). Informational: nothing here changes the run.
if [[ "$QSFP_MODULE_RESET" == true ]]; then
    run_qsfp_reset_preflight "$HOSTS" "$MPI_IF" "$QSFP_RESET_TOOL" "$([[ "$DOCKER_IMAGE" != "none" ]] && echo true || echo false)" "${MPI_EXTRA_ARGS[@]}"
fi

# Create output directory if it doesn't exist and resolve to an absolute path so
# that paths passed into Docker containers refer to the same location on the host.
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

# Ensure the output directory is bind-mounted into containers so per-iteration
# CSVs survive container exit and are visible to the host-side aggregation step.
EXTRA_VOLUMES+=("$OUTPUT_DIR")

# Main testing loop
for ((i=1; i<=ITERATIONS; i++)); do
    echo "Starting iteration $i of $ITERATIONS..."

    LOG_FILE="$OUTPUT_DIR/cluster_validation_iteration_${i}.log"

    {
        echo "=========================================="
        echo "Iteration: $i"
        echo "Timestamp: $(date)"
        echo "=========================================="
        echo ""

        PORT_DOWN_EXIT_CODE=0
        MPI_EXIT_CODE=0

        if [[ "$SKIP_CROSS_HOST_PORT_DOWN" == false ]]; then
            echo "Bringing down cross-host Ethernet ports before reset..."
            run_cross_host_port_down
            PORT_DOWN_EXIT_CODE=$?
            if [[ $PORT_DOWN_EXIT_CODE -eq 0 ]]; then
                echo "Cross-host Ethernet ports are down on all hosts."
            else
                echo "WARNING: cross-host port down FAILED (exit code $PORT_DOWN_EXIT_CODE); running cleanup reset then retrying port down."
                echo "Running tt-smi -glx_reset (cleanup after failed port down)..."
                reset_cluster_hosts \
                    "$OUTPUT_DIR/reset_cleanup_iter_${i}_$$" \
                    "$OUTPUT_DIR/reset_cleanup_retry_iter_${i}_$$" \
                    ""
                MPI_EXIT_CODE=$?
                if [[ $MPI_EXIT_CODE -ne 0 ]]; then
                    echo "Cleanup reset failed (exit code $MPI_EXIT_CODE); skipping port-down retry and validation."
                else
                    sleep 5
                    echo "Retrying cross-host Ethernet port down..."
                    run_cross_host_port_down
                    PORT_DOWN_EXIT_CODE=$?
                    if [[ $PORT_DOWN_EXIT_CODE -eq 0 ]]; then
                        echo "Cross-host Ethernet ports are down on all hosts."
                    else
                        echo "WARNING: retry cross-host port down FAILED (exit code $PORT_DOWN_EXIT_CODE); skipping validation."
                    fi
                fi
            fi
            echo ""
        else
            echo "Skipping cross-host Ethernet port down."
        fi

        # Post-port-down reset only after a successful (or skipped) port-down.
        if [[ $PORT_DOWN_EXIT_CODE -eq 0 && $MPI_EXIT_CODE -eq 0 ]]; then
            echo "Running tt-smi -glx_reset (this may take a few minutes)..."
            reset_cluster_hosts \
                "$OUTPUT_DIR/reset_output_iter_${i}_$$" \
                "$OUTPUT_DIR/reset_retry_output_iter_${i}_$$" \
                ""
            MPI_EXIT_CODE=$?
        fi

        # Only run validation if port-down and the following reset both succeeded.
        if [[ $MPI_EXIT_CODE -ne 0 ]]; then
            echo "Skipping validation because reset failed (exit code $MPI_EXIT_CODE)"
        elif [[ $PORT_DOWN_EXIT_CODE -ne 0 ]]; then
            echo "Skipping validation because port down failed (exit code $PORT_DOWN_EXIT_CODE)"
        else
            sleep 5

            echo ""
            echo "Running cluster validation..."
            run_cluster_validation "$OUTPUT_DIR/iteration_${i}"
            VALIDATION_EXIT_CODE=$?
            # Surface validation failures explicitly. Without this, a container
            # that dies before run_cluster_validation starts (e.g. a bad bind
            # mount -> docker exit 126) produces no output yet the loop still
            # prints "completed", masking the failure.
            if [[ $VALIDATION_EXIT_CODE -ne 0 ]]; then
                echo "ERROR: cluster validation FAILED (exit code $VALIDATION_EXIT_CODE)"
            fi
        fi

        echo "Iteration $i completed at $(date)"
        echo "=========================================="
    } 2>&1 | tag_stream | tee "$LOG_FILE"

    echo "Iteration $i logged to $LOG_FILE"
    echo ""
done

# ----------------------------------------------------------------------------
# End-of-run aggregation: produce a single CSV with one row per retrained link
# and the total number of retrains observed across the entire run. Per-iteration
# link_retrain_report.csv files are written by the C++ tool inside each iteration's
# output directory.
# ----------------------------------------------------------------------------
RETRAIN_SUMMARY="$OUTPUT_DIR/link_retrain_summary.csv"

retrain_csvs=()
while IFS= read -r -d '' csv; do
    retrain_csvs+=("$csv")
done < <(find "$OUTPUT_DIR" -name "link_retrain_report.csv" -print0 2>/dev/null | sort -zV)

echo "=========================================="
echo "LINK RETRAIN SUMMARY (across all iterations)"
echo "=========================================="

if [[ ${#retrain_csvs[@]} -eq 0 ]]; then
    echo "No link retraining events detected across $ITERATIONS iteration(s)."
    echo ""
    echo "All $ITERATIONS iterations completed!"
    exit 0
fi

echo "Iterations with retraining: ${#retrain_csvs[@]}"
echo ""

# Sum Retrain_Count per (Host,Tray,ASIC,Channel,Unique_ID) across all CSVs.
# Each per-iteration CSV has header: Host,Tray,ASIC,Channel,Unique_ID,Retrain_Count
{
    echo "Host,Tray,ASIC,Channel,Unique_ID,Total_Retrain_Count"
    awk -F, '
        FNR == 1 { next }                       # skip per-file header
        {
            key = $1 FS $2 FS $3 FS $4 FS $5
            counts[key] += $6
        }
        END {
            for (k in counts) print k FS counts[k]
        }
    ' "${retrain_csvs[@]}" | sort -t, -k1,1 -k2,2n -k3,3n -k4,4n
} > "$RETRAIN_SUMMARY"

if command -v column >/dev/null 2>&1; then
    column -t -s, "$RETRAIN_SUMMARY"
else
    cat "$RETRAIN_SUMMARY"
fi

# Total retrain events across all links (sum of the rightmost column).
TOTAL_RETRAIN_EVENTS=$(awk -F, 'NR > 1 { s += $6 } END { print s+0 }' "$RETRAIN_SUMMARY")
UNIQUE_LINKS=$(($(wc -l < "$RETRAIN_SUMMARY") - 1))

echo ""
echo "Unique links retrained: $UNIQUE_LINKS"
echo "Total retrain events: $TOTAL_RETRAIN_EVENTS"
echo "Full retrain summary written to: $RETRAIN_SUMMARY"
echo ""

echo "All $ITERATIONS iterations completed!"
