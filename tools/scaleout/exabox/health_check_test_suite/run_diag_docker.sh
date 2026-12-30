#!/bin/bash

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Run the Blackhole Galaxy health check (health_check_test_suite/run_diag.sh)
# inside the tt-metal upstream image, with every artifact landing on the host.

set -euo pipefail

# Same image the scheduled fleet run uses.
DEFAULT_IMAGE="ghcr.io/tenstorrent/tt-metal/exabox-tools:latest"

# The suite as it ships in the image. --entrypoint "" means nothing else sets
# the environment up, so run_diag.sh does it itself off its own location.
RUN_DIAG="/home/user/tt-metal/tools/scaleout/exabox/health_check_test_suite/run_diag.sh"

# tt-syseng-diag, for the QSFP phase. Same defaults as the Ansible role.
DEFAULT_DIAG_PKG_REPO="tenstorrent/tt-syseng-diag-packages"
DEFAULT_DIAG_PKG_VERSION="0.0.4"

# Where host files handed to the container (input snapshot, QSFP descriptor,
# triage checkout) are mounted read-only.
IN_DIR="/tmp/hc-inputs"

# The ETH FW release ELFs for the ERISC debug dump. Same default as
# diag/erisc_debug.py, so the directory is mounted at the path the suite reads.
DEFAULT_ERISC_ELF_DIR="/usr/local/share/exabox/eth-fw-elf"

IMAGE="${DEFAULT_IMAGE}"
TIER="daily"
OUTPUT_DIR=""
DIAG_PKG_REPO="${DEFAULT_DIAG_PKG_REPO}"
DIAG_PKG_VERSION="${DEFAULT_DIAG_PKG_VERSION}"
GH_TOKEN_VALUE="${GH_TOKEN:-}"
BMC_IP_VALUE="${BMC_IP:-}"
BMC_USER_VALUE="${BMC_USER:-}"
BMC_PASSWORD_VALUE="${BMC_PASSWORD:-}"
BMC_API_URL_VALUE="${TT_BMC_API_URL:-}"
BMC_API_TOKEN_VALUE="${TT_BMC_API_TOKEN:-}"
ERISC_ELF_DIR="${DEFAULT_ERISC_ELF_DIR}"
ERISC_ELF_DIR_GIVEN=false
SKIP_QSFP=false
SKIP_SYS_TRIAGE=false
NEED_LSPCI=true
TELEMETRY_RECORD=true

FORWARD=()
EXTRA_DOCKER=()

say()  { printf '[wrap] %s\n' "$*"; }
warn() { printf '[wrap] WARNING: %s\n' "$*" >&2; }
die()  { printf '[wrap] ERROR: %s\n' "$*" >&2; exit 1; }

show_help() {
    cat <<EOF
Usage: $(basename "$0") [options] [-- <extra run_diag.sh args>]

Runs health_check_test_suite/run_diag.sh inside the tt-metal upstream image and
keeps the JSON report, the per-step logs and the console transcript on the host.

Every option has a default, so a bare \`$(basename "$0")\` runs the daily tier
into ./test_output_<date>-<time>/.

Wrapper options:
  -t, --tier {flash|daily|weekly|full|install|pre_bmc_reboot|post_bmc_reboot}
                         Tier to run (default: ${TIER}). Also accepted
                         positionally, like run_diag.sh itself. The old
                         names light, medium, deploy and pre_reboot are
                         still accepted and passed on as given.
  -o, --output-dir PATH  Host directory for the report, the per-step logs and
                         the console transcript. Created if absent and chmod
                         0777 so the image user can write to it.
                         (default: ./test_output_<date>-<time>)
  -i, --image IMAGE      Container image (default: exabox-tools:latest; see
                         DEFAULT_IMAGE at the top of this script). :latest is
                         re-checked against the registry on every run;
                         --docker-arg --pull=never skips that.
      --docker-arg ARG   Extra argument for \`docker run\`, repeatable. Use for
                         one-offs such as --docker-arg --shm-size=4g
      --erisc-elf-dir PATH
                         Host directory of ETH FW release ELFs
                         (eth_init-vX.Y.Z.elf) for the ERISC debug dump, mounted
                         read-only at the same path (default:
                         ${DEFAULT_ERISC_ELF_DIR}). A chip whose ELF is not there
                         is not inspected, and the report names the ELF it needs.
  -h, --help             This text

Syseng package (tt-bh-glx-cluster-debug and sys-triage, needed by the QSFP and
sys-triage phases):
      --gh-token TOKEN   GitHub token with read access to the private release.
                         Forwarded to the container as GH_TOKEN via a 0600
                         --env-file, so it never appears in the process list.
                         Defaults to \$GH_TOKEN when that is set. Without a
                         token the package is not installed and the QSFP and
                         sys-triage phases report SKIP; every other check
                         still runs.
      --diag-pkg-repo REPO
                         Release repo (default: ${DEFAULT_DIAG_PKG_REPO})
      --diag-pkg-version TAG
                         Release tag (default: ${DEFAULT_DIAG_PKG_VERSION});
                         empty string skips the install

BMC credentials (needed by the sys-triage phase, which runs on flash, full,
pre_bmc_reboot and post_bmc_reboot only and reports SKIP without all three).
Forwarded to the container as BMC_IP / BMC_USER / BMC_PASSWORD via the same
0600 --env-file as the token, never on a command line:
      --bmc-ip IP        BMC address (default: \$BMC_IP)
      --bmc-user USER    BMC user (default: \$BMC_USER)
      --bmc-password PASS
                         BMC password (default: \$BMC_PASSWORD, which is
                         preferred: a flag value is visible in this script's
                         own process list)

BMC API (read by the QSFP phase's collector, which without it reads the FRU with
ipmitool and collects no QSFP cages). Forwarded to the container as
TT_BMC_API_URL / TT_BMC_API_TOKEN via the same 0600 --env-file, on every tier:
      --bmc-api-url URL  BMC API address (default: \$TT_BMC_API_URL)
      --bmc-api-token TOKEN
                         BMC API token (default: \$TT_BMC_API_TOKEN, which is
                         preferred, for the same reason as the password)

Forwarded to run_diag.sh (see its --help, and diag_runner.py --help, for detail):
      --dry-run              Print intended subprocess calls without executing
                             destructive steps
      --skip-reset           Skip every reset, and so the retest (the links sweep
                             runs without its glx_reset)
      --skip-tests           Skip the tests (gtests, pytests, DIDT runner and the
                             galaxy load) and the retest
      --gddr-mbytes N        MB tested per GDDR controller by the GDDR tests
                             (DRAM_TEST_MBYTES; default: the test's own 32 MB)
      --boots N              Boots every retest test runs on, counting the first
                             run (install: 5); 1 runs each test once
      --eth-expected-links N Ethernet links each chip must have up in the ETH
                             tests (install: 10); 0 does not count them
      --mgd PATH             Mesh graph descriptor for every test and the DIDT
                             runner: a path in the image, relative to its tt-metal
      --skip-triage          Skip the post-test reset and the triage phase
      --triage-gating        Let triage FAILs gate the run (default: held at WARN)
      --triage-dir PATH      Host triage scripts dir; mounted read-only
      --skip-eth-status      Skip the ETH status read (flash, full)
      --skip-qsfp-tests      Skip the QSFP tests
      --qsfp-gating          Report QSFP findings at their real severity and let
                             them gate the run
      --qsfp-descriptor PATH Host factory_system_descriptor.textproto; mounted
                             read-only
      --qsfp-tool-path PATH  In-container path to the tt-bh-glx-cluster-debug
                             binary
      --skip-sys-triage      Skip the sys-triage bundle
      --sys-triage-path PATH In-container path to the sys-triage binary
      --skip-erisc-debug     Skip the ERISC debug dump
      --input-snapshot PATH  Host tt-smi snapshot JSON; mounted read-only
      --tt-smi-path PATH     In-container tt-smi binary or repo path
      --snapshot-out PATH    In-container path for the raw tt-smi snapshot
                             (default: <output-dir>/diag_snapshot.json)
      --no-telemetry-record  Do not record tt-telemetry into
                             <output-dir>/telemetry/
      --telemetry-source NAME=HOST:PORT
                             A collector to record in place of the deployed one;
                             repeatable
      --telemetry-lease MS   Collection interval leased for the run (default:
                             100; 0 records at the collector's own interval)

  Anything after \`--\` is passed to run_diag.sh untouched: the galaxy load's
  stage config, for one (\`weekly -- --stage-config FILE\`, FILE and its
  galaxy_dir in-container paths: nothing after \`--\` is mounted).

  --output is not forwardable: it is the bind mount this script manages. Note
  that it also wants a *file* path, not a directory — \`--output output/\` is
  what produced "IsADirectoryError: Is a directory" on a manual run.

Host requirements checked before starting:
  /dev/tenstorrent (required), /dev/ipmi0, /dev/hugepages, /dev/hugepages-1G,
  /etc/udev/rules.d, /lib/modules, /sys/kernel/debug, on full, pre_bmc_reboot
  and post_bmc_reboot /var/log/journal, /run/log/journal, /etc/machine-id, and
  while recording telemetry /dev/shm. A missing
  optional path is reported with what it costs rather than failing the
  container outright.

Examples:
  # Daily tier into a timestamped directory
  $(basename "$0")

  # Quick ETH link health: two triage reads 30 s apart, no resets, no tests
  $(basename "$0") flash

  # Weekly tier with the QSFP phase, results in a named directory
  $(basename "$0") weekly --output-dir /data/hc-run-1 --gh-token "\$GH_TOKEN"

  # Snapshot smoke: no resets, tests, triage or QSFP; the end fabric open still runs
  $(basename "$0") daily --skip-reset --skip-tests --skip-triage --skip-qsfp-tests
EOF
}

# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────

# Host paths that have to be reachable from inside the container. Collected
# during parsing and turned into read-only mounts once, below, so the flag stays
# a host path for the caller and an in-container path for the suite.
HOST_INPUT_SNAPSHOT=""
HOST_QSFP_DESCRIPTOR=""
HOST_TRIAGE_DIR=""

require_value() {
    [[ -n ${2:-} ]] || die "$1 needs a value"
}

while (( $# )); do
    case "$1" in
        -h|--help) show_help; exit 0 ;;

        # Old names are passed on as given, not translated: this script is
        # fetched on its own and may drive an image that predates the rename.
        flash|daily|weekly|full|install|pre_bmc_reboot|post_bmc_reboot|light|medium|deploy|pre_reboot) TIER="$1"; shift ;;
        -t|--tier)
            require_value "$1" "${2:-}"
            case "$2" in
                flash|daily|weekly|full|install|pre_bmc_reboot|post_bmc_reboot|light|medium|deploy|pre_reboot) ;;
                *) die "unknown tier '$2'. Expected: flash, daily, weekly, full, install, pre_bmc_reboot, post_bmc_reboot" ;;
            esac
            TIER="$2"; shift 2 ;;

        -o|--output-dir)   require_value "$1" "${2:-}"; OUTPUT_DIR="$2"; shift 2 ;;
        -i|--image)        require_value "$1" "${2:-}"; IMAGE="$2"; shift 2 ;;
        --docker-arg)      require_value "$1" "${2:-}"; EXTRA_DOCKER+=("$2"); shift 2 ;;
        --erisc-elf-dir)   require_value "$1" "${2:-}"; ERISC_ELF_DIR="$2"; ERISC_ELF_DIR_GIVEN=true; shift 2 ;;

        --gh-token)          require_value "$1" "${2:-}"; GH_TOKEN_VALUE="$2"; shift 2 ;;
        --diag-pkg-repo)     require_value "$1" "${2:-}"; DIAG_PKG_REPO="$2"; shift 2 ;;
        --diag-pkg-version)  DIAG_PKG_VERSION="${2:-}"; shift 2 ;;

        --bmc-ip)        require_value "$1" "${2:-}"; BMC_IP_VALUE="$2"; shift 2 ;;
        --bmc-user)      require_value "$1" "${2:-}"; BMC_USER_VALUE="$2"; shift 2 ;;
        --bmc-password)  require_value "$1" "${2:-}"; BMC_PASSWORD_VALUE="$2"; shift 2 ;;
        --bmc-api-url)   require_value "$1" "${2:-}"; BMC_API_URL_VALUE="$2"; shift 2 ;;
        --bmc-api-token) require_value "$1" "${2:-}"; BMC_API_TOKEN_VALUE="$2"; shift 2 ;;

        # Forwarded, no value.
        --dry-run)
            # A dry run executes nothing, so the lspci gate below would be
            # gatekeeping a count the suite never takes.
            NEED_LSPCI=false; FORWARD+=("$1"); shift ;;
        --skip-reset)
            NEED_LSPCI=false; FORWARD+=("$1"); shift ;;
        --skip-qsfp-tests)
            SKIP_QSFP=true; FORWARD+=("$1"); shift ;;
        --skip-sys-triage)
            SKIP_SYS_TRIAGE=true; FORWARD+=("$1"); shift ;;
        --skip-tests|--skip-triage|--triage-gating|--skip-eth-status|--qsfp-gating|--skip-erisc-debug)
            FORWARD+=("$1"); shift ;;
        --no-telemetry-record)
            TELEMETRY_RECORD=false; FORWARD+=("$1"); shift ;;

        # Forwarded, in-container value.
        --tt-smi-path|--qsfp-tool-path|--sys-triage-path|--snapshot-out|--mgd)
            require_value "$1" "${2:-}"; FORWARD+=("$1" "$2"); shift 2 ;;

        # Forwarded, plain value.
        --gddr-mbytes|--boots|--eth-expected-links|--telemetry-source|--telemetry-lease)
            require_value "$1" "${2:-}"; FORWARD+=("$1" "$2"); shift 2 ;;

        # Forwarded, host value that needs mounting.
        --input-snapshot)   require_value "$1" "${2:-}"; HOST_INPUT_SNAPSHOT="$2"; shift 2 ;;
        --qsfp-descriptor)  require_value "$1" "${2:-}"; HOST_QSFP_DESCRIPTOR="$2"; shift 2 ;;
        --triage-dir)       require_value "$1" "${2:-}"; HOST_TRIAGE_DIR="$2"; shift 2 ;;

        --output|--output=*)
            die "--output is managed by this script: it is the host directory bind-mounted
       into the container. Use --output-dir instead. (It also takes a file path,
       not a directory — 'run_diag.sh --output output/' is what raises
       IsADirectoryError.)" ;;

        --) shift; FORWARD+=("$@"); break ;;
        *)  die "unknown option '$1'. Try --help" ;;
    esac
done

# The sys-triage phase runs on flash, full, pre_bmc_reboot (old name
# pre_reboot) and post_bmc_reboot only. Every other tier gets exactly the
# container it got before the phase existed: no extra mounts or packages.
WANT_SYS_TRIAGE=false
case "${TIER}" in
    flash|full|pre_bmc_reboot|pre_reboot|post_bmc_reboot) ${SKIP_SYS_TRIAGE} || WANT_SYS_TRIAGE=true ;;
esac

# flash and install run no QSFP tests, so they need neither the stub nor the
# BMC API credentials the QSFP collector reads, and the syseng package only
# for sys-triage.
WANT_QSFP=false
case "${TIER}" in
    flash|install) ;;
    *) ${SKIP_QSFP} || WANT_QSFP=true ;;
esac

# ─────────────────────────────────────────────────────────────────────────────
# Output directory. Bind-mounted at the same path inside the container so the
# log_file entries in diag_report.json read as valid host paths.
# ─────────────────────────────────────────────────────────────────────────────

[[ -n ${OUTPUT_DIR} ]] || OUTPUT_DIR="test_output_$(date +%Y%m%d-%H%M%S)"
mkdir -p "${OUTPUT_DIR}" || die "cannot create ${OUTPUT_DIR}"
OUTPUT_DIR="$( cd "${OUTPUT_DIR}" && pwd )"
# The image runs as its own non-root user, whose uid is not the caller's, so the
# mount has to be writable by anyone for the suite to write its report into it.
chmod 0777 "${OUTPUT_DIR}" 2>/dev/null \
    || warn "could not chmod 0777 ${OUTPUT_DIR}; the container may not be able to write there"

# Mirror everything from here on into the run directory. Teed rather than copied
# at exit, so a killed run still keeps its transcript.
exec > >(tee -a "${OUTPUT_DIR}/console.log") 2>&1

# ─────────────────────────────────────────────────────────────────────────────
# Devices and volumes
# ─────────────────────────────────────────────────────────────────────────────

DOCKER_ARGS=(
    --rm
    --entrypoint ""
    --network host
    --cap-add SYSLOG
)

# docker run only pulls missing images, so a cached :latest would never be refreshed.
IMAGE_NAME="${IMAGE##*/}"
if [[ "${IMAGE_NAME}" != *@* && ( "${IMAGE_NAME}" != *:* || "${IMAGE_NAME}" == *:latest ) ]]; then
    DOCKER_ARGS+=(--pull always)
fi

add_device() {
    local path=$1 perms=$2 required=$3 why=$4
    if [[ -e ${path} ]]; then
        DOCKER_ARGS+=(--device "${path}:${path}:${perms}")
    elif [[ ${required} == required ]]; then
        die "${path} is not present on this host. ${why}"
    else
        warn "${path} is not present on this host; ${why}"
    fi
}

add_volume() {
    local path=$1 opts=$2 why=$3
    if [[ -e ${path} ]]; then
        DOCKER_ARGS+=(-v "${path}:${path}${opts:+:${opts}}")
    else
        warn "${path} is not present on this host; ${why}"
    fi
}

# Bind mount for caller-supplied paths. `-v src:dst` splits on colons, so a
# timestamped directory such as .../2026-09-29T09:32:28Z is rejected with "too
# many colons"; --mount splits on commas instead, so those are refused here.
bind_mount() {
    local src=$1 dst=$2 ro=${3:-}
    [[ ${src} != *,* && ${dst} != *,* ]] \
        || die "path contains a comma, which docker --mount cannot take: ${src}"
    DOCKER_ARGS+=(--mount "type=bind,source=${src},target=${dst}${ro:+,readonly}")
}

add_device /dev/tenstorrent rwm required \
    "Without the chips there is nothing to check — is tt-kmd loaded?"
# tt-smi -glx_reset drives the reset over IPMI (`ipmitool raw 0x30 0x8b ...`),
# and the snapshot phase reads the chassis FRU the same way.
add_device /dev/ipmi0 rw optional \
    "tt-smi -glx_reset and the host_fru_info check both go through ipmitool and will fail"
add_volume /dev/hugepages "" \
    "tt-metal allocates from hugepages; the gtest phase will fail to bring devices up"
add_volume /dev/hugepages-1G "" \
    "1G hugepages are unavailable; only a concern if this host is configured for them"
add_volume /etc/udev/rules.d ro \
    "the tt-kmd udev rules are not visible to the container"
add_volume /lib/modules ro \
    "tt-kmd module metadata is not visible; triage cannot report the driver version"
add_volume /sys/kernel/debug ro \
    "debugfs is unavailable; the triage device mappings section will be empty"
# UMD's chip locks live in /dev/shm: with a private copy, the host's collector
# cannot see the suite holding a chip.
if ${TELEMETRY_RECORD}; then
    add_volume /dev/shm "" \
        "the collector on this host cannot see the suite holding a chip"
fi
# sys-triage records the kernel log twice: dmesg, which reaches the host ring
# buffer through --cap-add SYSLOG, and journalctl -k, which reads the host
# journal files and needs the host machine-id to find them. A host keeps them
# under one of the two journal paths: /var/log when persistent, /run when not.
if ${WANT_SYS_TRIAGE}; then
    add_volume /var/log/journal ro \
        "no persistent host journal; sys-triage's journalctl -k section reads /run/log/journal only"
    add_volume /run/log/journal ro \
        "no volatile host journal; sys-triage's journalctl -k section reads /var/log/journal only"
    add_volume /etc/machine-id ro \
        "the host machine-id is not visible; sys-triage's journalctl -k section will be empty"
fi

bind_mount "${OUTPUT_DIR}" "${OUTPUT_DIR}"

# ─────────────────────────────────────────────────────────────────────────────
# Staged temporary files: the virt stub and the secrets env-file. Both cleaned
# up on exit; neither may outlive the run.
# ─────────────────────────────────────────────────────────────────────────────

VIRT_STUB=""
SECRETS_ENV_FILE=""

cleanup() {
    [[ -z ${VIRT_STUB} ]]        || rm -f "${VIRT_STUB}"
    [[ -z ${SECRETS_ENV_FILE} ]] || rm -f "${SECRETS_ENV_FILE}"
}
trap cleanup EXIT

# systemd-detect-virt stub. Best-effort, like the rest of the optional setup: a
# host that cannot stage it still runs every check that needs no ASIC location.
# Both lookup paths are covered — PATH and absolute.
if ${WANT_QSFP}; then
    if VIRT_STUB="$(mktemp 2>/dev/null)" \
       && printf '#!/bin/sh\nexit 1\n' > "${VIRT_STUB}" \
       && chmod 0755 "${VIRT_STUB}"; then
        DOCKER_ARGS+=(
            -v "${VIRT_STUB}:/usr/local/bin/systemd-detect-virt:ro"
            -v "${VIRT_STUB}:/usr/bin/systemd-detect-virt:ro"
        )
    else
        VIRT_STUB=""
        warn "could not stage the systemd-detect-virt stub; QSFP checks that read an" \
             "ASIC location will see a virtualised environment and decline to"
    fi
fi

# The token and the BMC credentials go in via --env-file rather than -e so they
# stay out of the process list, matching the fleet launcher. docker reads each
# line verbatim up to the newline, so a value cannot carry one.
SECRETS=()
[[ -z ${GH_TOKEN_VALUE} ]] || SECRETS+=("GH_TOKEN=${GH_TOKEN_VALUE}")
if ${WANT_SYS_TRIAGE}; then
    [[ -z ${BMC_IP_VALUE} ]]       || SECRETS+=("BMC_IP=${BMC_IP_VALUE}")
    [[ -z ${BMC_USER_VALUE} ]]     || SECRETS+=("BMC_USER=${BMC_USER_VALUE}")
    [[ -z ${BMC_PASSWORD_VALUE} ]] || SECRETS+=("BMC_PASSWORD=${BMC_PASSWORD_VALUE}")
fi
[[ -z ${BMC_API_URL_VALUE} ]]   || SECRETS+=("TT_BMC_API_URL=${BMC_API_URL_VALUE}")
[[ -z ${BMC_API_TOKEN_VALUE} ]] || SECRETS+=("TT_BMC_API_TOKEN=${BMC_API_TOKEN_VALUE}")
if (( ${#SECRETS[@]} )); then
    for entry in "${SECRETS[@]}"; do
        [[ ${entry} != *$'\n'* ]] || die "${entry%%=*} contains a newline, which docker --env-file cannot carry"
    done
    SECRETS_ENV_FILE="$(mktemp)"
    chmod 600 "${SECRETS_ENV_FILE}"
    printf '%s\n' "${SECRETS[@]}" > "${SECRETS_ENV_FILE}"
    DOCKER_ARGS+=(--env-file "${SECRETS_ENV_FILE}")
fi

# ─────────────────────────────────────────────────────────────────────────────
# Host inputs
# ─────────────────────────────────────────────────────────────────────────────

# Mount a host path read-only under IN_DIR and report its in-container path in
# MOUNTED_PATH, so a caller can hand the suite a host path and have it resolve.
# The answer comes back in a variable rather than on stdout because a command
# substitution would run this in a subshell, where the mount it appends to
# DOCKER_ARGS — and any die() — would be discarded with that subshell.
MOUNTED_PATH=""
mount_input() {
    local host=$1 name=$2 kind=$3
    [[ -e ${host} ]] || die "${host} does not exist"
    if [[ ${kind} == dir ]]; then
        [[ -d ${host} ]] || die "${host} is not a directory"
    else
        [[ -f ${host} ]] || die "${host} is not a file"
    fi
    local abs
    abs="$( cd "$( dirname "${host}" )" && printf '%s/%s' "$(pwd)" "$(basename "${host}")" )"
    bind_mount "${abs}" "${IN_DIR}/${name}" ro
    MOUNTED_PATH="${IN_DIR}/${name}"
}

if [[ -n ${HOST_INPUT_SNAPSHOT} ]]; then
    mount_input "${HOST_INPUT_SNAPSHOT}" snapshot.json file
    FORWARD+=(--input-snapshot "${MOUNTED_PATH}")
fi
if [[ -n ${HOST_QSFP_DESCRIPTOR} ]]; then
    mount_input "${HOST_QSFP_DESCRIPTOR}" factory_system_descriptor.textproto file
    FORWARD+=(--qsfp-descriptor "${MOUNTED_PATH}")
fi
if [[ -n ${HOST_TRIAGE_DIR} ]]; then
    mount_input "${HOST_TRIAGE_DIR}" triage dir
    FORWARD+=(--triage-dir "${MOUNTED_PATH}")
fi

# The ERISC debug dump's ELFs, at their host path. Without them the dump still
# names the ELF each chip needs.
if [[ -d ${ERISC_ELF_DIR} ]]; then
    ERISC_ELF_DIR="$( cd "${ERISC_ELF_DIR}" && pwd )"
    bind_mount "${ERISC_ELF_DIR}" "${ERISC_ELF_DIR}" ro
    if ${ERISC_ELF_DIR_GIVEN}; then
        FORWARD+=(--erisc-elf-dir "${ERISC_ELF_DIR}")
    fi
elif ${ERISC_ELF_DIR_GIVEN}; then
    die "--erisc-elf-dir ${ERISC_ELF_DIR} is not a directory"
else
    warn "${ERISC_ELF_DIR} is not present on this host; the ERISC debug dump will name the ELFs it needs"
fi

# ─────────────────────────────────────────────────────────────────────────────
# Container payload
# ─────────────────────────────────────────────────────────────────────────────

DOCKER_ARGS+=(
    -e "HC_TIER=${TIER}"
    -e "HC_OUTPUT_DIR=${OUTPUT_DIR}"
    -e "HC_RUN_DIAG=${RUN_DIAG}"
    -e "HC_DIAG_PKG_REPO=${DIAG_PKG_REPO}"
    -e "HC_DIAG_PKG_VERSION=${DIAG_PKG_VERSION}"
    -e "HC_NEED_LSPCI=${NEED_LSPCI}"
    -e "HC_SKIP_QSFP=$(${WANT_QSFP} && echo false || echo true)"
    -e "HC_WANT_SYS_TRIAGE=${WANT_SYS_TRIAGE}"
    -e "HC_TELEMETRY_RECORD=${TELEMETRY_RECORD}"
    -e "HC_VIRT_STUB=$([[ -n ${VIRT_STUB} ]] && echo true || echo false)"
    -e "HC_HOST_UID=$(id -u)"
    -e "HC_HOST_GID=$(id -g)"
)

CONTAINER_SCRIPT='
set -o pipefail

_say()  { printf "[wrap] %s\n" "$*"; }
_warn() { printf "[wrap] WARNING: %s\n" "$*" >&2; }

# The upstream image ships neither pciutils nor, on some tags, ipmitool, and the
# diag suite shells out to both.
_need=""
command -v lspci    >/dev/null 2>&1 || _need="${_need} pciutils"
command -v ipmitool >/dev/null 2>&1 || _need="${_need} ipmitool"
_apt_updated=false
_apt_update() { ${_apt_updated} || { sudo apt-get update -qq && _apt_updated=true; }; }
if [ -n "${_need}" ]; then
    _say "installing:${_need}"
    if ! { _apt_update \
        && sudo apt-get install -y -qq --no-install-recommends ${_need}; }; then
        _warn "apt-get failed; continuing with whatever is already present"
    fi
fi

# What sys-triage shells out to beyond the above, on the tiers that run it
# only. Each is installed after the packages above and on its own, so that a
# failure here costs one section of the bundle and nothing else:
#   kmod (modinfo, lsmod)  the driver row of its FW table, where a missing
#                          binary costs the whole table rather than the row
#   curl                   its Redfish version reads
#   systemd (journalctl)   its journalctl -k section; dmesg still records the
#                          recent kernel log without it
# The diversion keeps dpkg off /usr/bin/systemd-detect-virt, where the wrapper
# has mounted a read-only stub that dpkg would fail to replace.
if [ "${HC_WANT_SYS_TRIAGE}" = "true" ]; then
    _st_need=""
    command -v modinfo >/dev/null 2>&1 || _st_need="${_st_need} kmod"
    command -v curl    >/dev/null 2>&1 || _st_need="${_st_need} curl"
    if [ -n "${_st_need}" ]; then
        _say "installing for sys-triage:${_st_need}"
        { _apt_update && sudo apt-get install -y -qq --no-install-recommends ${_st_need}; } \
            || _warn "could not install${_st_need}; the sys-triage bundle will lack the sections that need them"
    fi
    if ! command -v journalctl >/dev/null 2>&1; then
        _say "installing for sys-triage: systemd (for journalctl)"
        if ! { { [ "${HC_VIRT_STUB}" != "true" ] \
                 || sudo dpkg-divert --quiet --local --no-rename \
                      --divert /usr/bin/systemd-detect-virt.distrib \
                      --add /usr/bin/systemd-detect-virt; } \
               && _apt_update \
               && sudo apt-get install -y -qq --no-install-recommends systemd; }; then
            _warn "could not install systemd; the sys-triage journalctl -k section will be empty"
        fi
    fi
fi

# The reset phase counts chips with a shell pipeline:
#     lspci -d 1e52: | wc -l
# A missing lspci does not fail that pipeline. wc reports 0 and the exit status
# is wc-s, so the suite reads a real "0 chips enumerated" where it should read
# 32, marks every reset FAIL with post_pcie=0, and stops the reset loop on a
# perfectly healthy machine. Better to refuse than to hand back that report.
if ! command -v lspci >/dev/null 2>&1; then
    if [ "${HC_NEED_LSPCI}" = "true" ]; then
        _warn "lspci is still missing after the install attempt"
        {
            echo "ERROR: the reset phase counts Tenstorrent chips with"
            echo "         lspci -d 1e52: | wc -l"
            echo "       which prints 0 and exits 0 when lspci is absent. Every reset would"
            echo "       be recorded as post_pcie=0 and FAIL, and the reset loop would stop,"
            echo "       on a healthy system. Refusing to produce that report."
            echo "       Fix by giving the container network access so pciutils installs,"
            echo "       baking pciutils into the image, or rerunning with --skip-reset."
        } >&2
        exit 1
    fi
    _warn "lspci is missing, but this run takes no post-reset chip count"
fi
command -v ipmitool >/dev/null 2>&1 \
    || _warn "ipmitool is missing: tt-smi -glx_reset and the host_fru_info check need it"

# tt-syseng-diag ships tt-bh-glx-cluster-debug and sys-triage, which the QSFP
# and sys-triage phases need. It is a private release asset, so it cannot be
# baked into the upstream image and is fetched per run with a token.
#
# Nothing here is fatal. A run without a token performs every other check rather
# than refusing to start, and a download, checksum or dpkg failure costs the
# QSFP and sys-triage phases alone, which then report SKIP. Each outcome says so
# explicitly: this is the only place the package could have gone missing, and
# the suite reports its absence only as a phase that did not run.
if [ "${HC_SKIP_QSFP}" = "true" ] && [ "${HC_WANT_SYS_TRIAGE}" != "true" ]; then
    _say "syseng package: neither the QSFP nor the sys-triage phase will run; not installing tt-syseng-diag"
elif [ -z "${HC_DIAG_PKG_VERSION}" ]; then
    _say "syseng package: no version configured; skipping the install"
elif [ -z "${GH_TOKEN:-}" ]; then
    _say "syseng package: no GitHub token supplied, so the private release cannot be"
    _say "syseng package: fetched. The QSFP and sys-triage phases will report SKIP;"
    _say "syseng package: pass --gh-token to enable them. Every other check is unaffected."
elif ! command -v gh >/dev/null 2>&1; then
    _warn "syseng package: gh is not present in this image, so ${HC_DIAG_PKG_REPO}" \
          "${HC_DIAG_PKG_VERSION} cannot be downloaded; skipping the install"
elif ! _pkg_dir="$(mktemp -d 2>/dev/null)"; then
    _warn "syseng package: could not create a download directory; skipping the install"
else
    if (
        cd "${_pkg_dir}" \
        && gh release download "${HC_DIAG_PKG_VERSION}" -R "${HC_DIAG_PKG_REPO}" \
             -p "*.deb" -p "*.sha256" \
        && sha256sum -c tt-syseng-diag_*.deb.sha256 \
        && sudo dpkg -i tt-syseng-diag_*.deb
    ); then
        _say "syseng package: tt-syseng-diag ${HC_DIAG_PKG_VERSION} installed from" \
             "${HC_DIAG_PKG_REPO} (checksum verified)"
    else
        _warn "syseng package: could not install tt-syseng-diag ${HC_DIAG_PKG_VERSION}" \
              "from ${HC_DIAG_PKG_REPO} — see the download, sha256sum and dpkg output" \
              "above. The run continues; the QSFP and sys-triage phases will report SKIP."
    fi
    rm -rf "${_pkg_dir}"
fi

[ -f "${HC_RUN_DIAG}" ] || {
    echo "ERROR: ${HC_RUN_DIAG} is not present in this image." >&2
    exit 1
}

# The suite is the copy baked into the image, which can predate the sys-triage
# phase. Its argument parser would reject the phase flags and take the whole
# run down with them, so against such a copy they are dropped and the phase is
# simply absent from the report.
if ! grep -q -e "--skip-sys-triage" "$(dirname "${HC_RUN_DIAG}")/diag_runner.py" 2>/dev/null; then
    _kept=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --skip-sys-triage) shift ;;
            --sys-triage-path) shift; [ $# -eq 0 ] || shift ;;
            *) _kept+=("$1"); shift ;;
        esac
    done
    set -- "${_kept[@]}"
    [ "${HC_WANT_SYS_TRIAGE}" != "true" ] \
        || _warn "the suite in this image predates the sys-triage phase; it will not run"
fi
# The same for telemetry recording.
if ! grep -q -e "--no-telemetry-record" "$(dirname "${HC_RUN_DIAG}")/diag_runner.py" 2>/dev/null; then
    _kept=()
    while [ $# -gt 0 ]; do
        case "$1" in
            --no-telemetry-record) shift ;;
            --telemetry-source|--telemetry-lease) shift; [ $# -eq 0 ] || shift ;;
            *) _kept+=("$1"); shift ;;
        esac
    done
    set -- "${_kept[@]}"
    [ "${HC_TELEMETRY_RECORD}" != "true" ] \
        || _warn "the suite in this image predates telemetry recording; nothing will be recorded"
fi

# Everything the suite writes is owned by the image user (uid 1001) or, for the
# steps that run under sudo, by root. Hand the output back to whoever launched
# the wrapper, on every exit path, so the results can be moved and deleted
# without sudo on the host.
_give_back_output() {
    sudo -n chown -R "${HC_HOST_UID}:${HC_HOST_GID}" "${HC_OUTPUT_DIR}" \
        || _warn "could not chown ${HC_OUTPUT_DIR} to ${HC_HOST_UID}:${HC_HOST_GID};" \
                 "some results stay owned by the container user or root"
}
trap _give_back_output EXIT
trap "exit 130" INT
trap "exit 143" TERM

# --output takes a file path, not a directory. --snapshot-out is placed in the
# mount too, so the raw tt-smi snapshot survives the container; both come before
# the forwarded arguments so an explicit --snapshot-out still wins. Not exec-ed,
# so the EXIT trap above still runs once the suite finishes.
_say "starting the health check"
bash "${HC_RUN_DIAG}" "${HC_TIER}" \
    --output "${HC_OUTPUT_DIR}/diag_report.json" \
    --snapshot-out "${HC_OUTPUT_DIR}/diag_snapshot.json" \
    "$@"
'

# ─────────────────────────────────────────────────────────────────────────────
# Go
# ─────────────────────────────────────────────────────────────────────────────

command -v docker >/dev/null 2>&1 || die "docker is not on PATH"

say "tier:       ${TIER}"
say "image:      ${IMAGE}"
say "output dir: ${OUTPUT_DIR}"
if ${WANT_SYS_TRIAGE}; then
    if [[ -n ${BMC_IP_VALUE} && -n ${BMC_USER_VALUE} && -n ${BMC_PASSWORD_VALUE} ]]; then
        say "bmc:        ${BMC_USER_VALUE}@${BMC_IP_VALUE}"
    else
        say "bmc:        (incomplete — the sys-triage phase will report SKIP; see --bmc-*)"
    fi
fi
if [[ -n ${BMC_API_URL_VALUE} && -n ${BMC_API_TOKEN_VALUE} ]]; then
    say "bmc api:    ${BMC_API_URL_VALUE} (token set)"
elif ${WANT_QSFP}; then
    say "bmc api:    (incomplete — the QSFP collector will not read the cages; see --bmc-api-*)"
fi
if ${TELEMETRY_RECORD}; then
    say "telemetry:  recording into ${OUTPUT_DIR}/telemetry/ (--no-telemetry-record to skip)"
fi
say "forwarded:  ${FORWARD[*]:-(none)}"
say ""

rc=0
docker run \
    "${DOCKER_ARGS[@]}" \
    ${EXTRA_DOCKER[@]+"${EXTRA_DOCKER[@]}"} \
    "${IMAGE}" \
    bash -c "${CONTAINER_SCRIPT}" _ ${FORWARD[@]+"${FORWARD[@]}"} || rc=$?

# The suite exits 1 on FAIL and 0 on PASS/WARN; that status is propagated
# unchanged, so a caller can gate on it.
say ""
say "health check exit code: ${rc}"
say "results on this host:"
if [[ -f ${OUTPUT_DIR}/diag_report.json ]]; then
    say "  report      ${OUTPUT_DIR}/diag_report.json"
else
    say "  report      (none written — the run did not reach the end)"
fi
say "  step logs   ${OUTPUT_DIR}/logs/"
say "  console     ${OUTPUT_DIR}/console.log"
[[ ! -d ${OUTPUT_DIR}/telemetry ]] || say "  telemetry   ${OUTPUT_DIR}/telemetry/"

exit "${rc}"
