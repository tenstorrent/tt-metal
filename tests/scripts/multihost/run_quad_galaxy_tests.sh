#!/bin/bash
set -eo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/utils.sh"

# Default ARCH_NAME for local runs when not set by CI.
export ARCH_NAME="${ARCH_NAME:-wormhole_b0}"

# Prefer tt-run on PATH; otherwise run ttrun.py directly.
tt_run() {
    if command -v tt-run >/dev/null 2>&1; then
        command tt-run "$@"
        return
    fi
    if [[ -z "${TT_METAL_HOME:-}" ]]; then
        echo "tt_run: tt-run not on PATH and TT_METAL_HOME is unset; cannot locate ttrun.py" >&2
        return 1
    fi
    local ttrun_py="${TT_METAL_HOME}/ttnn/ttnn/distributed/ttrun.py"
    if [[ ! -f "${ttrun_py}" ]]; then
        echo "tt_run: expected launcher at ${ttrun_py} (missing); install ttnn or set TT_METAL_HOME" >&2
        return 1
    fi
    "${PYTHON:-python3}" "${ttrun_py}" "$@"
}

export_tcp_interface_for_multihost() {
    export TCP_INTERFACE="${TCP_INTERFACE:-$(default_mpi_tcp_interface)}"
}

###############################################################################
# Run summary: every pytest case (via junitxml) + native steps; test_summary.txt
###############################################################################

_test_run_summary_tsv() {
    echo "${TT_METAL_HOME}/generated/artifacts/test_summary.tsv"
}

_test_run_summary_txt() {
    echo "${TT_METAL_HOME}/generated/artifacts/test_summary.txt"
}

_test_run_summary_junit_path() {
    local stem="$1"
    mkdir -p "${TT_METAL_HOME}/generated/artifacts/test_summary_junit"
    echo "${TT_METAL_HOME}/generated/artifacts/test_summary_junit/${stem}.xml"
}

_test_run_summary_init() {
    mkdir -p "${TT_METAL_HOME}/generated/artifacts/test_summary_junit"
    mkdir -p "${TT_METAL_HOME}/generated/artifacts"
    : >"$(_test_run_summary_tsv)"
    trap '_test_run_summary_on_exit' EXIT
}

# Run without errexit killing the script before we record summary (host down, tt-run/MPI failure, etc.).
_test_run_summary_exec() {
    set +e
    "$@"
    _TEST_RUN_LAST_EC=$?
    set -e
    return 0
}

_test_run_summary_record_native_step() {
    local step_label="$1" exit_code="$2" log_path="${3:-}"
    local st="PASS"
    [[ "${exit_code}" -eq 0 ]] || st="FAIL"
    local hint=""
    if [[ -n "${log_path}" && -f "${log_path}" ]]; then
        hint="$(tail -n 50 "${log_path}" 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g')"
        hint="${hint:0:300}"
    fi
    printf 'native\t%s\t-\t%s\texit=%s %s\n' "${step_label}" "${st}" "${exit_code}" "${hint}" >>"$(_test_run_summary_tsv)"
}

_test_run_summary_append_junit_rows() {
    local step_label="$1" junit_path="$2" pytest_ec="${3:-0}"
    export _QG_STEP="${step_label}"
    export _QG_PATH="${junit_path}"
    export _QG_PEXIT="${pytest_ec}"
    "${PYTHON:-python3}" >>"$(_test_run_summary_tsv)" <<'PYappend' || true
import os, sys, xml.etree.ElementTree as ET

step = os.environ.get("_QG_STEP", "?")
path = os.environ.get("_QG_PATH", "")
pexit = os.environ.get("_QG_PEXIT", "0")
out = sys.stdout


def brief(x):
    if x is None:
        return ""
    t = (x.text or "") + " " + (x.get("message") or "")
    t = " ".join(t.split())
    return t[:240]


if not path or not os.path.isfile(path):
    out.write(
        "native\t%s\t-\tFAIL\tdid not run or stopped before pytest wrote results "
        "(launcher exit %s); e.g. host offline, MPI/SSH/tt-run failure - no junit xml\n"
        % (step, pexit)
    )
    raise SystemExit(0)
try:
    root = ET.parse(path).getroot()
except Exception as e:
    out.write("native\t%s\t-\tFAIL\tjunit parse: %s\n" % (step, str(e)[:200]))
    raise SystemExit(0)
tc_count = 0
for el in root.iter("testcase"):
    c = el.get("classname") or ""
    tc_name = el.get("name") or ""
    tid = "%s::%s" % (c, tc_name) if c and tc_name else (tc_name or c or "?")
    sk = el.find("skipped")
    fl = el.find("failure")
    er = el.find("error")
    if sk is not None:
        out.write("pytest\t%s\t%s\tSKIP\t%s\n" % (step, tid, brief(sk)))
    elif fl is not None:
        out.write("pytest\t%s\t%s\tFAIL\t%s\n" % (step, tid, brief(fl)))
    elif er is not None:
        out.write("pytest\t%s\t%s\tFAIL\t%s\n" % (step, tid, brief(er)))
    else:
        out.write("pytest\t%s\t%s\tPASS\t\n" % (step, tid))
    tc_count += 1
if tc_count == 0:
    out.write(
        "native\t%s\t-\tFAIL\tpytest produced junit but no test cases (exit %s); "
        "collection error, deselect, or crash before any test executed\n"
        % (step, pexit)
    )
PYappend
    unset _QG_STEP _QG_PATH _QG_PEXIT
}

_test_run_summary_on_exit() {
    local tsv txt
    tsv="$(_test_run_summary_tsv)"
    txt="$(_test_run_summary_txt)"
    if [[ -z "${TT_METAL_HOME:-}" || ! -f "${tsv}" ]]; then
        return 0
    fi
    "${PYTHON:-python3}" - "${tsv}" "${txt}" <<'PYexit' || true
import sys

tsv, txt = sys.argv[1], sys.argv[2]
try:
    lines = open(tsv, encoding="utf-8", errors="replace").read().splitlines()
except OSError:
    sys.exit(0)
rows = []
for ln in lines:
    parts = ln.split("\t", 4)
    if len(parts) < 4:
        continue
    kind, step, tid, st = parts[:4]
    brief = parts[4] if len(parts) > 4 else ""
    rows.append((kind, step, tid, st, brief))
pas = sum(1 for r in rows if r[3] == "PASS")
fail = sum(1 for r in rows if r[3] == "FAIL")
skp = sum(1 for r in rows if r[3] == "SKIP")
hdr = "=== test summary (%d pass, %d fail, %d skip) ===" % (pas, fail, skp)
with open(txt, "w", encoding="utf-8") as f:
    f.write(hdr + "\n")
    for kind, step, tid, st, br in rows:
        brs = (br or "").strip()
        if len(brs) > 200:
            brs = brs[:197] + "..."
        if kind == "pytest":
            f.write("%-6s %s\n" % (st, tid))
            if brs:
                f.write("       %s\n" % brs)
        else:
            f.write("%-6s [%s]\n" % (st, step))
            if brs:
                f.write("       %s\n" % brs)
    f.write("=== end summary; raw TSV: %s ===\n" % tsv)
PYexit
    echo "" >&2
    echo "Test summary written to: ${txt}" >&2
    cat "${txt}" >&2
}

###############################################################################
# Infrastructure unit tests (quad galaxy only)
###############################################################################

run_quad_galaxy_unit_tests() {
  fail=0

  _ensure_local_tt_metal_cache
  export_tcp_interface_for_multihost
  mkdir -p logs
  mkdir -p generated/artifacts

  local mpi_args_base="--map-by rankfile:file=/etc/mpirun/rankfile"
  local tcp_interface="${TCP_INTERFACE}"
  local hosts="$(extract_hosts_from_hostfile 4)"
  local mpi_host="--host $hosts"
  local mpirun_args_base="$mpi_args_base --mca btl self,tcp --mca btl_tcp_if_include ${tcp_interface} --tag-output"
  local mpirun_args="$mpi_host $mpirun_args_base"

  local mesh_graph="tt_metal/fabric/mesh_graph_descriptors/quad_galaxy_torus_xy_graph_descriptor.textproto"

  # TODO: Currently failing
  #mpirun-ulfm $mpi_run_args -x TT_METAL_HOME=$(pwd) -x LD_LIBRARY_PATH=$(pwd)/build/lib ./build/test/tt_metal/tt_fabric/test_physical_discovery ; fail=$((fail + $?))

  local cv_log="${TT_METAL_HOME}/generated/artifacts/test_summary_junit/cluster_validation_console.log"
  mkdir -p "${TT_METAL_HOME}/generated/artifacts/test_summary_junit"
  set +e
  mpirun-ulfm $mpirun_args -x TT_METAL_HOME=$(pwd) -x LD_LIBRARY_PATH=$(pwd)/build/lib -x TT_METAL_CACHE="${TT_METAL_CACHE}" ./build/tools/scaleout/run_cluster_validation 2>&1 | tee "$cv_log"
  ec="${PIPESTATUS[0]}"
  set -e
  fail=$((fail + ec))
  _test_run_summary_record_native_step "run_cluster_validation" "$ec" "$cv_log"

  # TODO: Currently failing on 1D/2D tests
  #tt_run --tcp-interface "$tcp_interface" --mesh-graph-descriptor "$mesh_graph" --hosts "$hosts" bash -c "./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=\"MultiHost.TestQuadGalaxy*\"" ; fail=$((fail + $?))

  if [[ $fail -ne 0 ]]; then
    exit 1
  fi
}

###############################################################################
# Environment setup helpers
###############################################################################

# Kernel cache must be local per host (not NFS/shared home) to avoid multihost races.
_ensure_local_tt_metal_cache() {
    unset TT_METAL_CACHE 2>/dev/null || true
    local rid="${GITHUB_RUN_ID:-$$}"
    export TT_METAL_CACHE="${TMPDIR:-/tmp}/tt_metal_kernel_cache_${rid}"
    mkdir -p "${TT_METAL_CACHE}"
}

# Run all supported quad tests.
run_quad_galaxy_tests() {
    run_quad_galaxy_unit_tests
}

###############################################################################
# Environment setup for local and CI-compatible multihost runs.
###############################################################################

set_multihost_pythonhome_if_needed() {
    # Force PYTHONHOME when copied venv metadata points to host-local interpreters.
    if [[ "${MULTIHOST_FORCE_PYTHONHOME:-1}" == "0" ]]; then
        return 0
    fi

    local pyhome="${TT_METAL_HOME}/python_env"
    local -a encodings_candidates=()
    shopt -s nullglob
    encodings_candidates=("${pyhome}"/lib/python*/encodings/__init__.py)
    shopt -u nullglob

    if [[ ${#encodings_candidates[@]} -eq 0 ]]; then
        return 0
    fi

    if [[ "${PYTHONHOME:-}" != "${pyhome}" ]]; then
        export PYTHONHOME="${pyhome}"
        echo "Using PYTHONHOME override for multihost ranks: ${PYTHONHOME}"
    fi
}

init_multihost_test_env() {
    export TT_METAL_HOME="$(cd -- "${TT_METAL_HOME}" && pwd -P)"
    cd "${TT_METAL_HOME}"

    export PYTHONPATH="${TT_METAL_HOME}${PYTHONPATH:+:${PYTHONPATH}}"
    export LD_LIBRARY_PATH="${TT_METAL_HOME}/build/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export ARCH_NAME="${ARCH_NAME:-wormhole_b0}"
    export LOGURU_LEVEL="${LOGURU_LEVEL:-INFO}"

    local reports_dir="${TT_METAL_HOME}/generated/test_reports"
    export GTEST_OUTPUT="${GTEST_OUTPUT:-xml:${reports_dir}/}"
    mkdir -p "${reports_dir}"

    if [[ "${MULTIHOST_MATCH_CI_HOME:-}" == "1" ]]; then
        export HOME="${TT_METAL_HOME}"
    fi

    if [[ "${MULTIHOST_SKIP_SHARED_VENV:-0}" == "1" ]]; then
        set_multihost_pythonhome_if_needed
        return 0
    fi

    local setup_venv_script="${TT_METAL_HOME}/tests/scripts/multihost/setup_shared_venv.sh"
    local py_env_dir="${TT_METAL_HOME}/python_env"
    local source_venv="${MULTIHOST_SOURCE_VENV:-/opt/venv}"
    if [[ ! -x "${setup_venv_script}" ]]; then
        echo "Warning: ${setup_venv_script} is missing; skipping shared venv activation." >&2
        set_multihost_pythonhome_if_needed
        return 0
    fi
    if [[ -d "${py_env_dir}" ]] || [[ -d "${source_venv}" ]]; then
        eval "$("${setup_venv_script}" --activate "${source_venv}" "${py_env_dir}")"
    else
        echo "Warning: neither ${py_env_dir} nor ${source_venv} exists; skipping setup_shared_venv.sh. Use an existing venv or set MULTIHOST_SOURCE_VENV." >&2
    fi

    set_multihost_pythonhome_if_needed
}

###############################################################################
# Main dispatcher
###############################################################################

main() {
    # For CI pipeline - source func commands but don't execute tests if not invoked directly
    if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
        echo "Script is being sourced, not executing main function"
        return 0
    fi

    local test_function="${1:-all}"

    if [[ -z "${TT_METAL_HOME:-}" ]]; then
        export TT_METAL_HOME="$(pwd -P)"
        echo "TT_METAL_HOME not set; defaulting to current directory: ${TT_METAL_HOME}"
    fi

    init_multihost_test_env
    _test_run_summary_init

    case "$test_function" in
        "unit_tests")
            run_quad_galaxy_unit_tests
            ;;
        "all")
            run_quad_galaxy_tests
            ;;
        *)
            echo "Unknown test function: $test_function" 1>&2
            echo "Available options: unit_tests, all" 1>&2
            exit 1
            ;;
    esac
}

main "$@"
