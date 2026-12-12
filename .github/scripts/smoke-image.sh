#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Hardware-free smoke test for a published release image. Runs INSIDE the
# image and asserts the things that can be checked without a Tenstorrent
# device attached.
#
# Why this exists separately from smoke-test-docker-image: that job runs
# pytest against real Wormhole cards, so it needs an amd64 host with
# /dev/tenstorrent. There is no arm64 or riscv64 Tenstorrent hardware, so
# those images would otherwise be published with nothing checked at all. This
# catches the failures that do not need a card - wrong architecture in the
# image, a venv that does not work, a ttnn that cannot be imported, an
# OpenMPI missing its UCX components, a missing sfpi - which is most of what
# goes wrong when an image is built for a new architecture.
#
# Importing ttnn needs no device: wheels.yaml already runs
# `python -c "import ttnn"` as cibuildwheel's test command, and
# build-aarch64-native.yaml runs it on a GitHub arm64 runner.
#
# Environment:
#   EXPECT_ARCH     docker architecture the image should be (amd64|arm64|riscv64)
#   EXPECT_PYTHON   optional "3.12"-style version the venv should provide
#   SKIP_CHECKS     optional space-separated check names to skip
set -uo pipefail

EXPECT_ARCH="${EXPECT_ARCH:-}"
EXPECT_PYTHON="${EXPECT_PYTHON:-}"
SKIP_CHECKS="${SKIP_CHECKS:-}"

FAILED=0
PASSED=0
SKIPPED=0

pass() { printf '  PASS  %s\n' "$1"; PASSED=$((PASSED + 1)); }
skip() { printf '  SKIP  %s (%s)\n' "$1" "$2"; SKIPPED=$((SKIPPED + 1)); }
fail() {
    printf '  FAIL  %s\n' "$1"
    # Indent whatever explanation the caller piped in.
    if [ -n "${2:-}" ]; then
        printf '%s\n' "$2" | sed 's/^/          /'
    fi
    FAILED=$((FAILED + 1))
}

skipped() {
    case " ${SKIP_CHECKS} " in
        *" $1 "*) return 0 ;;
        *) return 1 ;;
    esac
}

# uname's spelling of a docker architecture.
uname_for() {
    case "$1" in
        amd64) echo x86_64 ;;
        arm64) echo aarch64 ;;
        riscv64) echo riscv64 ;;
        *) echo "$1" ;;
    esac
}

echo "=== release image smoke test ==="
echo "expected architecture: ${EXPECT_ARCH:-<unset>}"
echo "expected python:       ${EXPECT_PYTHON:-<any>}"
echo

# --- 1. architecture -------------------------------------------------------
# The whole point on a cross/emulated build: an image published under one
# architecture's name while holding another's binaries.
if skipped arch; then
    skip "architecture" "in SKIP_CHECKS"
elif [ -z "$EXPECT_ARCH" ]; then
    skip "architecture" "EXPECT_ARCH unset"
else
    want="$(uname_for "$EXPECT_ARCH")"
    got="$(uname -m)"
    if [ "$want" = "$got" ]; then
        pass "architecture is ${got}"
    else
        fail "architecture" "expected ${want} (${EXPECT_ARCH}), image reports ${got}"
    fi
fi

# --- 2. the venv python ----------------------------------------------------
PY="${PYTHON_ENV_DIR:-/opt/venv}/bin/python"
if skipped python; then
    skip "venv python" "in SKIP_CHECKS"
elif [ ! -x "$PY" ]; then
    fail "venv python" "no executable at ${PY}"
else
    pyver="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>&1)"
    if [ -n "$EXPECT_PYTHON" ] && [ "$pyver" != "$EXPECT_PYTHON" ]; then
        fail "venv python" "expected ${EXPECT_PYTHON}, got ${pyver}"
    else
        pass "venv python ${pyver} at ${PY}"
    fi
fi

# --- 3. ttnn imports -------------------------------------------------------
# The single most valuable check: it exercises the wheel, its compiled
# extension, and every shared library that extension pulls in.
if skipped ttnn; then
    skip "import ttnn" "in SKIP_CHECKS"
elif [ ! -x "$PY" ]; then
    fail "import ttnn" "no venv python to import with"
else
    out="$("$PY" -c 'import ttnn; print(getattr(ttnn, "__version__", "unknown"))' 2>&1)"
    if [ $? -eq 0 ]; then
        pass "import ttnn (version ${out})"
    else
        fail "import ttnn" "$out"
    fi
fi

# --- 4. OpenMPI with its UCX components ------------------------------------
# A UCX-less OpenMPI runs everything over TCP and looks fine until someone
# measures it, so check the components are really there rather than just that
# ompi_info starts.
if skipped mpi; then
    skip "openmpi" "in SKIP_CHECKS"
elif ! command -v ompi_info > /dev/null 2>&1; then
    fail "openmpi" "ompi_info is not on PATH"
else
    info="$(ompi_info --parsable 2>&1)"
    if [ $? -ne 0 ]; then
        fail "openmpi" "ompi_info failed: ${info}"
    else
        missing=""
        for comp in "osc:ucx" "pml:ucx"; do
            grep -q "mca:${comp%%:*}:${comp##*:}:version" <<< "$info" || missing="${missing} ${comp}"
        done
        if [ -n "$missing" ]; then
            fail "openmpi" "missing UCX components:${missing}"
        else
            pass "openmpi reports osc:ucx and pml:ucx"
        fi
    fi
fi

# --- 5. sfpi ---------------------------------------------------------------
if skipped sfpi; then
    skip "sfpi" "in SKIP_CHECKS"
elif [ -d /opt/tenstorrent/sfpi ]; then
    pass "sfpi present at /opt/tenstorrent/sfpi"
else
    fail "sfpi" "/opt/tenstorrent/sfpi is missing"
fi

echo
echo "=== ${PASSED} passed, ${FAILED} failed, ${SKIPPED} skipped ==="
[ "$FAILED" -eq 0 ] || exit 1
