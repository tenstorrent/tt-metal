#!/usr/bin/env bash
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# verify_wheel.sh WHEEL: install WHEEL into a new virtual environment with only what it requires (at the versions of
# tests/requirements.txt) and run the tests/out_of_tree fixture on the installed copy for Wormhole and Blackhole.
# Needs a tt-metal checkout and the SFPI toolchain (tests/install_sfpi.sh, or LLK_SFPI_ROOT).

set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "Usage: $0 WHEEL" >&2
    exit 1
fi

WHEEL="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

python3 -m venv "$WORK/venv"
PYTHON="$WORK/venv/bin/python"

# As constraints, the file pins what the wheel pulls in and installs nothing else: a requirement the wheel does not
# declare is missing here, where the test environment of tt-llk would have had it anyway.
# --use-pep517: tt-exalens requires docopt, which publishes no wheel and carries no pyproject.toml, so a pip older
# than 23.1 builds it through `setup.py install` and says it is deprecated. This builds it the one way every pip
# from here on will, and keeps the environment to what the wheel requires: the build runs isolated, so nothing of
# it is installed beside the harness.
"$PYTHON" -m pip install --quiet --disable-pip-version-check --use-pep517 \
    -c "$TESTS_DIR/requirements.txt" "$WHEEL"
"$PYTHON" -m pip check

SITE="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

cd "$TESTS_DIR/out_of_tree"
for arch in wormhole blackhole; do
    artefacts="$WORK/$arch"
    mkdir "$artefacts"
    echo "== $arch"
    # PYTHONPATH and PYTEST_ADDOPTS of the caller would bring the checkout's harness or its options back in.
    env -u PYTHONPATH -u PYTEST_ADDOPTS \
        LLK_HARNESS_SITE="$SITE" CHIP_ARCH="$arch" LLK_HARDWARE_FREE=1 \
        RUNNER_TEMP="$artefacts" TMPDIR="$artefacts" \
        "$PYTHON" -m pytest --compile-producer -q --override-ini=addopts= -p no:cacheprovider .
    # The compile is the one test that skips without failing (no tt-metal hw/inc beside tt-llk).
    if [[ -z "$(find "$artefacts" -name 'unpack.elf' -print -quit)" ]]; then
        echo "ERROR: the fixture passed without compiling its driver for $arch" >&2
        exit 1
    fi
done

echo "Verified: $(basename "$WHEEL") installs on its own and builds the out-of-tree fixture."
