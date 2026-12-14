#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Create the release image's virtualenv and install the ttnn wheel into it.
#
# Environment (all set by the release stage in dockerfile/Dockerfile):
#   TARGET_ARCH      Docker's TARGETARCH: amd64 | arm64 | riscv64
#   PYTHON_VERSION   Python minor to ask uv's managed Python for, e.g. 3.12
#   PYTHON_ENV_DIR   Where the venv goes, e.g. /opt/venv
#   WHEEL_FILENAME   The ttnn wheel, relative to the working directory
#   WHEELHOUSE       Mirrored riscv64 wheels (default /opt/tt_metal_infra/wheelhouse)
#
# Every architecture takes the same path: uv's managed Python, uv's resolver,
# wheels from PyPI. riscv64 differs in one respect only - PyPI publishes no
# riscv64 build for the eight compiled packages in ttnn's dependency closure,
# so those eight come from the mirrored wheelhouse instead of being compiled
# from sdists under emulation. See dockerfile/riscv64-wheels-cp312.txt.
set -euo pipefail

TARGET_ARCH="${TARGET_ARCH:-$(uname -m)}"
PYTHON_VERSION="${PYTHON_VERSION:?PYTHON_VERSION is required}"
PYTHON_ENV_DIR="${PYTHON_ENV_DIR:?PYTHON_ENV_DIR is required}"
WHEEL_FILENAME="${WHEEL_FILENAME:?WHEEL_FILENAME is required}"
WHEELHOUSE="${WHEELHOUSE:-/opt/tt_metal_infra/wheelhouse}"
PATCH_ACTIVATE="${PATCH_ACTIVATE:-/opt/tt_metal_infra/scripts/patch_activate_posix.sh}"

case "${TARGET_ARCH}" in
    x86_64) TARGET_ARCH=amd64 ;;
    aarch64) TARGET_ARCH=arm64 ;;
esac

# umask 000 lets any user write to the venv, which uv pip install at runtime
# needs. Carried over from the inline RUN this script replaced, along with the
# security note that goes with it (see the release stage in Dockerfile).
umask 000
uv venv \
    --python "${PYTHON_VERSION}" \
    --link-mode copy \
    --managed-python \
    --relocatable \
    "${PYTHON_ENV_DIR}"

/bin/sh "${PATCH_ACTIVATE}" "${PYTHON_ENV_DIR}"

umask 002
echo "source ${PYTHON_ENV_DIR}/bin/activate" >> /etc/bash.bashrc
mkdir -p /etc
# printf, not echo: the RUN this replaced ran under /bin/sh, whose echo expands
# \n. bash's does not, and an /etc/pip.conf holding a literal backslash-n is a
# broken config file that pip reports only when someone later installs into the
# image.
printf '[global]\nextra-index-url = https://download.pytorch.org/whl/cpu\n' > /etc/pip.conf
umask 000

# Installing by interpreter path rather than relying on an ambient VIRTUAL_ENV,
# so this behaves the same whether it is run from the Dockerfile or by hand.
VENV_PYTHON="${PYTHON_ENV_DIR}/bin/python"

INSTALL_ARGS=()

if [ "${TARGET_ARCH}" = "riscv64" ]; then
    if ! compgen -G "${WHEELHOUSE}/*.whl" > /dev/null; then
        echo "[ERROR] ${WHEELHOUSE} holds no wheels." >&2
        echo "        The riscv64 release image installs numpy, pandas, pillow and five" >&2
        echo "        others from this mirror; without it uv falls back to building each" >&2
        echo "        from its sdist under emulation, which takes hours. Check that the" >&2
        echo "        wheelhouse tool layer was built and COPY'd into this stage." >&2
        exit 1
    fi

    # The mirrored wheels are cp312-only. uv silently ignores a wheel whose
    # interpreter tag does not match and resolves from PyPI instead, so check
    # the interpreter we actually got rather than trusting PYTHON_VERSION.
    venv_pytag="$("${VENV_PYTHON}" -c 'import sys; print("cp%d%d" % sys.version_info[:2])')"
    if [ "${venv_pytag}" != "cp312" ]; then
        echo "[ERROR] This venv is ${venv_pytag}, but the mirrored wheels are cp312." >&2
        echo "        Re-resolve dockerfile/riscv64-wheels-cp312.txt for ${venv_pytag} and" >&2
        echo "        bump WHEELHOUSE_VERSION, or keep riscv64 on Python 3.12." >&2
        exit 1
    fi

    # Pin each mirrored package to the version we mirrored. Without this the
    # resolver is free to prefer a newer sdist from PyPI over our wheel - which
    # is not an error to uv, just a very long compile.
    CONSTRAINTS=/tmp/wheelhouse-constraints.txt
    : > "${CONSTRAINTS}"
    for whl in "${WHEELHOUSE}"/*.whl; do
        base="${whl##*/}"
        IFS='-' read -r pkg version _ <<< "${base%.whl}"
        # Wheel filenames normalise the package name with underscores; the
        # requirement spelling wants the distribution name, and uv treats the
        # two as equivalent.
        printf '%s==%s\n' "${pkg}" "${version}" >> "${CONSTRAINTS}"
        # Belt and braces: if the pin above somehow fails to bind, refuse to
        # build the package from source rather than spend an hour doing it.
        # Per-package, not --no-build: pure-Python dependencies that publish
        # only an sdist must still be allowed to build, and they cost seconds.
        INSTALL_ARGS+=(--only-binary "${pkg}")
    done
    echo "==> Constraining to the mirrored wheels:"
    sed 's/^/    /' "${CONSTRAINTS}"

    INSTALL_ARGS+=(--find-links "${WHEELHOUSE}" --constraint "${CONSTRAINTS}")
fi

uv pip install \
    --python "${VENV_PYTHON}" \
    "${INSTALL_ARGS[@]}" \
    "${WHEEL_FILENAME}"

# GUARD: a wheel of the wrong architecture installs without complaint and only
# fails when something imports it, which on a release image means in a user's
# container rather than here.
echo "==> Verifying the installed environment imports"
"${VENV_PYTHON}" - <<'PY'
import importlib
import sys

modules = [
    "numpy", "pandas", "yaml", "PIL", "matplotlib",
    "contourpy", "kiwisolver", "ml_dtypes",
]
failed = []
for name in modules:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - report every failure, not the first
        failed.append(f"{name}: {exc}")
    else:
        version = getattr(module, "__version__", "?")
        print(f"    {name} {version}")
if failed:
    print("[ERROR] These modules did not import:", file=sys.stderr)
    for line in failed:
        print(f"        {line}", file=sys.stderr)
    sys.exit(1)
PY

echo "Release virtualenv ready at ${PYTHON_ENV_DIR} (${TARGET_ARCH})"
