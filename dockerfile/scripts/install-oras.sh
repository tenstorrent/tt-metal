#!/bin/bash
# Install oras (OCI Registry As Storage CLI) from upstream binary release
# oras-project/oras is not available in apt, so we download from GitHub releases
set -euo pipefail

# shellcheck source=dockerfile/scripts/lib-tool-arch.sh
source "${LIB_TOOL_ARCH:-$(dirname "${BASH_SOURCE[0]}")/lib-tool-arch.sh}"

ORAS_VERSION="${ORAS_VERSION:-1.3.3}"

# oras names its tarballs with the Docker spelling.
ORAS_ARCH="$(tool_arch)"
ORAS_SHA256="$(tool_checksum ORAS_SHA256)"

INSTALL_DIR="${INSTALL_DIR:-/usr/local}"
DOWNLOAD_URL="https://github.com/oras-project/oras/releases/download/v${ORAS_VERSION}/oras_${ORAS_VERSION}_linux_${ORAS_ARCH}.tar.gz"
TMPFILE="/tmp/oras.tar.gz"

echo "Installing oras ${ORAS_VERSION} for ${ORAS_ARCH}..."

# Download (use curl if wget not available)
if command -v wget &> /dev/null; then
    wget -q -O "${TMPFILE}" "${DOWNLOAD_URL}"
else
    curl -fsSL -o "${TMPFILE}" "${DOWNLOAD_URL}"
fi

# Verify hash
if ! echo "${ORAS_SHA256}  ${TMPFILE}" | sha256sum -c - ; then
    echo "[ERROR] SHA256 checksum verification failed for ${TMPFILE}. Aborting." >&2
    exit 1
fi

# The tarball contains the oras binary at its root alongside LICENSE/README.
TMPDIR_EXTRACT=$(mktemp -d)
tar -xzf "${TMPFILE}" -C "${TMPDIR_EXTRACT}" oras

mkdir -p "${INSTALL_DIR}/bin"
install -m 0755 "${TMPDIR_EXTRACT}/oras" "${INSTALL_DIR}/bin/oras"

# Cleanup
rm -rf "${TMPDIR_EXTRACT}"
rm -f "${TMPFILE}"

# Verify installation (skip if binary can't run, e.g., glibc binary on musl/Alpine)
if "${INSTALL_DIR}/bin/oras" version 2>/dev/null; then
    echo "oras ${ORAS_VERSION} installed and verified successfully"
else
    echo "oras ${ORAS_VERSION} installed (verification skipped - binary may require glibc)"
fi
