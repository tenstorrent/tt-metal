#!/usr/bin/env bash
# Install the pinned Nydus tool chain into a private prefix (no system paths touched).
#
# Usage: install.sh <prefix> <profile>
#   profile "convert": nydusify + nydus-image + nydusd           (image conversion)
#   profile "runtime": the above + containerd, runc, nerdctl and
#                      containerd-nydus-grpc (nydus-snapshotter) (lazy pulling)
#
# Binaries land in <prefix>/bin. Every download is checked against the SHA256
# pinned in versions.sh; a mismatch aborts the install.

set -euo pipefail

PREFIX="${1:?usage: install.sh <prefix> <convert|runtime>}"
PROFILE="${2:?usage: install.sh <prefix> <convert|runtime>}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=.github/scripts/nydus/versions.sh
source "${SCRIPT_DIR}/versions.sh"

case "$(uname -m)" in
  x86_64) ;;
  *)
    echo "::error::Nydus install: only linux/amd64 is pinned, got $(uname -m)" >&2
    exit 1
    ;;
esac

case "$PROFILE" in
  convert|runtime) ;;
  *)
    echo "::error::Nydus install: unknown profile '${PROFILE}' (expected convert or runtime)" >&2
    exit 1
    ;;
esac

BIN="${PREFIX}/bin"
DL="$(mktemp -d)"
trap 'rm -rf "$DL"' EXIT
mkdir -p "$BIN"

# fetch <url> <sha256> <output-file>
fetch() {
  local url="$1" sha="$2" out="$3"
  echo "Downloading ${url}"
  curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$out" "$url"
  echo "${sha}  ${out}" | sha256sum -c --quiet - || {
    echo "::error::SHA256 mismatch for ${url}" >&2
    exit 1
  }
}

fetch "https://github.com/dragonflyoss/nydus/releases/download/${NYDUS_VERSION}/nydus-static-${NYDUS_VERSION}-linux-amd64.tgz" \
  "$NYDUS_SHA256" "${DL}/nydus.tgz"
tar -xzf "${DL}/nydus.tgz" -C "$DL"
install -m 0755 "${DL}/nydus-static/nydusify" "${DL}/nydus-static/nydus-image" \
  "${DL}/nydus-static/nydusd" "${DL}/nydus-static/nydusctl" "$BIN/"

if [ "$PROFILE" = "runtime" ]; then
  fetch "https://github.com/containerd/nydus-snapshotter/releases/download/${NYDUS_SNAPSHOTTER_VERSION}/nydus-snapshotter-${NYDUS_SNAPSHOTTER_VERSION}-linux-amd64.tar.gz" \
    "$NYDUS_SNAPSHOTTER_SHA256" "${DL}/snapshotter.tgz"
  mkdir -p "${DL}/snapshotter"
  tar -xzf "${DL}/snapshotter.tgz" -C "${DL}/snapshotter"
  install -m 0755 "${DL}/snapshotter/bin/containerd-nydus-grpc" "$BIN/"

  fetch "https://github.com/containerd/containerd/releases/download/v${CONTAINERD_VERSION}/containerd-static-${CONTAINERD_VERSION}-linux-amd64.tar.gz" \
    "$CONTAINERD_SHA256" "${DL}/containerd.tgz"
  mkdir -p "${DL}/containerd"
  tar -xzf "${DL}/containerd.tgz" -C "${DL}/containerd"
  install -m 0755 "${DL}/containerd/bin/containerd" "${DL}/containerd/bin/containerd-shim-runc-v2" \
    "${DL}/containerd/bin/ctr" "$BIN/"

  fetch "https://github.com/opencontainers/runc/releases/download/${RUNC_VERSION}/runc.amd64" \
    "$RUNC_SHA256" "${DL}/runc"
  install -m 0755 "${DL}/runc" "$BIN/runc"

  fetch "https://github.com/containerd/nerdctl/releases/download/v${NERDCTL_VERSION}/nerdctl-${NERDCTL_VERSION}-linux-amd64.tar.gz" \
    "$NERDCTL_SHA256" "${DL}/nerdctl.tgz"
  tar -xzf "${DL}/nerdctl.tgz" -C "$DL" nerdctl
  install -m 0755 "${DL}/nerdctl" "$BIN/"
fi

echo "Installed Nydus ${PROFILE} tool chain into ${BIN}:"
"$BIN/nydusify" --version 2>/dev/null | sed -n 's/^Version[[:space:]]*: */nydusify /p' || true
"$BIN/nydus-image" --version 2>/dev/null | head -1 || true
if [ "$PROFILE" = "runtime" ]; then
  "$BIN/containerd-nydus-grpc" --version 2>/dev/null | head -1 || true
  "$BIN/containerd" --version || true
  "$BIN/runc" --version | head -1 || true
  "$BIN/nerdctl" --version || true
fi
