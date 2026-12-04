#!/usr/bin/env bash
# Install pinned SOCI (Seekable OCI) tooling into a bin directory.
#
# Usage: soci-install-tools.sh <bin-dir> <component>...
#   components:
#     soci      soci CLI + soci-snapshotter-grpc (awslabs/soci-snapshotter, static build)
#     oras      oras CLI (used to push the converted OCI layout to GHCR)
#     nerdctl   containerd, containerd-shim-runc-v2, runc, ctr, nerdctl
#               (from the nerdctl-full bundle; no CNI, callers use --net host)
#
# Versions are pinned and every download is sha256-verified. To bump a
# version, override both the version and the matching sha256 (taken from the
# project's published checksum asset), same convention as manual-docker-bake.sh.
#
# Release assets verified with `gh release view` when this was written:
#   awslabs/soci-snapshotter v0.16.1: soci-snapshotter-0.16.1-linux-amd64-static.tar.gz(.sha256sum)
#   oras-project/oras v1.3.3:         oras_1.3.3_linux_amd64.tar.gz (same pin as Dockerfile.tools)
#   containerd/nerdctl v2.4.2:        nerdctl-full-2.4.2-linux-amd64.tar.gz (SHA256SUMS)

set -euo pipefail

SOCI_VERSION="${SOCI_VERSION:-0.16.1}"
SOCI_SHA256="${SOCI_SHA256:-2ad05a0430042885a7b2ab4a707a85250117dd39f41adc097e83a00a83ae4bc7}"
ORAS_VERSION="${ORAS_VERSION:-1.3.3}"
ORAS_SHA256="${ORAS_SHA256:-9ce999f8d2de03fc03968b29d743077a58783e545e5eaa53917ca177352d0e59}"
NERDCTL_VERSION="${NERDCTL_VERSION:-2.4.2}"
NERDCTL_FULL_SHA256="${NERDCTL_FULL_SHA256:-1f12c1a5840744fdf7029483c55a69813d44aa2ec1ef879d52d81ff6a3049ecd}"

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <bin-dir> soci|oras|nerdctl..." >&2
  exit 2
fi

BIN_DIR="$1"
shift
mkdir -p "$BIN_DIR"

if [ "$(uname -m)" != "x86_64" ]; then
  echo "::error::soci-install-tools.sh only pins linux/amd64 assets (got $(uname -m))" >&2
  exit 1
fi

DL_DIR="$(mktemp -d)"
trap 'rm -rf "$DL_DIR"' EXIT

# fetch <url> <sha256> <dest-file>
fetch() {
  local url="$1" sha="$2" dest="$3"
  curl --fail --silent --show-error --location --retry 5 --retry-delay 5 --retry-all-errors \
    -o "$dest" "$url"
  echo "${sha}  ${dest}" | sha256sum -c --quiet -
}

for component in "$@"; do
  case "$component" in
    soci)
      tarball="soci-snapshotter-${SOCI_VERSION}-linux-amd64-static.tar.gz"
      fetch "https://github.com/awslabs/soci-snapshotter/releases/download/v${SOCI_VERSION}/${tarball}" \
        "$SOCI_SHA256" "${DL_DIR}/${tarball}"
      tar -xzf "${DL_DIR}/${tarball}" -C "$BIN_DIR" soci soci-snapshotter-grpc
      "${BIN_DIR}/soci" --version
      ;;
    oras)
      tarball="oras_${ORAS_VERSION}_linux_amd64.tar.gz"
      fetch "https://github.com/oras-project/oras/releases/download/v${ORAS_VERSION}/${tarball}" \
        "$ORAS_SHA256" "${DL_DIR}/${tarball}"
      tar -xzf "${DL_DIR}/${tarball}" -C "$BIN_DIR" oras
      "${BIN_DIR}/oras" version | head -n 1
      ;;
    nerdctl)
      tarball="nerdctl-full-${NERDCTL_VERSION}-linux-amd64.tar.gz"
      fetch "https://github.com/containerd/nerdctl/releases/download/v${NERDCTL_VERSION}/${tarball}" \
        "$NERDCTL_FULL_SHA256" "${DL_DIR}/${tarball}"
      # Only the pieces needed to run an isolated containerd; the bundle is ~300 MB.
      tar -xzf "${DL_DIR}/${tarball}" -C "$DL_DIR" \
        bin/containerd bin/containerd-shim-runc-v2 bin/runc bin/ctr bin/nerdctl
      install -m 0755 "${DL_DIR}"/bin/* "$BIN_DIR"/
      "${BIN_DIR}/nerdctl" --version
      "${BIN_DIR}/containerd" --version
      ;;
    *)
      echo "::error::unknown component '$component'" >&2
      exit 2
      ;;
  esac
done
