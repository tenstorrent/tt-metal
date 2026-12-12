#!/bin/bash
# Compute content-addressed tool image tags for all tools in Dockerfile.tools.
# Single source of truth for tag computation; used by build-docker-tools.yaml
# and build-evaluation-image.yaml to avoid drift.
#
# Usage: compute-tool-tags.sh [REPOSITORY] [ARCH]
#   REPOSITORY defaults to $GITHUB_REPOSITORY (e.g. tenstorrent/tt-metal)
#   ARCH       defaults to $TOOL_ARCH, then amd64. One of amd64|arm64|riscv64.
#
# Tool images are per-architecture, so the architecture is part of the tag.
# A caller that wants arm64 tool layers asks for them by name; nothing here
# inspects the machine it runs on, since the tags are usually computed on a
# different runner from the one that builds or consumes the images.
#
# Outputs: JSON object to stdout with keys ccache-tag, mold-tag, etc.
# Example: {"ccache-tag":"ghcr.io/tenstorrent/tt-metal/tt-metalium/tools/ccache:4.10.2-abc123456789ab",...}
#
# Output tags are always canonical (ghcr.io/...) without any Harbor prefix.
# Callers that need Harbor-prefixed tags should apply the prefix afterward
# via resolve-docker-pull-refs or equivalent.

set -euo pipefail

REPO="${1:-${GITHUB_REPOSITORY:?GITHUB_REPOSITORY or repository argument required}}"
ARCH="${2:-${TOOL_ARCH:-amd64}}"

case "$ARCH" in
    amd64 | arm64 | riscv64) ;;
    *)
        echo "ERROR: unsupported architecture '$ARCH' (expected amd64, arm64 or riscv64)" >&2
        exit 1
        ;;
esac

# Extract versions from Dockerfile.tools (head -1 so multiple ARG lines don't produce multiline output)
CCACHE_VERSION=$(grep -E "^ARG CCACHE_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
MOLD_VERSION=$(grep -E "^ARG MOLD_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
DOXYGEN_VERSION=$(grep -E "^ARG DOXYGEN_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
CLANGBUILDANALYZER_VERSION=$(grep -E "^ARG CLANGBUILDANALYZER_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
IWYU_VERSION=$(grep -E "^ARG IWYU_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
GDB_VERSION=$(grep -E "^ARG GDB_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
CMAKE_VERSION=$(grep -E "^ARG CMAKE_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
YQ_VERSION=$(grep -E "^ARG YQ_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
ZSTD_VERSION=$(grep -E "^ARG ZSTD_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
CURL_VERSION=$(grep -E "^ARG CURL_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
OPENMPI_VERSION=$(grep -E "^ARG OMPI_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
SFPI_VERSION=$(grep -E "^sfpi_version=" tt_metal/sfpi-version | cut -d"'" -f2)
ORAS_VERSION=$(grep -E "^ARG ORAS_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
WHEELHOUSE_VERSION=$(grep -E "^ARG WHEELHOUSE_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
SYFT_SCANNER_VERSION=$(grep -E "^ARG SYFT_SCANNER_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)
DOCKERFILE_FRONTEND_VERSION=$(grep -E "^ARG DOCKERFILE_FRONTEND_VERSION=" dockerfile/Dockerfile.tools | head -1 | cut -d= -f2)

# Compute hashes for each tool.
#
# A tool's hash covers its install script AND the ARG lines in Dockerfile.tools
# that configure it - the per-architecture checksums live there, and changing
# one without touching the script must still produce a new tag or the stale
# image would be reused. tool_args() picks the ARG lines by name prefix, which
# also covers the Clang major that iwyu is pinned to (ARG IWYU_LLVM_MAJOR).
tool_args() {
    local prefix
    prefix="$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')"
    grep -E "^ARG ${prefix}_" dockerfile/Dockerfile.tools || true
}

for tool in ccache mold doxygen clangbuildanalyzer gdb cmake yq zstd curl oras iwyu; do
    hash_var="$(printf '%s_HASH' "$tool" | tr '[:lower:]' '[:upper:]')"
    declare "$hash_var=$({
        cat "dockerfile/scripts/install-${tool}.sh"
        # Some tools have a second install script for the architectures the
        # first one cannot serve - cmake cross-builds for riscv64, doxygen
        # builds from source off amd64. Editing one of those has to move the
        # tag too, or the stale image gets reused.
        [[ -f "dockerfile/scripts/install-${tool}-cross.sh" ]] \
            && cat "dockerfile/scripts/install-${tool}-cross.sh"
        [[ -f "dockerfile/scripts/install-${tool}-source.sh" ]] \
            && cat "dockerfile/scripts/install-${tool}-source.sh"
        tool_args "$tool"
        # ccache's install script also fetches the S3 storage helper.
        [[ "$tool" == "ccache" ]] && tool_args storage_helper
    } | sha1sum | cut -d' ' -f1 | head -c 12)"
done

# sfpi and openmpi read configuration from files of their own as well.
SFPI_HASH=$(cat dockerfile/scripts/install-sfpi.sh tt_metal/sfpi-version | sha1sum | cut -d' ' -f1 | head -c 12)
# The openmpi layer is built by three scripts, not one: UCX and Slurm are built
# into the same prefix before OpenMPI is configured against them. install-ucx.sh
# was missing here, so editing it - which the riscv64 cross build does - left the
# tag unchanged and the stale image reused.
OPENMPI_HASH=$({
    cat dockerfile/scripts/install-openmpi.sh \
        dockerfile/scripts/install-ucx.sh \
        .github/scripts/install-slurm.sh
    tool_args ompi
    tool_args ucx
} | sha1sum | cut -d' ' -f1 | head -c 12)

# wheelhouse mirrors pinned wheels rather than building anything, so its
# content is fully determined by the manifest plus the script that fetches it.
# It does not source lib-tool-arch.sh, which is why it sits outside the loop
# below: the wheels are selected by the manifest's own platform tags, not by
# the architecture the layer happens to be built on.
WHEELHOUSE_HASH=$({
    cat dockerfile/scripts/fetch-riscv64-wheels.sh dockerfile/riscv64-wheels-cp312.txt
} | sha1sum | cut -d' ' -f1 | head -c 12)

# Every tool's install path now depends on lib-tool-arch.sh, so it feeds every
# hash. Appended after the per-tool digest so the tags stay short.
LIB_HASH=$(sha1sum dockerfile/scripts/lib-tool-arch.sh | cut -d' ' -f1 | head -c 4)
for tool in CCACHE MOLD DOXYGEN CLANGBUILDANALYZER GDB CMAKE YQ ZSTD CURL ORAS IWYU SFPI OPENMPI; do
    hash_var="${tool}_HASH"
    declare "$hash_var=${!hash_var}${LIB_HASH}"
done
# syft-scanner and dockerfile-frontend have no install script of their own
# (single-stage passthroughs of an upstream image - see Dockerfile.tools) -
# version alone fully determines their content, so no hash suffix is needed
# or meaningful.

# Generate canonical tags: ghcr.io/<repo>/tt-metalium/tools/<tool>:<version>-<hash>
BASE="ghcr.io/${REPO}/tt-metalium/tools"
SUFFIX="-${ARCH}"

# ... except for the three tools that are not layers in any image. Those run
# on the machine doing the build, not inside the image being built, so $ARCH
# is the wrong question to ask of them:
#
#   dockerfile-frontend  BuildKit pulls it to parse the Dockerfile. It is
#                        named by a literal `# syntax=` line, which cannot
#                        carry a suffix, and it has to be the builder's
#                        architecture in any case.
#   oras                 manual-docker-bake.sh extracts /install/bin/oras out
#                        of it and executes it on the runner.
#   syft-scanner         BuildKit runs it as the SBOM generator.
#
# Each is published as one multi-platform tag instead, so every consumer
# resolves the architecture it needs. Suffixing them with the *target*
# architecture gave a riscv64 build an oras binary its amd64 runner cannot
# execute, and a frontend tag the Dockerfiles never referenced.
HOST_TOOL_SUFFIX=""

jq -n \
  --arg ccache "${BASE}/ccache:${CCACHE_VERSION}-${CCACHE_HASH}${SUFFIX}" \
  --arg mold "${BASE}/mold:${MOLD_VERSION}-${MOLD_HASH}${SUFFIX}" \
  --arg doxygen "${BASE}/doxygen:${DOXYGEN_VERSION}-${DOXYGEN_HASH}${SUFFIX}" \
  --arg clangbuildanalyzer "${BASE}/clangbuildanalyzer:${CLANGBUILDANALYZER_VERSION}-${CLANGBUILDANALYZER_HASH}${SUFFIX}" \
  --arg iwyu "${BASE}/iwyu:${IWYU_VERSION}-${IWYU_HASH}${SUFFIX}" \
  --arg gdb "${BASE}/gdb:${GDB_VERSION}-${GDB_HASH}${SUFFIX}" \
  --arg cmake "${BASE}/cmake:${CMAKE_VERSION}-${CMAKE_HASH}${SUFFIX}" \
  --arg yq "${BASE}/yq:${YQ_VERSION}-${YQ_HASH}${SUFFIX}" \
  --arg zstd "${BASE}/zstd:${ZSTD_VERSION}-${ZSTD_HASH}${SUFFIX}" \
  --arg curl "${BASE}/curl:${CURL_VERSION}-${CURL_HASH}${SUFFIX}" \
  --arg sfpi "${BASE}/sfpi:${SFPI_VERSION}-${SFPI_HASH}${SUFFIX}" \
  --arg openmpi "${BASE}/openmpi:${OPENMPI_VERSION}-${OPENMPI_HASH}${SUFFIX}" \
  --arg oras "${BASE}/oras:${ORAS_VERSION}-${ORAS_HASH}${HOST_TOOL_SUFFIX}" \
  --arg wheelhouse "${BASE}/wheelhouse:${WHEELHOUSE_VERSION}-${WHEELHOUSE_HASH}${SUFFIX}" \
  --arg syftscanner "${BASE}/syft-scanner:${SYFT_SCANNER_VERSION}${HOST_TOOL_SUFFIX}" \
  --arg dockerfilefrontend "${BASE}/dockerfile-frontend:${DOCKERFILE_FRONTEND_VERSION}${HOST_TOOL_SUFFIX}" \
  '{
    "ccache-tag": $ccache,
    "mold-tag": $mold,
    "doxygen-tag": $doxygen,
    "clangbuildanalyzer-tag": $clangbuildanalyzer,
    "iwyu-tag": $iwyu,
    "gdb-tag": $gdb,
    "cmake-tag": $cmake,
    "yq-tag": $yq,
    "zstd-tag": $zstd,
    "curl-tag": $curl,
    "sfpi-tag": $sfpi,
    "openmpi-tag": $openmpi,
    "oras-tag": $oras,
    "wheelhouse-tag": $wheelhouse,
    "syft-scanner-tag": $syftscanner,
    "dockerfile-frontend-tag": $dockerfilefrontend
  }'
