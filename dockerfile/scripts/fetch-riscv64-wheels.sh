#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Mirror the pinned riscv64 wheels named in a manifest into a wheelhouse.
#
#   fetch-riscv64-wheels.sh <manifest> <wheelhouse-dir>
#
# Every file is verified against the sha256 recorded in the manifest before it
# is allowed into the wheelhouse, so the output is reproducible and a changed
# upstream file fails the build instead of being installed. Nothing here needs
# a riscv64 CPU - these are downloads, not builds - so the stage that runs this
# is pinned to $BUILDPLATFORM and never gets emulated.
#
# See dockerfile/riscv64-wheels-cp312.txt for what is pinned and why.
set -euo pipefail

MANIFEST="${1:?usage: fetch-riscv64-wheels.sh <manifest> <wheelhouse-dir>}"
WHEELHOUSE="${2:?usage: fetch-riscv64-wheels.sh <manifest> <wheelhouse-dir>}"

# Every wheel must be built for this interpreter. The release image's Python is
# 3.12 (Ubuntu 24.04), and a wheel for any other would be silently ignored by
# the resolver, which then quietly builds the package from its sdist instead -
# exactly the hour-long emulated build this wheelhouse exists to avoid.
EXPECT_PYTAG="${EXPECT_PYTAG:-cp312}"

rm -rf "${WHEELHOUSE}"
mkdir -p "${WHEELHOUSE}"

expected=0
declare -A seen_package=()

while read -r sha url; do
    [ -n "${sha}" ] || continue
    expected=$((expected + 1))
    name="${url##*/}"

    echo "==> ${name}"
    curl -fsSL --retry 3 --retry-delay 2 -o "${WHEELHOUSE}/${name}" "${url}"
    echo "${sha}  ${WHEELHOUSE}/${name}" | sha256sum -c - > /dev/null
    echo "    sha256 ok"

    # Wheel filenames are <package>-<version>-<pytag>-<abitag>-<platformtag>.whl.
    IFS='-' read -r pkg version pytag _abitag platform <<< "${name%.whl}"

    if [ "${pytag}" != "${EXPECT_PYTAG}" ]; then
        echo "[ERROR] ${name} is built for ${pytag}, not ${EXPECT_PYTAG}." >&2
        echo "        The release image's interpreter changed, or the manifest is stale." >&2
        echo "        Re-resolve dockerfile/riscv64-wheels-cp312.txt against the index" >&2
        echo "        named in its header and bump WHEELHOUSE_VERSION." >&2
        exit 1
    fi

    # A wheel for the wrong architecture installs cleanly and then fails at
    # import time, inside the running container, far from this build.
    if [[ "${platform}" != *riscv64* ]]; then
        echo "[ERROR] ${name} has platform tag '${platform}', which is not riscv64." >&2
        exit 1
    fi

    # Two versions of one package in a find-links directory is not an error to
    # the resolver - it just picks one, and which one depends on the resolution
    # order. Pin exactly one of each so the image is reproducible.
    pkg="$(printf '%s' "${pkg}" | tr '[:upper:]_.' '[:lower:]--')"
    if [ -n "${seen_package[${pkg}]:-}" ]; then
        echo "[ERROR] ${pkg} is pinned twice: ${seen_package[${pkg}]} and ${version}." >&2
        exit 1
    fi
    seen_package["${pkg}"]="${version}"
done < <(grep -v '^[[:space:]]*#' "${MANIFEST}" | grep -v '^[[:space:]]*$')

# GUARD: an empty or mangled manifest would otherwise produce an empty
# wheelhouse, and the release build would fall back to sdist builds without
# anything saying so until the job times out.
if [ "${expected}" -eq 0 ]; then
    echo "[ERROR] ${MANIFEST} named no wheels." >&2
    exit 1
fi

actual="$(find "${WHEELHOUSE}" -maxdepth 1 -name '*.whl' | wc -l)"
if [ "${actual}" -ne "${expected}" ]; then
    echo "[ERROR] Manifest names ${expected} wheels but ${actual} landed in ${WHEELHOUSE}." >&2
    exit 1
fi

echo "==> Mirrored ${expected} riscv64 ${EXPECT_PYTAG} wheels into ${WHEELHOUSE}:"
for pkg in "${!seen_package[@]}"; do
    echo "    ${pkg} ${seen_package[${pkg}]}"
done | sort
