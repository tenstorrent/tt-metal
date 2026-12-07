#!/usr/bin/env bash
# Install one ttsim simulator library under <root>/sim, the layout the
# simulator jobs' TT_METAL_SIMULATOR_HOME and TT_METAL_SIMULATOR point at.
# The release tag is the pin every tt-metal simulator pipeline shares
# (tt_metal/ttsim-version). A Quasar library also needs its SoC descriptor
# next to it, because ttsim derives the descriptor path from the library path.
#
# Usage: setup-ttsim.sh <libttsim_*.so> [soc-descriptor-file-name]
set -euo pipefail

lib="${1:?usage: setup-ttsim.sh <libttsim_*.so> [soc-descriptor-file-name]}"
soc="${2:-}"
root="${TTSIM_ROOT:-$PWD}"
repo="tenstorrent/ttsim"

tag="$(tr -d '[:space:]' < "$root/tt_metal/ttsim-version")"
if [[ -z "$tag" ]]; then
    echo "ERROR: $root/tt_metal/ttsim-version is empty; expected a $repo release tag" >&2
    exit 1
fi

# GitHub records a sha256 digest for every release asset; the download must match it.
expected="$(
    curl -fsSL --retry 5 --retry-delay 2 "https://api.github.com/repos/$repo/releases/tags/$tag" |
        LIB="$lib" python3 -c '
import json, os, sys
for asset in json.load(sys.stdin).get("assets", []):
    if asset.get("name") == os.environ["LIB"]:
        print((asset.get("digest") or "").removeprefix("sha256:"))
'
)"
if [[ -z "$expected" ]]; then
    echo "ERROR: no sha256 digest for $lib in $repo@$tag; refusing an unverified download" >&2
    exit 1
fi

mkdir -p "$root/sim"
echo "Downloading $lib from $repo@$tag"
# The log records which host answered, so a download that bypassed the mirror is visible.
curl -fSL --retry 5 --retry-delay 2 -o "$root/sim/libttsim.so" \
    -w 'served from %{url_effective} by %{remote_ip}\n' \
    "https://github.com/$repo/releases/download/$tag/$lib"
got="$(sha256sum "$root/sim/libttsim.so" | awk '{print $1}')"
if [[ "$got" != "$expected" ]]; then
    echo "ERROR: sha256 mismatch for $lib (got=$got expected=$expected)" >&2
    exit 1
fi

if [[ -n "$soc" ]]; then
    cp "$root/tt_metal/soc_descriptors/$soc" "$root/sim/soc_descriptor.yaml"
fi
