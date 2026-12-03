# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# Provision the ttsim functional simulator for one architecture. Sourced.
#
#   ttsim_provision ARCH     ARCH = blackhole | wormhole | quasar (or bh/wh/qsr).
#                            Prints the absolute libttsim_<arch>.so path on
#                            stdout; progress and errors go to stderr. Returns 1
#                            on any failure.
#
# The release tag comes from tt_metal/ttsim-version, the same pin every
# tt-metal sim pipeline uses. The .so is cached under
# ${TTSIM_CACHE_DIR:-$HOME/.cache/ttsim}/<tag>/<arch>/ and only moved into place
# after its sha256 matches the digest GitHub records for the release asset.
# soc_descriptor.yaml is copied next to it because ttsim derives the descriptor
# path from the .so path. GH_TOKEN, when set, authenticates the digest lookup.

_TTSIM_PROVISION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ttsim_provision() {
    local architecture="$1"
    local repo_root="${_TTSIM_PROVISION_DIR}/../../.."
    local version_file="${repo_root}/tt_metal/ttsim-version"
    local ttsim_repo="tenstorrent/ttsim"
    local cache_root="${TTSIM_CACHE_DIR:-${HOME}/.cache/ttsim}"
    local so_name soc_src
    # Upstream ttsim releases ship the .so with short suffixes (libttsim_bh.so /
    # libttsim_wh.so / libttsim_qsr.so), so map full architecture names.
    case "$architecture" in
        blackhole|bh)
            architecture=blackhole
            so_name=libttsim_bh.so
            soc_src="${repo_root}/tt_metal/soc_descriptors/blackhole_140_arch.yaml"
            ;;
        wormhole|wormhole_b0|wh)
            architecture=wormhole
            so_name=libttsim_wh.so
            soc_src="${repo_root}/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml"
            ;;
        quasar|qsr)
            architecture=quasar
            so_name=libttsim_qsr.so
            soc_src="${repo_root}/tt_metal/soc_descriptors/quasar_32_arch_ttsim.yaml"
            ;;
        *)
            echo "ERROR: unknown ttsim architecture '$architecture' (expected 'blackhole', 'wormhole', or 'quasar')" >&2
            return 1
            ;;
    esac

    if [[ ! -f "$version_file" ]]; then
        echo "ERROR: missing pin file: $version_file" >&2
        return 1
    fi
    local tag
    tag="$(tr -d '[:space:]' < "$version_file")"
    if [[ -z "$tag" ]]; then
        echo "ERROR: $version_file is empty; expected a ${ttsim_repo} release tag" >&2
        return 1
    fi
    if [[ ! -f "$soc_src" ]]; then
        echo "ERROR: soc descriptor source not found: $soc_src" >&2
        return 1
    fi

    local cache_dir="${cache_root}/${tag}/${architecture}"
    local so_path="${cache_dir}/${so_name}"
    local soc_path="${cache_dir}/soc_descriptor.yaml"
    local url="https://github.com/${ttsim_repo}/releases/download/${tag}/${so_name}"

    mkdir -p "$cache_dir" || return 1

    # A cached .so is only ever moved into place after it passed the digest
    # check below, so its presence under the tag's directory is enough.
    if [[ ! -f "$so_path" ]]; then
        local expected_hash=""
        local api_url="https://api.github.com/repos/${ttsim_repo}/releases/tags/${tag}"
        local auth=()
        [[ -n "${GH_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer ${GH_TOKEN}")
        local release_json
        if release_json=$(curl -fsSL --retry 5 --retry-delay 2 "${auth[@]}" "$api_url"); then
            expected_hash=$(SO_NAME="$so_name" python3 -c '
import json, os, sys
for asset in json.load(sys.stdin).get("assets", []):
    if asset.get("name") == os.environ["SO_NAME"]:
        print((asset.get("digest") or "").removeprefix("sha256:"))
' <<<"$release_json")
        fi
        if [[ -z "$expected_hash" ]]; then
            echo "ERROR: no sha256 digest for ${so_name} from $api_url; refusing an unverified download" >&2
            return 1
        fi

        echo "Downloading ${url}" >&2
        local tmp="${so_path}.tmp.$$"
        if ! curl -fSL --retry 5 --retry-delay 2 -o "$tmp" "$url" >&2; then
            rm -f "$tmp"
            echo "ERROR: failed to download $url" >&2
            return 1
        fi
        local got
        got=$(sha256sum "$tmp" | awk '{print $1}')
        if [[ "$got" != "$expected_hash" ]]; then
            rm -f "$tmp"
            echo "ERROR: sha256 mismatch for ${so_name} (got=$got expected=$expected_hash)" >&2
            return 1
        fi
        mv "$tmp" "$so_path" || return 1
    fi

    # Copy then rename so a concurrent reader never sees a partial descriptor.
    local soc_tmp="${soc_path}.tmp.$$"
    cp -f "$soc_src" "$soc_tmp" && mv -f "$soc_tmp" "$soc_path" || { rm -f "$soc_tmp"; return 1; }

    realpath "$so_path"
}
