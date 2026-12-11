#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# Usage: tools/llk2_regen/jit_root.sh <base worktree> <dest dir> <commit|WORKTREE:path>
#
# Make <dest dir> a JIT runtime root for the base build: tt_metal/ and ttnn/ of <commit> (exported with git archive,
# without submodules) or of another worktree (WORKTREE:path, symlinked), plus a symlink to the base's runtime/
# (runtime objects, sfpi). Then run with the base build's libraries and python env and
#   TT_METAL_RUNTIME_ROOT=<dest dir> TT_METAL_CACHE=<a cache of its own>
# to compile kernels from those sources without building them. Only JIT-compiled files (kernels, device headers,
# llk2 headers) may differ from the base: host code (program factories, JIT flags, include lists) is the base build's.
set -euo pipefail
[[ $# -eq 3 ]] || { sed -n '6,13p' "$0" >&2; exit 2; }
base=$(realpath "$1"); dest=$2; src=$3
[[ -d $base/runtime/hw/lib/blackhole ]] || { echo "jit_root: $base has no built runtime/ (build it first)" >&2; exit 1; }
[[ ! -e $dest ]] || { echo "jit_root: $dest exists" >&2; exit 1; }
mkdir -p "$dest"
if [[ $src == WORKTREE:* ]]; then
    wt=$(realpath "${src#WORKTREE:}")
    ln -s "$wt/tt_metal" "$dest/tt_metal"
    ln -s "$wt/ttnn" "$dest/ttnn"
else
    git -C "$base" archive "$src" tt_metal ttnn | tar -x -C "$dest"
    # git archive leaves submodules empty; use the base's checkouts.
    for d in "$base"/tt_metal/third_party/*/; do
        t=$dest/tt_metal/third_party/$(basename "$d")
        if [[ -d $t && -z $(ls -A "$t") ]]; then rmdir "$t" && ln -s "${d%/}" "$t"; fi
    done
fi
ln -s "$base/runtime" "$dest/runtime"
echo "$dest"
