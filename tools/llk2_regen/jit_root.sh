#!/usr/bin/env bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
#
# Usage: tools/llk2_regen/jit_root.sh <base worktree> <commit> <dest dir>   (export a commit as a JIT root)
#        tools/llk2_regen/jit_root.sh <base worktree> --worktree <wt>       (make another worktree a JIT root)
#
# A JIT root lets the base build compile kernels from other sources without building them: run the base build's
# libraries and python env with TT_METAL_RUNTIME_ROOT=<root>, the cwd at <root> (kernel .cpp paths resolve
# against the cwd first) and a TT_METAL_CACHE of its own. Only JIT-compiled files (kernels, device and llk2
# headers) may differ from the base: host code and ttnn Python are the base build's.
# Commit mode: git archive of tt_metal/ and ttnn/ into <dest dir>, the base's submodule checkouts, and symlinks
# to the base's runtime/ (LTO runtime objects, runtime/sfpi) and test scaffolding (conftest.py, pytest.ini,
# tests/, tools/, tt_py_test_utils_common/, models/).
# Worktree mode: symlinks <wt>/runtime to the base's runtime/ (runtime/ is git-ignored); <wt> is then the root.
set -euo pipefail
usage() { sed -n '6,17p' "$0" >&2; exit 2; }
[[ $# -eq 3 ]] || usage
base=$(realpath "$1")
[[ -d $base/runtime/hw/lib/blackhole ]] || { echo "jit_root: $base has no built runtime/ (build it first)" >&2; exit 1; }
if [[ $2 == --worktree ]]; then
    wt=$(realpath "$3")
    [[ ! -e $wt/runtime ]] || { echo "jit_root: $wt/runtime exists (a built worktree needs no JIT root)" >&2; exit 1; }
    ln -s "$base/runtime" "$wt/runtime"
    echo "$wt"
    exit 0
fi
commit=$2; dest=$3
[[ ! -e $dest ]] || { echo "jit_root: $dest exists" >&2; exit 1; }
mkdir -p "$dest"
git -C "$base" archive "$commit" tt_metal ttnn | tar -x -C "$dest"
# git archive leaves submodules empty; use the base's checkouts.
for d in "$base"/tt_metal/third_party/*/; do
    t=$dest/tt_metal/third_party/$(basename "$d")
    if [[ -d $t && -z $(ls -A "$t") ]]; then rmdir "$t" && ln -s "${d%/}" "$t"; fi
done
for f in runtime conftest.py pytest.ini tests tools tt_py_test_utils_common models; do
    ln -s "$base/$f" "$dest/$f"
done
echo "$dest"
