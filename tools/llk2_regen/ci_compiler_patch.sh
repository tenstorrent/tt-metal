#!/usr/bin/env bash
# Usage: ci_compiler_patch.sh --tree DIR --repo URL --tag TAG (--assets-dir DIR | --txz-hash H [--deb-hash H])
#                             [--flags "FLAGS"] [--note TEXT] [--branch NAME]
#
# Applies the CI pattern of tt-metal commit 59dc363cb5 to the tt-metal checkout DIR, for a CI-only branch
# (contracts: <prefix>/llk2-regen-<run-id>-ci-<purpose>) that builds kernels with an SFPI prerelease:
#   - tt_metal/sfpi-version points at release TAG of github repo URL with its x86_64 debian sha256s
#     (written in the "sfpi trial" format of tt_metal/sfpi-info.sh MERGE; sfpi_build is empty);
#   - tt_metal/jit_build/build.cpp passes FLAGS (default: -mno-tt-tensix-dead-config-exit
#     -fdisable-tree-rvtt_version) to every kernel compile, after -ftt-no-dyninit.
# --assets-dir takes the hashes from sfpi_<TAG>_x86_64_debian.{txz,deb} in DIR.
# TAG must be the version the compiler reports (riscv-tt-elf-g++ --version: "(<org>/sfpi[-DIY]:TAG)"),
# or tt_metal/hw/CMakeLists.txt stops with "SFPI packaging malfunction".
# Without --branch the tree is only patched and the diff printed (dry run). With --branch NAME, a branch
# NAME is created at the tree's HEAD and the change committed there. Nothing is ever pushed.

set -euo pipefail
tree="" repo="" tag="" assets="" txz="" deb="" branch="" note=""
flags="-mno-tt-tensix-dead-config-exit -fdisable-tree-rvtt_version"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tree) tree=$2; shift ;;
        --repo) repo=$2; shift ;;
        --tag) tag=$2; shift ;;
        --assets-dir) assets=$2; shift ;;
        --txz-hash) txz=$2; shift ;;
        --deb-hash) deb=$2; shift ;;
        --flags) flags=$2; shift ;;
        --note) note=$2; shift ;;
        --branch) branch=$2; shift ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ci_compiler_patch.sh: unknown argument '$1'" >&2; exit 2 ;;
    esac
    shift
done
[[ -n $tree && -n $repo && -n $tag ]] || { echo "ci_compiler_patch.sh: --tree, --repo and --tag are required" >&2; exit 2; }
if [[ -n $assets ]]; then
    f=$assets/sfpi_${tag}_x86_64_debian.txz
    [[ -f $f ]] || { echo "ci_compiler_patch.sh: no $f" >&2; exit 1; }
    txz=$(sha256sum "$f" | cut -d' ' -f1)
    f=$assets/sfpi_${tag}_x86_64_debian.deb
    [[ -f $f ]] && deb=$(sha256sum "$f" | cut -d' ' -f1)
fi
[[ $txz =~ ^[0-9a-f]{64}$ ]] || { echo "ci_compiler_patch.sh: need the txz sha256 (--assets-dir or --txz-hash)" >&2; exit 1; }
[[ -z $deb || $deb =~ ^[0-9a-f]{64}$ ]] || { echo "ci_compiler_patch.sh: bad --deb-hash" >&2; exit 1; }
[[ $repo == https://github.com/* ]] || { echo "ci_compiler_patch.sh: --repo must be https://github.com/<owner>/sfpi" >&2; exit 1; }

cd "$tree"
vf=tt_metal/sfpi-version
bc=tt_metal/jit_build/build.cpp
[[ -f $vf && -f $bc ]] || { echo "ci_compiler_patch.sh: $tree is not a tt-metal tree" >&2; exit 1; }
if ! git diff --quiet HEAD -- "$vf" "$bc"; then
    echo "ci_compiler_patch.sh: $vf or $bc has local changes; start from a clean tree" >&2
    exit 1
fi

{
    echo "# sfpi trial $tag"
    echo
    echo '		#######################################'
    echo '		###   NOT A RELEASE, DO NOT DEPLOY  ###'
    echo '		#######################################'
    echo
    echo "# CI-only branch of an LLK 2.0 regen: kernels build with the prerelease $tag"
    echo "# (${repo}/releases/tag/${tag})${note:+. $note}"
    echo
    echo "sfpi_repo='$repo'"
    echo "sfpi_version='$tag'"
    echo "sfpi_base=''"
    echo "sfpi_build=''"
    echo "sfpi_hashtype='sha256'"
    echo "sfpi_x86_64_debian_txz_hash='$txz'"
    [[ -n $deb ]] && echo "sfpi_x86_64_debian_deb_hash='$deb'"
} > "$vf"

python3 - "$bc" "$flags" "$tag" <<'PY'
import sys
path, flags, tag = sys.argv[1:]
src = open(path).read()
anchor = '"-ftt-no-dyninit "\n'
if src.count(anchor) != 1:
    sys.exit(f"ci_compiler_patch.sh: expected one '-ftt-no-dyninit ' line in {path}")
indent = src[: src.index(anchor)].rsplit("\n", 1)[1]
block = (
    f"{indent}// CI-ONLY BRANCH (LLK 2.0 regen, not for a PR): tt_metal/sfpi-version points at the prerelease\n"
    f"{indent}// {tag}. Its compiler needs these kernel flags (pattern of commit 59dc363cb5); the stock\n"
    f"{indent}// compiler does not know them.\n"
    f'{indent}"{flags} "\n'
)
pos = src.index(anchor) + len(anchor)
open(path, "w").write(src[:pos] + block + src[pos:])
PY

# The patched sfpi-version must still parse.
bash tt_metal/sfpi-info.sh SHELL txz | grep -q "^sfpi_hash='$txz'" \
    || { echo "ci_compiler_patch.sh: tt_metal/sfpi-info.sh does not read the new hash back" >&2; exit 1; }

git --no-pager diff -- "$vf" "$bc"
if [[ -n $branch ]]; then
    git switch -c "$branch"
    git add "$vf" "$bc"
    git commit -q -m "[LLK 2.0 regen] infra: CI-only: build kernels with the SFPI prerelease $tag" \
        -m "tt_metal/sfpi-version points at ${repo}/releases/tag/${tag}; the kernel build passes $flags (pattern of 59dc363cb5). Not for a PR."
    echo "ci_compiler_patch.sh: committed on $branch (not pushed)"
else
    echo "ci_compiler_patch.sh: dry run: $tree patched, nothing committed"
fi
