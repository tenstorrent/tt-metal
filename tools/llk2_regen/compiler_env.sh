#!/usr/bin/env bash
# Usage: compiler_env.sh <ivan|stock|ivan-head> [--setup] [--tt-metal DIR] [--build-dir DIR]
#                        [--compilers-dir DIR] [--cache-tag TAG] [--extra-flags "FLAGS"] [--fold-dump]
#
# Selects the SFPI compiler the tt-metal JIT builds kernels with, without touching any tt-metal tree.
#   eval "$(tools/llk2_regen/compiler_env.sh ivan --cache-tag mypiece)"     # or: source it with the same args
# prints (or, when sourced, exports) TT_METAL_SFPI_PATH, SFPI_EXTRA_FLAGS, TT_METAL_CACHE and REGEN_COMPILER.
#
# Each compiler gets a shim root <compilers-dir>/shims/<name>/ that TT_METAL_SFPI_PATH points at:
#   compiler/bin/riscv-tt-elf-g++  wrapper: appends $SFPI_EXTRA_FLAGS (and -fdump-rtl-rvtt_config when
#                                  REGEN_FOLD_DUMP=1) and swaps the Blackhole runtime objects
#                                  (<root>/runtime/hw/lib/blackhole/*.o, LTO objects) for copies rebuilt
#                                  with this compiler, then execs the real g++
#   include -> the real SFPI include dir
#   lib/<key>/blackhole/*.o        runtime objects rebuilt with this compiler, one set per tt-metal tree
#                                  (<key> = sha1 of the tree's real path; see lib/roots.txt)
#   shim.conf                      the real root, default flags, whether the fold dump is supported
# So several agents can use different compilers at once: nothing in a tt-metal tree is swapped. The JIT
# build key does not cover the compiler or SFPI_EXTRA_FLAGS, so TT_METAL_CACHE is per compiler and per
# flag set: /localdev/pmilenkovic/cache/tt-metal-<tag>-<name>[-x<sha8 of extra flags>][-folddump].
#
# --setup (once per compiler and per tt-metal tree, and again after that tree is rebuilt) writes the shim
# and rebuilds noc.o, substitutes.o, tdma_xmov.o and tmu-crt0.o with the real g++ and exactly the
# command the tree's build used (taken from <build-dir>/build.ninja). The wrapper refuses to link
# against a tree it has no objects for, or whose own objects are newer than the rebuilt ones.
#
# Compilers (real roots under --compilers-dir, default $REGEN_COMPILERS_DIR or
# $REGEN_DATA/$REGEN_RUN_ID/compilers):
#   stock      sfpi-8.5.0/                (tt_metal/sfpi-version pin)
#   ivan       ivan-0b10-rebuild/sfpi/    (ncvetkovicTT/sfpi prerelease 0b10-ivan-rebuild)
#   ivan-head  ivan-head/sfpi/            (Ivan's ivan/llk-0b10 head merged onto sfpi-gcc 7.93)
# Default SFPI_EXTRA_FLAGS: ivan, ivan-head: the CI flags of tt-metal 59dc363cb5 that the compiler
# accepts (-mno-tt-tensix-dead-config-exit -fdisable-tree-rvtt_version); stock: none.
# --extra-flags adds to those. Never set TT_METAL_CCACHE_KERNEL_SUPPORT with this (ccache does not
# see SFPI_EXTRA_FLAGS); the env unsets it.

_ce_main() {
    local name="" setup=0 tree="" build_dir="" cdir="" tag="${REGEN_CACHE_TAG:-regen}" add_flags="" fold=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            ivan|stock|ivan-head) name=$1 ;;
            --setup) setup=1 ;;
            --tt-metal) tree=$2; shift ;;
            --build-dir) build_dir=$2; shift ;;
            --compilers-dir) cdir=$2; shift ;;
            --cache-tag) tag=$2; shift ;;
            --extra-flags) add_flags=$2; shift ;;
            --fold-dump) fold=1 ;;
            -h|--help) sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; return 0 ;;
            *) echo "compiler_env.sh: unknown argument '$1'" >&2; return 2 ;;
        esac
        shift
    done
    [[ -n $name ]] || { echo "compiler_env.sh: name a compiler: ivan, stock or ivan-head" >&2; return 2; }
    if [[ -z $cdir ]]; then
        if [[ -n ${REGEN_COMPILERS_DIR:-} ]]; then cdir=$REGEN_COMPILERS_DIR
        elif [[ -n ${REGEN_DATA:-} && -n ${REGEN_RUN_ID:-} ]]; then cdir=$REGEN_DATA/$REGEN_RUN_ID/compilers
        else echo "compiler_env.sh: set --compilers-dir, REGEN_COMPILERS_DIR or REGEN_DATA+REGEN_RUN_ID" >&2; return 2
        fi
    fi
    local real
    case $name in
        stock) real=$cdir/sfpi-8.5.0 ;;
        ivan) real=$cdir/ivan-0b10-rebuild/sfpi ;;
        ivan-head) real=$cdir/ivan-head/sfpi ;;
    esac
    local gxx=$real/compiler/bin/riscv-tt-elf-g++
    [[ -x $gxx ]] || { echo "compiler_env.sh: no compiler at $gxx" >&2; return 1; }
    local shim=$cdir/shims/$name

    if [[ $setup == 1 ]]; then
        _ce_setup "$name" "$real" "$shim" "$tree" "$build_dir" || return 1
    fi
    [[ -f $shim/shim.conf ]] || { echo "compiler_env.sh: no shim for $name; run it with --setup --tt-metal <tree>" >&2; return 1; }
    local default_flags
    default_flags=$(sed -n 's/^default_flags=//p' "$shim/shim.conf")
    local flags="$default_flags${add_flags:+ $add_flags}"
    flags="${flags# }"
    local cache=/localdev/pmilenkovic/cache/tt-metal-$tag-$name
    [[ -n $add_flags ]] && cache+=-x$(printf %s "$flags" | sha1sum | cut -c1-8)
    if [[ $fold == 1 ]]; then
        grep -q '^fold_dump=1' "$shim/shim.conf" || { echo "compiler_env.sh: $name has no rvtt_config pass; no fold dump" >&2; return 1; }
        cache+=-folddump
    fi
    local lines=(
        "export REGEN_COMPILER=$name"
        "export TT_METAL_SFPI_PATH=$shim"
        "export SFPI_EXTRA_FLAGS='$flags'"
        "export TT_METAL_CACHE=$cache"
        "unset TT_METAL_CCACHE_KERNEL_SUPPORT"
    )
    if [[ $fold == 1 ]]; then lines+=("export REGEN_FOLD_DUMP=1"); else lines+=("unset REGEN_FOLD_DUMP"); fi
    if [[ ${_CE_SOURCED:-0} == 1 ]]; then
        local l; for l in "${lines[@]}"; do eval "$l"; done
        mkdir -p "$cache"
    else
        printf '%s\n' "${lines[@]}"
        mkdir -p "$cache"
    fi
}

_ce_setup() {
    local name=$1 real=$2 shim=$3 tree=$4 build_dir=$5
    local gxx=$real/compiler/bin/riscv-tt-elf-g++
    [[ -n $tree ]] || tree=${TT_METAL_HOME:-}
    [[ -n $tree && -d $tree/tt_metal ]] || { echo "compiler_env.sh --setup: --tt-metal <built tt-metal tree> needed" >&2; return 2; }
    tree=$(realpath "$tree")
    [[ -n $build_dir ]] || build_dir=$tree/build
    local ninja=$build_dir/build.ninja
    [[ -f $ninja ]] || { echo "compiler_env.sh --setup: no $ninja (is $tree built?)" >&2; return 1; }
    mkdir -p "$shim/compiler/bin" "$shim/lib"
    ln -sfn "$real/include" "$shim/include"

    # Which of the CI flags and the fold dump does this compiler accept?
    local probe; probe=$(mktemp -d "${TMPDIR:-/tmp}/ce-probe.XXXXXX")
    echo 'int f(int x) { return x + 1; }' > "$probe/p.cc"
    local default_flags="" f
    if [[ $name != stock ]]; then
        for f in -mno-tt-tensix-dead-config-exit -fdisable-tree-rvtt_version; do
            if (cd "$probe" && "$gxx" -mcpu=tt-bh-tensix -O2 -Werror -c p.cc -o p.o $f) >/dev/null 2>&1; then
                default_flags+="${default_flags:+ }$f"
            else
                echo "compiler_env.sh: $name does not accept $f; left out of the default flags" >&2
            fi
        done
    fi
    local fold_dump=0
    if (cd "$probe" && "$gxx" -mcpu=tt-bh-tensix -O2 -c p.cc -o p.o -fdump-rtl-rvtt_config) >/dev/null 2>&1 \
        && ls "$probe"/*rvtt_config >/dev/null 2>&1; then
        fold_dump=1
    fi
    rm -rf "$probe"

    # Rebuild the Blackhole runtime objects with exactly the tree's build command, our g++ and our output dir.
    local key; key=$(printf %s "$tree" | sha1sum | cut -c1-12)
    local objdir=$shim/lib/$key/blackhole
    mkdir -p "$objdir"
    python3 - "$ninja" "$gxx" "$objdir" "$tree" <<'PY' || return 1
import re, shlex, subprocess, sys
ninja, gxx, objdir, tree = sys.argv[1:]
want = ["noc.o", "substitutes.o", "tdma_xmov.o", "tmu-crt0.o"]
text = open(ninja).read().replace("$\n", "")
cmds = {}
for line in text.splitlines():
    line = line.strip()
    if not line.startswith("COMMAND = ") or "runtime/hw/lib/blackhole/" not in line or "riscv-tt-elf-g++" not in line:
        continue
    # the custom command is "cd <dir> && cmake -E make_directory ... && <g++> ... -c -o <out> <src>"
    for part in line[len("COMMAND = "):].split(" && "):
        toks = shlex.split(part)
        if toks and toks[0].endswith("riscv-tt-elf-g++") and "-o" in toks:
            out = toks[toks.index("-o") + 1]
            obj = out.rsplit("/", 1)[-1]
            if out.endswith("runtime/hw/lib/blackhole/" + obj) and obj in want:
                cwd = None
                m = re.match(r"cd (\S+) ", line[len("COMMAND = "):])
                if m:
                    cwd = m.group(1)
                cmds[obj] = (toks, cwd)
missing = [o for o in want if o not in cmds]
if missing:
    sys.exit(f"compiler_env.sh: build.ninja has no command for {missing}")
for obj, (toks, cwd) in sorted(cmds.items()):
    toks = [gxx] + toks[1:]
    toks[toks.index("-o") + 1] = f"{objdir}/{obj}"
    print(f"  rebuild {obj}", file=sys.stderr)
    r = subprocess.run(toks, cwd=cwd)
    if r.returncode:
        sys.exit(f"compiler_env.sh: rebuilding {obj} failed: {shlex.join(toks)}")
    with open(f"{objdir}/{obj}.cmd", "w") as f:
        f.write(shlex.join(toks) + "\n")
PY
    touch "$objdir"/*.o
    grep -v " $tree\$" "$shim/lib/roots.txt" 2>/dev/null > "$shim/lib/roots.txt.new"
    echo "$key $tree" >> "$shim/lib/roots.txt.new"
    mv "$shim/lib/roots.txt.new" "$shim/lib/roots.txt"

    cat > "$shim/shim.conf" <<EOF
name=$name
real=$real
default_flags=$default_flags
fold_dump=$fold_dump
version=$("$gxx" --version | head -1)
EOF
    local wrapper=$shim/compiler/bin/riscv-tt-elf-g++
    cat > "$wrapper.new" <<EOF
#!/usr/bin/env bash
# riscv-tt-elf-g++ shim for compiler '$name', written by tools/llk2_regen/compiler_env.sh --setup.
# Appends \$SFPI_EXTRA_FLAGS (and -fdump-rtl-rvtt_config when REGEN_FOLD_DUMP=1), swaps the Blackhole
# runtime objects for ones rebuilt with this compiler, and execs the real g++.
real=$gxx
shim=$shim
fold_dump=$fold_dump
EOF
    cat >> "$wrapper.new" <<'EOF'
args=()
for a in "$@"; do
    if [[ $a == */runtime/hw/lib/blackhole/*.o ]]; then
        # Resolve symlinks (e.g. a jit_root.sh root whose runtime/ links to the base's) to the tree that built it.
        root=$(realpath -m "$a"); root=${root%/runtime/hw/lib/blackhole/*}
        key=$(printf %s "$root" | sha1sum | cut -c1-12)
        obj=$shim/lib/$key/blackhole/${a##*/}
        if [[ ! -f $obj ]]; then
            echo "riscv-tt-elf-g++ shim: no ${a##*/} rebuilt for $root; run compiler_env.sh <name> --setup --tt-metal $root" >&2
            exit 1
        fi
        if [[ -f $a && $a -nt $obj ]]; then
            echo "riscv-tt-elf-g++ shim: $a is newer than $obj (tree rebuilt?); run compiler_env.sh <name> --setup --tt-metal $root" >&2
            exit 1
        fi
        a=$obj
    fi
    args+=("$a")
done
extra=()
[[ -n ${SFPI_EXTRA_FLAGS:-} ]] && read -r -a extra <<< "$SFPI_EXTRA_FLAGS"
if [[ ${REGEN_FOLD_DUMP:-} == 1 ]]; then
    [[ $fold_dump == 1 ]] || { echo "riscv-tt-elf-g++ shim: REGEN_FOLD_DUMP=1 but this compiler has no rvtt_config pass" >&2; exit 1; }
    extra+=(-fdump-rtl-rvtt_config)
fi
exec "$real" "${args[@]}" "${extra[@]}"
EOF
    chmod +x "$wrapper.new"
    mv "$wrapper.new" "$wrapper"
    echo "compiler_env.sh: shim $shim ready for $tree (objects in $objdir; default flags: '${default_flags}'; fold dump: $fold_dump)" >&2
}

if (return 0 2>/dev/null); then
    _CE_SOURCED=1 _ce_main "$@"
else
    set -o pipefail
    _ce_main "$@"
fi
