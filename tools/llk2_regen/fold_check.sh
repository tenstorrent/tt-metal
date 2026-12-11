#!/usr/bin/env bash
# Usage: fold_check.sh [--min N] DIR...
#
# Wrong-fold check for kernels built with Ivan's compiler (knowledge/compiler.md): greps every rvtt_config
# RTL dump under DIR... for 'FOLD     rwc-folded .* ttreplay_record_int'. Exit 0 when no dump has a hit,
# 1 when one has (the hits are printed: a miscompile risk, not a style issue), 2 when fewer than N
# (default 1) dumps were found: a check that saw no dumps passed nothing.
#
# Getting the dumps: the JIT links kernels with LTO, so the rvtt_config pass runs at the link, and the
# dump lands next to the ELF as <elf>.ltrans0.ltrans.<n>r.rvtt_config in the kernel's JIT dir. The
# compiler shim adds -fdump-rtl-rvtt_config to every compile and link when REGEN_FOLD_DUMP=1:
#   eval "$(tools/llk2_regen/compiler_env.sh ivan --cache-tag mypiece --fold-dump)"   # own cache dir
#   <run the op / test>                                    # kernels must really compile (cold cache)
#   tools/llk2_regen/fold_check.sh "$TT_METAL_CACHE"
# A kernel taken from the JIT cache is not relinked and leaves no new dump, so use the --fold-dump
# cache (it keeps the dumps of every kernel it compiled) or a fresh one.

set -uo pipefail
min=1
dirs=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --min) min=$2; shift ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) dirs+=("$1") ;;
    esac
    shift
done
[[ ${#dirs[@]} -gt 0 ]] || { echo "usage: fold_check.sh [--min N] DIR..." >&2; exit 2; }

pattern='FOLD     rwc-folded .* ttreplay_record_int'
list=$(mktemp)
trap 'rm -f "$list"' EXIT
find "${dirs[@]}" -type f -name '*rvtt_config' -print0 > "$list"
n=$(tr -cd '\0' < "$list" | wc -c)
if [[ $n -lt $min ]]; then
    echo "fold_check: FAIL: $n rvtt_config dumps under ${dirs[*]} (need >= $min); nothing was checked" >&2
    exit 2
fi
hits=$(xargs -0 -r grep -H -E "$pattern" < "$list")
kernels=$(xargs -0 -r -n1 dirname < "$list" | sort -u | wc -l)
if [[ -n $hits ]]; then
    echo "$hits"
    echo "fold_check: FAIL: $(wc -l <<< "$hits") wrong-fold hits in $n dumps ($kernels build dirs)" >&2
    exit 1
fi
echo "fold_check: PASS: no 'FOLD rwc-folded ... ttreplay_record_int' in $n rvtt_config dumps ($kernels build dirs)"
