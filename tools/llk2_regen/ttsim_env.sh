#!/usr/bin/env bash
# Usage: source tools/llk2_regen/ttsim_env.sh <bh|bh_perf|bh_x2|bh_x4|bh_x4_perf>   # export the ttsim env into this shell
#        tools/llk2_regen/ttsim_env.sh <config> -- <cmd> [args...]                   # run one command under ttsim
#        tools/llk2_regen/ttsim_env.sh <config>                                      # print the exports (for eval)
#
# Points tt-metal at a ttsim-private build (libttsim.so) with the env CI's setup-ttsim action sets for sim_* SKUs
# (.github/actions/setup-ttsim/action.yml): TT_METAL_SIMULATOR(_HOME), slow dispatch, SFPLOADMACRO off, ARCH_NAME.
#   bh          single Blackhole chip, functional (CI SKU sim_bh_p150)
#   bh_perf     single chip, ttsim-perf timing model: device-profiler cycles are ESTIMATED, not silicon
#   bh_x2       P300, 2 chips (sim_bh_p300)
#   bh_x4       QuietBox 2, 4 chips, 2x2 (sim_bh_quietbox_2)
#   bh_x4_perf  QuietBox 2 with the timing model
# The library is TTSIM_OUT/<config>/libttsim.so. TTSIM_OUT defaults to
# $REGEN_DATA/$REGEN_RUN/ttsim/src/src/_out (the make.py output of the run's ttsim build); set TTSIM_OUT or
# TT_METAL_SIMULATOR yourself to use another build.
# Slow dispatch is the default (ttsim's recommended mode). TTSIM_FAST_DISPATCH=1 leaves it off (unsets
# TT_METAL_SLOW_DISPATCH_MODE): needed for anything with a sub-device manager (ring SDPA, CCLManager-driven model code).
# TT_METAL_CACHE is kept if set; otherwise it defaults to /localdev/$USER/cache/tt-metal-ttsim (never share a JIT
# cache across compilers: set your own when you switch compilers).
# Nothing here touches the board: ttsim opens no /dev/tenstorrent device.

_ttsim_usage() { sed -n '2,4p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; }

_ttsim_main() {
    local cfg="${1:-}"
    case "$cfg" in
        bh|bh_perf|bh_x2|bh_x4|bh_x4_perf) ;;
        *) _ttsim_usage; return 2 ;;
    esac
    local data="${REGEN_DATA:-/localdev/$USER/llk2-regen-data}"
    local run="${REGEN_RUN:-wan22_t2v_qb2-20261211-2106}"
    local out="${TTSIM_OUT:-$data/$run/ttsim/src/src/_out}"
    local so="$out/$cfg/libttsim.so"
    if [[ ! -f "$so" ]]; then
        echo "ttsim_env: $so not found (build it: cd <ttsim-private>; ./make.py src/_out/$cfg/libttsim.so)" >&2
        return 1
    fi
    if [[ -f "$out/$cfg/soc_descriptor.yaml" ]]; then
        echo "ttsim_env: warning: $out/$cfg/soc_descriptor.yaml overrides the built-in BH descriptor; delete it" >&2
    fi
    _TTSIM_EXPORTS=(
        "TT_METAL_SIMULATOR=$so"
        "TT_METAL_SIMULATOR_HOME=$out/$cfg"
        "TT_METAL_DISABLE_SFPLOADMACRO=1"
        "ARCH_NAME=blackhole"
        "TT_METAL_CACHE=${TT_METAL_CACHE:-/localdev/$USER/cache/tt-metal-ttsim}"
        "TTSIM_CONFIG=$cfg"
    )
    if [[ "${TTSIM_FAST_DISPATCH:-0}" == "1" ]]; then
        _TTSIM_UNSET=(TT_METAL_SLOW_DISPATCH_MODE)
    else
        _TTSIM_UNSET=()
        _TTSIM_EXPORTS+=("TT_METAL_SLOW_DISPATCH_MODE=1")
    fi
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    # sourced
    if _ttsim_main "$@"; then
        for _kv in "${_TTSIM_EXPORTS[@]}"; do export "$_kv"; done
        for _kv in "${_TTSIM_UNSET[@]}"; do unset "$_kv"; done
        unset _kv _TTSIM_EXPORTS _TTSIM_UNSET
        echo "ttsim_env: $TTSIM_CONFIG -> $TT_METAL_SIMULATOR" >&2
    fi
else
    set -euo pipefail
    _ttsim_main "$@" || exit $?
    shift
    if [[ "${1:-}" == "--" ]]; then
        shift
        [[ $# -gt 0 ]] || { _ttsim_usage; exit 2; }
        exec env ${_TTSIM_UNSET[@]/#/-u } "${_TTSIM_EXPORTS[@]}" "$@"
    fi
    [[ $# -eq 0 ]] || { _ttsim_usage; exit 2; }
    for _kv in "${_TTSIM_UNSET[@]}"; do printf 'unset %s\n' "$_kv"; done
    for _kv in "${_TTSIM_EXPORTS[@]}"; do printf 'export %q\n' "$_kv"; done
fi
