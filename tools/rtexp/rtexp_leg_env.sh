# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# CI-ONLY (LLK 2.0 rtexp, not for merge). Sourced. The configs of one build of the rtexp combined tree:
#   base1  baseline 1.0 = f71aabd8dc's 1.0: ring Q chunk 128, fused AG+MM and MM+RS off, TT_LLK2=0
#   base2  baseline 2.0 = f71aabd8dc's 2.0: the same with TT_LLK2=1
#   c1     combined 1.0: the tree's defaults (Q chunk 256, fused AG+MM and MM+RS on), TT_LLK2=0
#   c2on   combined 2.0, LoFi P x V on (the tree's default 2.0 ring kernel at Q chunk 256), TT_LLK2=1
#   c2off  combined 2.0, LoFi off: LLK2_SDPA_DEFINES=LLK2_SDPA_NO_Q8_TUNE, TT_LLK2=1
# rtexp_leg_env CFG CMD...: run CMD with exactly that config's switches (every other switch unset).
# rtexp_leg_label CFG: the leg label, <config name>-<compiler> (compiler from tt_metal/sfpi-version: ivan or stock).
C=stock
if grep -q 0b10-ivan-rebuild tt_metal/sfpi-version; then C=ivan; fi

rtexp_compiler_banner() {
    local g
    for g in runtime/sfpi/compiler/bin/riscv-tt-elf-g++ /opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++; do
        if [ -x "$g" ]; then echo "REGEN_COMPILER $C $g: $("$g" --version | head -n 1)"; fi
    done
}

rtexp_leg_label() {
    case $1 in
        base1) echo "base-llk1-$C" ;;
        base2) echo "base-llk2-$C" ;;
        c1) echo "comb-llk1-$C" ;;
        c2on) echo "comb-llk2-lofi-$C" ;;
        c2off) echo "comb-llk2-nolofi-$C" ;;
        *) echo "unknown-config-$1" ; return 1 ;;
    esac
}

rtexp_leg_env() {
    local cfg=$1
    shift
    local -a sw
    case $cfg in
        base1) sw=(TT_LLK2=0 WAN_RING_Q_CHUNK=128 WAN_LINEAR_FUSED_AGMM=0 WAN_LINEAR_FUSED_MMRS=0) ;;
        base2) sw=(TT_LLK2=1 WAN_RING_Q_CHUNK=128 WAN_LINEAR_FUSED_AGMM=0 WAN_LINEAR_FUSED_MMRS=0) ;;
        c1) sw=(TT_LLK2=0) ;;
        c2on) sw=(TT_LLK2=1) ;;
        c2off) sw=(TT_LLK2=1 LLK2_SDPA_DEFINES=LLK2_SDPA_NO_Q8_TUNE) ;;
        *) echo "unknown config $cfg" >&2; return 2 ;;
    esac
    env -u TT_LLK2 -u WAN_RING_Q_CHUNK -u WAN_LINEAR_FUSED_AGMM -u WAN_LINEAR_FUSED_MMRS -u WAN_LINEAR_FSDP_AGMM \
        -u LLK2_SDPA_DEFINES -u LLK2_SDPA_L_MATMUL -u WAN_MMRS -u WAN_AGMM_QKV -u WAN_AGMM_OUT1 -u WAN_AGMM_Q2 \
        -u WAN_AGMM_OUT2 -u WAN_AGMM_FF1 -u TT_LLK2_KEEP_1_0 "${sw[@]}" "$@"
}
