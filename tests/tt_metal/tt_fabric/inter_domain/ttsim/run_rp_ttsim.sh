#!/usr/bin/env bash
# Inter-domain routing-plane mismatch (#65595) on ttsim: two domains as tt-metal processes (one per mesh) attached to
# ONE simulation host. A fresh host per case (a simulator error ends the host).
#   TTSIM_LIB=<libttsim_bh_x32.so> RUNS="base_sanity relay_chip" bash run_rp_ttsim.sh            # scenarios 1/2
#   TTSIM_LIB=<rp build> RUNS="s34_sanity s34_aux s34_down1 s34_down123" bash run_rp_ttsim.sh     # scenarios 1-4, Z
# Stock bh_x32 (an 8x4 torus, 2 links per neighbour) has no aux links and no Z ports, so it carries scenarios 1/2
# only. The s34_* cases need ttsim built with gen_rp_topology.py's peer table (see there).
set -u
: "${TT_METAL_HOME:?}" "${TTSIM_LIB:?set TTSIM_LIB to a libttsim .so}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$TT_METAL_HOME" || exit 1
export TT_METAL_RUNTIME_ROOT=${TT_METAL_RUNTIME_ROOT:-$TT_METAL_HOME} ARCH_NAME=blackhole
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_SIMULATOR_MULTI_ERISC=1  # inter-domain routers run on both ERISCs
export TT_METAL_OPERATION_TIMEOUT_SECONDS=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-0}
export TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS=${TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS:-900000}
ROOT=${ROOT:-$(mktemp -d)}
mkdir -p "$ROOT"
SUM=$ROOT/summary.txt
echo "tree=$PWD $(git log -1 --format='%h') sim=$TTSIM_LIB out=$ROOT" | tee "$SUM"

D=tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors
S=tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh
BW="chips=all;eth=all;erisc=all;stats=BANDWIDTH"

run() {  # name test devicesA devicesB mgd1 mgd2 [VAR=value ...]
    local name=$1 test=$2 a=$3 b=$4 mgd1=$5 mgd2=$6
    shift 6
    local out=$ROOT/$name start=$(date +%s) simdir
    simdir=$(bash "$HERE/sim_host.sh" start "$out.host.log") || { echo "=== $name: no sim host" | tee -a "$SUM"; return 1; }
    env TT_METAL_SIMULATOR=$simdir TIMEOUT=${TIMEOUT:-3600} MGD_1=$D/$mgd1 MGD_2=$D/$mgd2 "$@" TEST=$test OUT=$out \
        bash $S "$a" "$b" "$D/$mgd1" > "$out.log" 2>&1
    local rc=$?
    bash "$HERE/sim_host.sh" stop "$simdir"
    {
        echo "=== $name: $test A=$a B=$b env: $* -> rc=$rc $(($(date +%s) - start))s"
        grep -a "ERROR" "$out.host.log" | head -3
        sed 's/\x1b\[[0-9;]*m//g' "$out"/d*.log 2>/dev/null |
            grep -ahE "checked [0-9]+ sends|aux chan|probe into|PASSED|FAILED|Failure|TT_FATAL|TT_THROW" |
            sed 's/.*| //; s/ (test_inter_domain.*//' | sort | uniq -c | sort -rn | head -40
    } | tee -a "$SUM"
    return $rc
}

# stock bh_x32: its halves (trays 1+4 / 2+3) are 2x8 cylinders, so one_2x8 (silicon's one_4x4 doesn't embed)
HALF_A=0,1,2,3,4,5,6,7,24,25,26,27,28,29,30,31
HALF_B=8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
DUAL_A=0,1,2,3,4,5,6,7:24,25,26,27,28,29,30,31  # dual_2x4: a mesh per tray
DUAL_B=8,9,10,11,12,13,14,15:16,17,18,19,20,21,22,23
# gen_rp_topology.py's system: domain A = 4x4 + 2x4 meshes (VC1; Z aux on the 4x4's interior chips), B = two 1x4s
RP_A=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15:16,17,18,19,20,21,22,23
RP_B=24,25,26,27:28,29,30,31

fail=0
for r in ${RUNS:-base_sanity relay_chip vc1_sanity vc1_relay}; do
    case $r in
        base_sanity)        run $r Sanity "$HALF_A" "$HALF_B" one_2x8_domain.textproto one_2x8_domain.textproto ;;
        base_allatonce)     run $r AllAtOnce "$HALF_A" "$HALF_B" one_2x8_domain.textproto one_2x8_domain.textproto ;;
        base_allatonce_tel) run $r AllAtOnce "$HALF_A" "$HALF_B" one_2x8_domain.textproto one_2x8_domain.textproto TT_METAL_FABRIC_TELEMETRY=1 ;;
        relay_chip)         run $r RelayingPlanes "$HALF_A" "$HALF_B" one_2x8_domain.textproto one_2x8_domain.textproto TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" ;;
        vc1_sanity)         run $r Sanity "$DUAL_A" "$DUAL_B" dual_2x4_domain.textproto dual_2x4_domain.textproto ;;
        vc1_relay)          run $r RelayingPlanes "$DUAL_A" "$DUAL_B" dual_2x4_domain.textproto dual_2x4_domain.textproto TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" ;;
        s34_sanity)         run $r Sanity "$RP_A" "$RP_B" mixed_4x4_2x4_domain.textproto dual_1x4_domain.textproto ;;
        # the topology as found: cardinal aux on both domains, Z aux on domain A (scenarios 3 + 4, both directions)
        s34_aux)            run $r RelayingPlanes "$RP_A" "$RP_B" mixed_4x4_2x4_domain.textproto dual_1x4_domain.textproto TT_INTER_DOMAIN_AS_FOUND=1 TT_METAL_FABRIC_TELEMETRY="$BW" ;;
        # plane 1 down (scenarios 1/2), Z sides included; a 4-link side keeps an aux router
        s34_down1)          run $r RelayingPlanes "$RP_A" "$RP_B" mixed_4x4_2x4_domain.textproto dual_1x4_domain.textproto TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" ;;
        # planes 1-3 down: a 4-link side (Z or cardinal) keeps one live link, so plane 1 relays (scenario 1 on Z)
        s34_down123)        run $r RelayingPlanes "$RP_A" "$RP_B" mixed_4x4_2x4_domain.textproto dual_1x4_domain.textproto TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1,2,3 TT_METAL_FABRIC_TELEMETRY="$BW" ;;
        *) echo "unknown run $r" | tee -a "$SUM"; false ;;
    esac || fail=1
done
echo "done: $SUM"
exit $fail
