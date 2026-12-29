#!/usr/bin/env bash
# Inter-domain suites on one Blackhole Galaxy: two domains of half the Galaxy each, a long-edge tray pair apiece.
#   run_inter_domain_galaxy.sh [split] [relaying] [passthrough]     (all three without arguments)
# split: dual_2x4 domains (two 2x4 meshes each, VC1) with equal and mismatched packet sizes, down to pieces smaller
#   than the header. relaying: RelayingPlanes on dual_2x4, aux routers on the Galaxy's own 4-link sides (scenario 3,
#   with a short final piece) and plane 1 down (scenarios 1 and 2), each splitting. passthrough: VC1 pass-through on
#   quad_1x4 and mixed_2x4_1x4_1x4, on long-edge domains and then on short-edge ones.
# The device lists come from galaxy_layout.py, checked against the Galaxy's links first. Every case is one
# run_inter_domain_sanity.sh job with its logs in $OUT/<case>; $OUT/summary.txt has a line per case. A failed bring-up
# leaves ethernet cores stuck until the Galaxy is reset, so the run stops at the first failure.
# OUT: the results directory (a new temporary one otherwise). TIMEOUT: each case's job timeout (default 600 s).
set -u
: "${TT_METAL_HOME:?}"
DIR=$TT_METAL_HOME/tests/tt_metal/tt_fabric/inter_domain
MGDS=$DIR/mesh_graph_descriptors
SUITES=("$@")
(( ${#SUITES[@]} )) || SUITES=(split relaying passthrough)
for s in "${SUITES[@]}"; do
    [[ $s == split || $s == relaying || $s == passthrough ]] || { echo "unknown suite $s" >&2; exit 2; }
done

ROOT=${OUT:-$(mktemp -d)}
mkdir -p "$ROOT/map"
SUMMARY=$ROOT/summary.txt
: > "$SUMMARY"
note() { echo "$*" | tee -a "$SUMMARY"; }
export TIMEOUT=${TIMEOUT:-600}

"$TT_METAL_HOME/build/tools/umd/topology" -f "$ROOT/map/cluster_desc.yaml" > "$ROOT/map/topology.log" 2>&1 || {
    note "STOP: the UMD topology tool failed, see $ROOT/map/topology.log"
    exit 1
}
# layout (long edge) or layout/short -> "devices A devices B", after checking the Galaxy's links for it
declare -A LISTS
for key in dual_2x4 quad_1x4 mixed_2x4_1x4_1x4 quad_1x4/short mixed_2x4_1x4_1x4/short; do
    edge=long
    [[ $key == */short ]] && edge=short
    if ! out=$(python3 "$DIR/galaxy_layout.py" "$ROOT/map/cluster_desc.yaml" "${key%/short}" "$edge" 2>> "$SUMMARY"); then
        note "STOP: $key: this Galaxy's links don't match (see MISSING above)"
        exit 1
    fi
    read -r rev a b <<< "$out"
    LISTS[$key]="$a $b"
done
note "$(hostname): Galaxy Rev $rev; suites: ${SUITES[*]}"

BW="chips=all;eth=all;erisc=all;stats=BANDWIDTH"
# name layout[/short], with TEST, PAYLOAD_A, PAYLOAD_B, FUSED and the fabric knobs from the caller's environment
run() {
    local name=$1 key=$2 a b
    read -r a b <<< "${LISTS[$key]}"
    export OUT=$ROOT/$name
    mkdir -p "$OUT"
    local start=$SECONDS
    "$DIR/run_inter_domain_sanity.sh" "$a" "$b" "$MGDS/${key%/short}_domain.textproto" > "$OUT/run.log" 2>&1
    local rc=$?
    local up sync stuck split
    up=$(cat "$OUT"/d?.log | grep -c 'Fabric initialized on')
    sync=$(cat "$OUT"/d?.log | grep -c 'TT_THROW: Fabric Router Sync')
    stuck=$(cat "$OUT"/d?.log | grep -c 'waiting for active ethernet core')
    split=$(cat "$OUT"/d?.log |
        grep -o 'packets are [0-9]* B, this domain.s [0-9]* B: unicast writes over [0-9]* B of payload go as up to [0-9]* packets' |
        sort -u | tr '\n' ';')
    note "$name rc=$rc $((SECONDS - start))s fabric_up=$up router_sync_throws=$sync stuck_eth=$stuck split=[$split]"
    if (( rc != 0 )); then
        note "STOP: $name failed, logs in $OUT"
        tail -n 40 "$OUT/run.log"
        exit 1
    fi
}

for suite in "${SUITES[@]}"; do
    case $suite in
    split)
        TEST=Sanity run equal_Sanity dual_2x4
        PAYLOAD_B=1088 TEST=Sanity run split_a_to_b_Sanity dual_2x4
        PAYLOAD_A=1088 FUSED=1 TEST=AllPairs run split_b_to_a_fused_AllPairs dual_2x4
        PAYLOAD_A=1504 FUSED=1 TEST=Sanity run split_uneven_b_to_a_fused_Sanity dual_2x4
        PAYLOAD_A=2176 TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run split_b_to_a_AllAtOnce dual_2x4
        # pieces smaller than the header, within the peer's 4 VC2 receiver slots: 80 B as 32, 32 and 16 B
        PAYLOAD_A=80 PAYLOAD_B=32 TEST=AllPairs run small_80_to_32_AllPairs dual_2x4
        PAYLOAD_A=64 PAYLOAD_B=16 FUSED=1 TEST=AllPairs run small_64_to_16_fused_AllPairs dual_2x4
        PAYLOAD_A=256 PAYLOAD_B=64 FUSED=1 TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 \
            run small_256_to_64_fused_AllAtOnce dual_2x4
        ;;
    relaying)
        # scenario 3: the Galaxy's 4-link sides over 2 planes build aux routers; owner and aux routers each split
        TT_INTER_DOMAIN_AS_FOUND=1 TT_METAL_FABRIC_TELEMETRY="$BW" TEST=RelayingPlanes run aux_equal dual_2x4
        TT_INTER_DOMAIN_AS_FOUND=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_A=512 PAYLOAD_B=160 TEST=RelayingPlanes \
            run aux_split_512_to_160 dual_2x4
        # a short final piece: 4352 B as 4336 B and 16 B
        TT_INTER_DOMAIN_AS_FOUND=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_B=4336 FUSED=1 TEST=RelayingPlanes \
            run aux_short_final_fused dual_2x4
        TT_INTER_DOMAIN_AS_FOUND=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_A=80 PAYLOAD_B=32 TEST=RelayingPlanes \
            run aux_small_80_to_32 dual_2x4
        # scenarios 1 and 2: plane 1's links down, its routers relay into plane 0's link and scatter back; relay
        # senders split
        TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" TEST=RelayingPlanes \
            run relay_equal dual_2x4
        TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_A=512 PAYLOAD_B=160 \
            TEST=RelayingPlanes run relay_split_512_to_160 dual_2x4
        TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_A=160 PAYLOAD_B=512 FUSED=1 \
            TEST=RelayingPlanes run relay_split_160_to_512_fused dual_2x4
        ;;
    passthrough)
        # short-edge domains split the Galaxy the other way; each holds the A8-A8 pair (4 links on some Galaxies)
        for key in quad_1x4 mixed_2x4_1x4_1x4 quad_1x4/short mixed_2x4_1x4_1x4/short; do
            name=${key/\//_}
            TEST=Sanity run "${name}_Sanity" "$key"
            TEST=AllPairs run "${name}_AllPairs" "$key"
            TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run "${name}_AllAtOnce" "$key"
        done
        ;;
    esac
done
note "ALL PASSED"
