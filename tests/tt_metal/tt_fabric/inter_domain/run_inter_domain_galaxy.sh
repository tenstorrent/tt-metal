#!/usr/bin/env bash
# Inter-domain suites on one Blackhole Galaxy: two domains of half the Galaxy each, a long-edge tray pair apiece.
#   run_inter_domain_galaxy.sh [split] [relaying] [passthrough]     (all three without arguments)
# split: dual_2x4 domains (two 2x4 meshes each, VC1) with equal and mismatched packet sizes, down to pieces smaller
#   than the header. relaying: RelayingPlanes on dual_2x4, aux routers on the Galaxy's own 4-link sides (scenario 3,
#   with a short final piece) and plane 1 down (scenarios 1 and 2), each splitting. passthrough: VC1 pass-through on
#   quad_1x4 and mixed_2x4_1x4_1x4.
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
    [[ $s == split || $s == relaying || $s == passthrough || $s == debug ]] || { echo "unknown suite $s" >&2; exit 2; }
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
# layout -> "devices A devices B", after checking the Galaxy's links for it
declare -A LISTS
for layout in dual_2x4 quad_1x4 mixed_2x4_1x4_1x4; do
    if ! out=$(python3 "$DIR/galaxy_layout.py" "$ROOT/map/cluster_desc.yaml" "$layout" 2>> "$SUMMARY"); then
        note "STOP: $layout: this Galaxy's links don't match (see MISSING above)"
        exit 1
    fi
    read -r rev a b <<< "$out"
    LISTS[$layout]="$a $b"
done
note "$(hostname): Galaxy Rev $rev, long-edge domains; suites: ${SUITES[*]}"

BW="chips=all;eth=all;erisc=all;stats=BANDWIDTH"
# name layout, with TEST, PAYLOAD_A, PAYLOAD_B, FUSED and the fabric knobs from the caller's environment
run() {
    local name=$1 layout=$2 a b
    read -r a b <<< "${LISTS[$layout]}"
    export OUT=$ROOT/$name
    mkdir -p "$OUT"
    local start=$SECONDS
    "$DIR/run_inter_domain_sanity.sh" "$a" "$b" "$MGDS/${layout}_domain.textproto" > "$OUT/run.log" 2>&1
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
        grep -HE 'TT_THROW|TT_FATAL|terminate called|what\(\)|Failure|\[  FAILED  \]| critical | error ' "$OUT"/r?.log |
            grep -vE 'fabric_unit_tests\(|End of error message' | head -n "${ERROR_LINES:-60}"
        tail -n 20 "$OUT/run.log"
        # debug: a failed check leaves the fabric up, so the next case can still run
        if [[ ${KEEP_GOING:-} == 1 ]] && (( sync == 0 && stuck == 0 && up > 0 )); then
            note "FAILED: $name, logs in $OUT; continuing"
            FAILED=1
            return
        fi
        note "STOP: $name failed, logs in $OUT"
        exit 1
    fi
}
FAILED=0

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
        for layout in quad_1x4 mixed_2x4_1x4_1x4; do
            TEST=Sanity run "${layout}_Sanity" "$layout"
            TEST=AllPairs run "${layout}_AllPairs" "$layout"
            TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run "${layout}_AllAtOnce" "$layout"
        done
        ;;
    debug)
        # pass-through with every failed pair logged, past failed checks; with telemetry each mesh's router channels
        KEEP_GOING=1 ERROR_LINES=400
        TEST=Sanity run quad_1x4_Sanity quad_1x4
        TEST=Sanity TT_METAL_FABRIC_TELEMETRY=1 run quad_1x4_Sanity_telemetry quad_1x4
        TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run quad_1x4_AllAtOnce quad_1x4
        TEST=Sanity TT_METAL_FABRIC_TELEMETRY=1 run mixed_2x4_1x4_1x4_Sanity_telemetry mixed_2x4_1x4_1x4
        TEST=Sanity run equal_Sanity dual_2x4
        ;;
    esac
done
(( FAILED == 0 )) || { note "FAILED: see above"; exit 1; }
note "ALL PASSED"
