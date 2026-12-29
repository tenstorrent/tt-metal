#!/usr/bin/env bash
# Inter-domain suite on a Blackhole quad, two Galaxies per domain: each domain is one 16x4 mesh (one process per
# Galaxy), VC2 is that mesh, and the two domains are linked by the Galaxy pairs' ring neighbours.
#   run_inter_domain_quad.sh [--hosts h1,h2,h3,h4]
# --hosts: the quad's hosts in ring order. Domain A is the first two, domain B the last two, so the pair inside each
# domain and the two pairs' joining link are all ring neighbours. Without it the order comes from /etc/ttop/rankfile
# (as the SC4 DC validation does), then /etc/ttop/hostfile.
# The cases are the split suite and the non-aux relaying cases of run_inter_domain_galaxy.sh. The aux relaying cases
# (TT_INTER_DOMAIN_AS_FOUND) are left out: they need a side with more links than its domain's planes, which a domain of
# whole Galaxies never has, so the test skips. A case that skips counts as a failure here, so this suite can't pass
# on tests that did not run.
# Every case is one run_inter_domain_sanity.sh job with its logs in $OUT/<case>; $OUT/summary.txt has a line per case.
# A failed bring-up leaves ethernet cores stuck until the Galaxies are reset, so the run stops at the first failure.
# OUT: the results directory (a new temporary one otherwise). TIMEOUT: each case's job timeout (default 300 s).
# TT_INTER_DOMAIN_DEADLINE_S defaults to 120 here: a cold JIT cache on one rank can lag its peer past the 30 s default.
set -u
: "${TT_METAL_HOME:?}"
DIR=$TT_METAL_HOME/tests/tt_metal/tt_fabric/inter_domain
MGD=$DIR/mesh_graph_descriptors/one_16x4_two_hosts_domain.textproto

HOSTS=""
case ${1:-} in
    --hosts=*) HOSTS=${1#--hosts=} ;;
    --hosts) HOSTS=${2:-} ;;
    "") ;;
    *) echo "usage: $0 [--hosts h1,h2,h3,h4]" >&2; exit 2 ;;
esac
if [[ -z $HOSTS && -r /etc/ttop/rankfile ]]; then
    HOSTS=$(sed -n 's/^rank[[:space:]]*[0-9]*=\([^[:space:]]*\).*/\1/p' /etc/ttop/rankfile | awk '!seen[$0]++' | paste -sd, -)
fi
if [[ $(tr ',' '\n' <<< "$HOSTS" | grep -c .) -ne 4 && -r /etc/ttop/hostfile ]]; then
    HOSTS=$(awk 'NF {print $1}' /etc/ttop/hostfile | awk '!seen[$0]++' | paste -sd, -)
fi
if [[ $(tr ',' '\n' <<< "$HOSTS" | grep -c .) -ne 4 ]]; then
    echo "STOP: need the quad's 4 hosts in ring order (got '$HOSTS'); pass --hosts" >&2
    exit 1
fi

ROOT=${OUT:-$(mktemp -d)}
mkdir -p "$ROOT"
SUMMARY=$ROOT/summary.txt
: > "$SUMMARY"
note() { echo "$*" | tee -a "$SUMMARY"; }
note "hosts (domain A: first two, domain B: last two): $HOSTS"

ALL=$(seq -s, 0 31)   # a Galaxy's 32 chips, by UMD logical id
export TCP_INTERFACE=${TCP_INTERFACE:-ens5f0np0}
export TIMEOUT=${TIMEOUT:-300}
export TT_INTER_DOMAIN_DEADLINE_S=${TT_INTER_DOMAIN_DEADLINE_S:-120}
BW="chips=all;eth=all;erisc=all;stats=BANDWIDTH"

# name, with TEST, PAYLOAD_A, PAYLOAD_B, FUSED and the fabric knobs from the caller's environment
run() {
    local name=$1 start=$SECONDS rc
    export OUT=$ROOT/$name
    mkdir -p "$OUT"
    cd "$OUT"   # PRRTE misparses a rankfile path that climbs out of mpirun's cwd
    "$DIR/run_inter_domain_sanity.sh" --hosts "$HOSTS" "$ALL/$ALL" "$ALL/$ALL" "$MGD" "$MGD" > "$OUT/run.log" 2>&1
    rc=$?
    local up sync stuck skipped passed
    up=$(cat "$OUT"/r?.log 2>/dev/null | grep -c 'Fabric initialized on')
    sync=$(cat "$OUT"/r?.log 2>/dev/null | grep -c 'Fabric Router Sync')
    stuck=$(cat "$OUT"/r?.log 2>/dev/null | grep -c 'waiting for active ethernet core')
    skipped=$(cat "$OUT"/r?.log 2>/dev/null | grep -c '\[  SKIPPED \] InterDomain')
    passed=$(cat "$OUT"/r?.log 2>/dev/null | grep -c '\[  PASSED  \] 1 test')
    note "$name rc=$rc $((SECONDS - start))s fabric_up=$up passed_ranks=$passed skipped=$skipped router_sync_throws=$sync stuck_eth=$stuck"
    if (( rc != 0 || skipped != 0 || passed != 4 )); then
        note "STOP: $name failed (rc=$rc, $skipped skipped, $passed of 4 ranks passed), logs in $OUT"
        tail -n 40 "$OUT/run.log" | tee -a "$SUMMARY" >/dev/null
        exit 1
    fi
}

# split: equal and mismatched packet sizes, down to pieces smaller than the header
TEST=Sanity run equal_Sanity
PAYLOAD_B=1088 TEST=Sanity run split_a_to_b_Sanity
PAYLOAD_A=1088 FUSED=1 TEST=AllPairs run split_b_to_a_fused_AllPairs
PAYLOAD_A=1504 FUSED=1 TEST=Sanity run split_uneven_b_to_a_fused_Sanity
PAYLOAD_A=2176 TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run split_b_to_a_AllAtOnce
PAYLOAD_A=80 PAYLOAD_B=32 TEST=AllPairs run small_80_to_32_AllPairs
PAYLOAD_A=64 PAYLOAD_B=16 FUSED=1 TEST=AllPairs run small_64_to_16_fused_AllPairs
PAYLOAD_A=256 PAYLOAD_B=64 FUSED=1 TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run small_256_to_64_fused_AllAtOnce
TEST=AllPairs run equal_AllPairs
TEST=AllAtOnce TT_METAL_FABRIC_TELEMETRY=1 run equal_AllAtOnce
# relaying: plane 1's links down, its routers relay into plane 0's link and scatter back
TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" TEST=RelayingPlanes run relay_equal
TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_A=512 PAYLOAD_B=160 \
    TEST=RelayingPlanes run relay_split_512_to_160
TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=1 TT_METAL_FABRIC_TELEMETRY="$BW" PAYLOAD_A=160 PAYLOAD_B=512 FUSED=1 \
    TEST=RelayingPlanes run relay_split_160_to_512_fused
note "ALL PASSED"
