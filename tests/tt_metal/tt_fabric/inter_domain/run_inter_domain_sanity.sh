#!/usr/bin/env bash
# Inter-domain sanity: two fabric domains in one tt-run job, one sub-context per domain.
#   run_inter_domain_sanity.sh [--hosts <host,...>] <devices A> <devices B> [MGD A] [MGD B]
# Separators in <devices>: ',' devices of one rank, ':' meshes of one domain, '/' host ranks of one mesh.
# --hosts names one host per world rank, in rank order: domain A's ranks, then domain B's, each in mesh then host-rank
# order. Without it every rank runs on this host. Device ids are local to each rank's host; TT_METAL_HOME and the MGDs
# must be at the same path on every host.
#   2 chips:            run_inter_domain_sanity.sh 0 1
#   4 chips, one mesh:  run_inter_domain_sanity.sh 0,1 2,3 tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto
#   4 chips, 2 meshes:  run_inter_domain_sanity.sh 0:1 2:3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_1x1_domain.textproto
#   4 chips, 2 hosts:   run_inter_domain_sanity.sh 0/1 2/3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/one_2x1_two_hosts_domain.textproto
#   2 machines:         run_inter_domain_sanity.sh --hosts hostA,hostB 0 0
#   relaying routers (routing plane mismatch): TT_METAL_FABRIC_INTER_DOMAIN_DOWN_PLANES=2,3 TEST=RelayingPlanes
#     (planes counted per end: both ends agree only on order-preserving wiring, not a cross-wired P300 QuietBox)
#     its scatter check needs bandwidth telemetry (it skips without, and the full set overflows the router binary):
#     TT_METAL_FABRIC_TELEMETRY="chips=all;eth=all;erisc=all;stats=BANDWIDTH".
#     One domain on fewer planes: tests/tt_metal/tt_fabric/inter_domain/p300_3_link_mesh_graph_descriptor.textproto as
#     its MGD, or TT_INTER_DOMAIN_ROUTING_PLANES_<domain 0 or 1>=<planes>.
#   VC1 pass-through is selected by the fabric builder when an MGD's meshes are more than one inter-mesh hop apart
#     (the quad descriptors). Export TT_METAL_ENABLE_FABRIC_MESH_PASS_THROUGH to force it on a shorter graph.
# TEST selects a case of InterDomain, or with its suite one of another, e.g. TEST=InterDomainCleanup.CleanupIdle.
# Cleanup tests require one process per domain, all on this host; they number the domains 1 (A) and 2 (B).
# TT_INTER_DOMAIN_FAILED_ID selects the simulated failed domain (default 2).
# A filter of several cleanup tests runs them in one invocation, each independent of the ones before it, e.g.
# TEST='InterDomainCleanup.*'. SHUFFLE_SEED=<1 to 99999> runs the selected tests in an order both processes share.
# A successful run requires both domains to execute at least one test and pass every selected test.
# A selected test that a rank never started is reported as not run.
set -u
usage="usage: $0 [--hosts <host,...>] <devices A> <devices B> [MGD A] [MGD B]"
HOSTS=""
case ${1:-} in
    --hosts=*) HOSTS=${1#--hosts=}; shift ;;
    --hosts)
        if (( $# < 2 )); then
            echo "$usage" >&2
            exit 2
        fi
        HOSTS=$2
        shift 2
        ;;
esac
if (( $# < 2 || $# > 4 )); then
    echo "$usage" >&2
    exit 2
fi
: "${TT_METAL_HOME:?}"
A=$1
B=$2
MGD_A=${3:-tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto}
MGD_B=${4:-$MGD_A}
[[ $MGD_A = /* ]] || MGD_A=$TT_METAL_HOME/$MGD_A
[[ $MGD_B = /* ]] || MGD_B=$TT_METAL_HOME/$MGD_B

OUT=${OUT:-$(mktemp -d)}
mkdir -p "$OUT"
rm -f "$OUT/triage.log"  # an earlier run's would read as this run's hang
# InterDomainCleanup's rendezvous files: an earlier run's would read as this run's
RENDEZVOUS=$OUT/rendezvous
mkdir -p "$RENDEZVOUS"
rm -f "$RENDEZVOUS"/d[12].*
BIN=$TT_METAL_HOME/build/test/tt_metal/tt_fabric/fabric_unit_tests
TIMEOUT=${TIMEOUT:-600}
TEST=${TEST:-Sanity}
if [[ $TEST == *.* ]]; then
    filter=$TEST
else
    filter="InterDomain.$TEST"
fi
if ! listing=$("$BIN" --gtest_list_tests "--gtest_filter=$filter" 2>&1); then
    echo "listing the tests $filter selects failed: $listing" >&2
    exit 2
fi
selected=$(awk '
    /^[[:alnum:]_\/]+\.( |$)/ { suite = $1 }
    /^  [[:alnum:]_\/]+( |$)/ && suite !~ /^DISABLED_/ && $1 !~ /^DISABLED_/ { print suite $1 }
' <<< "$listing" | LC_ALL=C sort -u)
# AllAtOnce reads each router's packet count, which routers keep only when built with bandwidth telemetry
# (InterDomain cases only: other suites build their routers as they do when run alone)
if [[ -z ${TT_METAL_FABRIC_TELEMETRY:-} && $'\n'$selected == *$'\n'InterDomain.* &&
      ( $TEST == *AllAtOnce* || $TEST == *'*'* ) ]]; then
    export TT_METAL_FABRIC_TELEMETRY="chips=all;eth=all;erisc=all;stats=BANDWIDTH"
fi
gtest_args=("--gtest_filter=$filter")
if [[ -n ${SHUFFLE_SEED:-} ]]; then
    # gtest seeds 0 from the clock, so each process would pick its own order
    if [[ ! $SHUFFLE_SEED =~ ^[0-9]{1,5}$ ]] || (( 10#$SHUFFLE_SEED == 0 )); then
        echo "SHUFFLE_SEED=$SHUFFLE_SEED: a seed is 1 to 99999" >&2
        exit 2
    fi
    gtest_args+=(--gtest_shuffle "--gtest_random_seed=$((10#$SHUFFLE_SEED))")
fi

export TT_METAL_FABRIC_GRAPH_BUILDER=1
export TT_METAL_FABRIC_INTER_DOMAIN=${INTER_DOMAIN:-1}
export TT_INTER_DOMAIN_FABRIC=${TT_INTER_DOMAIN_FABRIC:-FABRIC_2D}
export TT_INTER_DOMAIN_ROUNDS=${TT_INTER_DOMAIN_ROUNDS:-2}
export TT_INTER_DOMAIN_DEADLINE_S=${TT_INTER_DOMAIN_DEADLINE_S:-30}
# a JIT cache per rank: two processes building into one race on its generated files
CACHE_ROOT=${TT_METAL_CACHE:-$HOME/.cache/tt-metal-cache}

world_dom=()
world_mesh=()
world_hrank=()
world_devs=()

# Writes one sub-context rank-binding overlay and appends its ranks to the world tables in sub-context order.
write_overlay() {
    local dom=$1 spec=$2 mgd=$3 yaml_path=$4
    local local_rank=0 m h devs meshes hosts
    IFS=: read -ra meshes <<< "$spec"
    {
        echo "rank_bindings:"
        for m in "${!meshes[@]}"; do
            IFS=/ read -ra hosts <<< "${meshes[$m]}"
            for h in "${!hosts[@]}"; do
                devs=${hosts[$h]}
                echo "  - rank: $local_rank"
                echo "    mesh_id: $m"
                if (( ${#hosts[@]} > 1 )); then
                    echo "    mesh_host_rank: $h"
                fi
                echo "    env_overrides:"
                echo "      TT_VISIBLE_DEVICES: \"$devs\""
                echo "      TT_METAL_CACHE: \"$CACHE_ROOT/r${#world_dom[@]}\""
                echo "      TT_INTER_DOMAIN_ID: \"$((dom + 1))\""
                echo "      TT_INTER_DOMAIN_PEER_ID: \"$((2 - dom))\""
                echo "      TT_INTER_DOMAIN_DIR: \"$RENDEZVOUS\""
                world_dom+=("$dom")
                world_mesh+=("$m")
                world_hrank+=("$h")
                world_devs+=("$devs")
                local_rank=$((local_rank + 1))
            done
        done
        echo "mesh_graph_desc_path: \"$mgd\""
    } > "$yaml_path"
}

write_overlay 0 "$A" "$MGD_A" "$OUT/d0.yaml"
write_overlay 1 "$B" "$MGD_B" "$OUT/d1.yaml"
cat > "$OUT/mapping.yaml" <<EOF
subcontext_id_to_rank_bindings:
  0: "$OUT/d0.yaml"
  1: "$OUT/d1.yaml"
EOF

world_host=()
if [[ -n $HOSTS ]]; then
    IFS=, read -ra world_host <<< "$HOSTS"
    if (( ${#world_host[@]} != ${#world_dom[@]} )); then
        echo "--hosts names ${#world_host[@]} hosts for ${#world_dom[@]} world ranks" >&2
        exit 2
    fi
    declare -A next_slot=()
    for r in "${!world_host[@]}"; do
        h=${world_host[$r]}
        if [[ -z $h ]]; then
            echo "--hosts: empty host for world rank $r" >&2
            exit 2
        fi
        echo "rank $r=$h slot=${next_slot[$h]:-0}"
        next_slot[$h]=$(( ${next_slot[$h]:-0} + 1 ))
    done > "$OUT/rankfile"
fi

if ! command -v tt-run >/dev/null 2>&1; then
    echo "tt-run not found: activate the tt-metal Python environment" >&2
    exit 2
fi

mpi_args="--oversubscribe"
if (( EUID == 0 )); then
    mpi_args+=" --allow-run-as-root"
fi
if [[ -n $HOSTS ]]; then
    mpi_args+=" --rankfile $OUT/rankfile"
fi

cmd=()
# tt-run's TCP transport excludes only docker0 and lo, so on a host with other bridges (k8s, a second docker network)
# two local ranks can pick an address they cannot reach and hang in their first collective.
if [[ -z $HOSTS ]]; then
    TCP_INTERFACE=${TCP_INTERFACE:-lo}
fi
if [[ -n ${TCP_INTERFACE:-} ]]; then
    cmd+=(--tcp-interface "$TCP_INTERFACE")
fi
cmd+=(
    --job-timeout "$TIMEOUT"
    --rank-bindings-mapping "$OUT/mapping.yaml"
    --mpi-args "$mpi_args"
    "$BIN"
    --
    "${gtest_args[@]}"
)

# tt-triage reads this host's devices only, so ranks placed elsewhere are left out.
local_names=" $(hostname) $(hostname -s) localhost "
dev_flags=()
for r in "${!world_devs[@]}"; do
    if [[ -n $HOSTS && $local_names != *" ${world_host[$r]} "* ]]; then
        continue
    fi
    IFS=, read -ra dlist <<< "${world_devs[$r]}"
    for d in "${dlist[@]}"; do
        dev_flags+=("--dev=$d")
    done
done

job_pid=""
watchdog=""
cleanup() {
    [[ -n $watchdog ]] && kill "$watchdog" 2>/dev/null
    [[ -n $job_pid ]] && kill -TERM "$job_pid" 2>/dev/null
}
trap cleanup INT TERM

tt-run "${cmd[@]}" > "$OUT/ttrun.log" 2>&1 &
job_pid=$!

if (( TIMEOUT > 30 && ${#dev_flags[@]} > 0 )); then
    (
        trap 'kill "$sp" 2>/dev/null; exit 0' INT TERM
        sleep $((TIMEOUT - 30)) &
        sp=$!
        wait "$sp" || exit 0
        kill -0 "$job_pid" 2>/dev/null || exit 0
        python3 "$TT_METAL_HOME/tools/tt-triage.py" --disable-progress --disable-colors "${dev_flags[@]}" \
            > "$OUT/triage.log" 2>&1
    ) &
    watchdog=$!
fi

wait "$job_pid"
rc=$?
job_pid=""
if [[ -n $watchdog ]]; then
    kill "$watchdog" 2>/dev/null
    wait "$watchdog" 2>/dev/null
    watchdog=""
fi
trap - INT TERM

: > "$OUT/d0.log"
: > "$OUT/d1.log"
dom_csv=""
for r in "${!world_dom[@]}"; do
    : > "$OUT/r$r.log"
    dom_csv+="${dom_csv:+,}$r:${world_dom[$r]}"
done

untagged=$(awk -v out="$OUT" -v dom_csv="$dom_csv" '
BEGIN {
    n = split(dom_csv, pairs, ",")
    for (i = 1; i <= n; i++) {
        split(pairs[i], kv, ":")
        dom[kv[1]] = kv[2]
    }
}
match($0, /^\[[0-9]+,[0-9]+\]<std(out|err)>:/) {
    tag = substr($0, RSTART, RLENGTH)
    sub(/^\[[0-9]+,/, "", tag)
    sub(/\]<std(out|err)>:$/, "", tag)
    print $0 >> (out "/r" tag ".log")
    if (tag in dom) {
        print $0 >> (out "/d" dom[tag] ".log")
    }
    next
}
{ print $0 }
' "$OUT/ttrun.log")

declare -A seen_failed=()
while IFS= read -r r; do
    [[ -n $r && $r =~ ^[0-9]+$ ]] && seen_failed[$r]=1
done < <(sed -n 's/.*origin=rank \([0-9][0-9]*\).*/\1/p' "$OUT/ttrun.log")
for r in "${!world_dom[@]}"; do
    if ! cases=$(awk -v filter="$filter" '
        { gsub(/\033\[[0-9;]*m/, "") }
        /no disconnect from the peer, forcing/ {
            print "Forced disconnect in " FILENAME > "/dev/stderr"
            failed = 1
        }
        /\[ *FAILED *\]/ { failed = 1 }
        /\[ *(RUN|OK|SKIPPED) *\] InterDomain/ {
            sub(/^.*\[/, "")
            split($0, fields, "] ")
            result = fields[1]
            gsub(/ /, "", result)
            split(fields[2], name, " ")
            if (result == "RUN") {
                if (pending || (filter ~ /^[[:alnum:]_.]+$/ && name[1] != filter)) failed = 1
                pending = name[1]
            } else if (result == "SKIPPED" && filter == "InterDomain.*" && name[1] == "InterDomain.RelayingPlanes") {
                if (pending == name[1]) pending = ""
            } else if (result == "OK" && pending == name[1]) {
                print pending
                passed++
                pending = ""
            } else {
                failed = 1
            }
        }
        END { exit (failed || !passed || pending != "") }
    ' "$OUT/r$r.log") || [[ $r != 0 && $cases != "$first_cases" ]]; then
        echo "rank $r failed verification for $filter" >&2
        seen_failed[$r]=1
        if (( rc == 0 )); then
            rc=1
        fi
    fi
    not_run=$(LC_ALL=C comm -23 <(printf '%s\n' "$selected") <(awk '
        { gsub(/\033\[[0-9;]*m/, "") }
        match($0, /\[ *RUN *\] [^ ]+/) { s = substr($0, RSTART, RLENGTH); sub(/^.*\] /, "", s); print s }
    ' "$OUT/r$r.log" | LC_ALL=C sort -u))
    if [[ -n $not_run ]]; then
        echo "rank $r did not run: $(paste -sd' ' <<< "$not_run")" >&2
        seen_failed[$r]=1
        if (( rc == 0 )); then
            rc=1
        fi
    fi
    if (( r == 0 )); then
        first_cases=$cases
    fi
done

echo "domain 0 ($A), domain 1 ($B) rc=$rc, logs in $OUT"
if (( rc != 0 )); then
    for r in "${!world_dom[@]}"; do
        if [[ -n ${seen_failed[$r]:-} ]]; then
            echo "failed rank $r: domain ${world_dom[$r]} mesh ${world_mesh[$r]} (host rank ${world_hrank[$r]}, devices ${world_devs[$r]}${world_host[$r]:+, host ${world_host[$r]}})"
        fi
    done
    if [[ -f "$OUT/triage.log" ]]; then
        echo "hang triage written to $OUT/triage.log"
    fi
    if [[ -n $untagged ]]; then
        echo "=== tt-run ==="
        printf '%s\n' "$untagged"
    fi
    echo "=== domain 0 ($A) ==="
    cat "$OUT/d0.log"
    echo "=== domain 1 ($B) ==="
    cat "$OUT/d1.log"
fi
exit "$rc"
