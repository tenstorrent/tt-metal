#!/usr/bin/env bash
# Inter-domain sanity on one host: two fabric domains in one tt-run job, one sub-context per domain.
#   run_inter_domain_sanity.sh <devices A> <devices B> [MGD A] [MGD B]
# Separators in <devices>: ',' devices of one rank, ':' meshes of one domain, '/' host ranks of one mesh.
#   2 chips:            run_inter_domain_sanity.sh 0 1
#   4 chips, one mesh:  run_inter_domain_sanity.sh 0,1 2,3 tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto
#   4 chips, 2 meshes:  run_inter_domain_sanity.sh 0:1 2:3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_1x1_domain.textproto
#   4 chips, 2 hosts:   run_inter_domain_sanity.sh 0/1 2:3 tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/one_2x1_two_hosts_domain.textproto tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_1x1_domain.textproto
set -u
if (( $# < 2 || $# > 4 )); then
    echo "usage: $0 <devices A> <devices B> [MGD A] [MGD B]" >&2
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
BIN=$TT_METAL_HOME/build/test/tt_metal/tt_fabric/fabric_unit_tests
TIMEOUT=${TIMEOUT:-600}
TEST=${TEST:-Sanity}

export TT_METAL_FABRIC_GRAPH_BUILDER=1
export TT_METAL_FABRIC_INTER_DOMAIN=${INTER_DOMAIN:-1}
export TT_INTER_DOMAIN_FABRIC=${TT_INTER_DOMAIN_FABRIC:-FABRIC_2D}
export TT_INTER_DOMAIN_ROUNDS=${TT_INTER_DOMAIN_ROUNDS:-2}
export TT_INTER_DOMAIN_DEADLINE_S=${TT_INTER_DOMAIN_DEADLINE_S:-30}

world_dom=()
world_mesh=()
world_hrank=()
world_devs=()
all_devs=()

# Writes one sub-context rank-binding overlay and appends its ranks to the world tables in sub-context order.
write_overlay() {
    local dom=$1 spec=$2 mgd=$3 yaml_path=$4
    local local_rank=0 m h devs meshes hosts dlist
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
                world_dom+=("$dom")
                world_mesh+=("$m")
                world_hrank+=("$h")
                world_devs+=("$devs")
                IFS=, read -ra dlist <<< "$devs"
                all_devs+=("${dlist[@]}")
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

if command -v tt-run >/dev/null 2>&1; then
    ttrun=(tt-run)
else
    ttrun=(python3 "$TT_METAL_HOME/ttnn/ttnn/distributed/ttrun.py")
fi

mpi_args="--oversubscribe"
if (( EUID == 0 )); then
    mpi_args+=" --allow-run-as-root"
fi

cmd=()
if [[ -n ${TCP_INTERFACE:-} ]]; then
    cmd+=(--tcp-interface "$TCP_INTERFACE")
fi
cmd+=(
    --job-timeout "$TIMEOUT"
    --rank-bindings-mapping "$OUT/mapping.yaml"
    --mpi-args "$mpi_args"
    "$BIN"
    --
    "--gtest_filter=InterDomain.$TEST"
)

dev_flags=()
for d in "${all_devs[@]}"; do
    dev_flags+=("--dev=$d")
done

job_pid=""
watchdog=""
cleanup() {
    [[ -n $watchdog ]] && kill "$watchdog" 2>/dev/null
    [[ -n $job_pid ]] && kill -TERM "$job_pid" 2>/dev/null
}
trap cleanup INT TERM

"${ttrun[@]}" "${cmd[@]}" > "$OUT/ttrun.log" 2>&1 &
job_pid=$!

if (( TIMEOUT > 30 )); then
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

echo "domain 0 ($A), domain 1 ($B) rc=$rc, logs in $OUT"
if (( rc != 0 )); then
    declare -A seen_failed=()
    while IFS= read -r r; do
        [[ -n $r && $r =~ ^[0-9]+$ ]] && seen_failed[$r]=1
    done < <(sed -n 's/.*origin=rank \([0-9][0-9]*\).*/\1/p' "$OUT/ttrun.log")
    for r in "${!world_dom[@]}"; do
        if grep -q '\[  FAILED  \]' "$OUT/r$r.log" 2>/dev/null; then
            seen_failed[$r]=1
        fi
    done
    for r in "${!world_dom[@]}"; do
        if [[ -n ${seen_failed[$r]:-} ]]; then
            echo "failed rank $r: domain ${world_dom[$r]} mesh ${world_mesh[$r]} (host rank ${world_hrank[$r]}, devices ${world_devs[$r]})"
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
