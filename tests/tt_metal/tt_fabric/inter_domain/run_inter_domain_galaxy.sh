#!/usr/bin/env bash
# Inter-domain sanity on one Blackhole Galaxy: two fabric domains, one per half (trays 1+3, trays 2+4), each running
# the MGD with one process per mesh (run_inter_domain_sanity.sh).
#   run_inter_domain_galaxy.sh <MGD>...
#   run_inter_domain_galaxy.sh tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/dual_2x4_domain.textproto
set -eu
: "${TT_METAL_HOME:?}"
DIR=$(mktemp -d)
(cd "$DIR" && "$TT_METAL_HOME/build/test/tt_metal/tt_fabric/test_physical_discovery" \
    --gtest_filter='*GenerateTrayToPCIeDeviceMapping*' > discovery.log 2>&1) || {
    cat "$DIR/discovery.log"
    exit 1
}
half() {  # trays
    python3 -c "
import yaml
m = yaml.safe_load(open('$DIR/tray_to_pcie_device_mapping.yaml'))['device_mapping']
print(','.join(map(str, sorted(m[$1] + m[$2]))))"
}
# each mesh's devices on the half, ':'-separated in mesh order, as generate_rank_bindings places the MGD
meshes() {  # half MGD
    local out=$DIR/bindings_$RANDOM
    mkdir -p "$out"
    TT_VISIBLE_DEVICES=$1 "$(command -v mpirun-ulfm || command -v mpirun)" --allow-run-as-root --oversubscribe -np 1 \
        "$TT_METAL_HOME/build/tools/scaleout/generate_rank_bindings" -m "$2" -o "$out" > "$out/log" 2>&1 || {
        cat "$out/log"
        return 1
    }
    # the bindings index the visible devices, in order
    python3 -c "
import yaml
visible = sorted(int(d) for d in '$1'.split(','))
b = yaml.safe_load(open('$out/rank_bindings.yaml'))['rank_bindings']
print(':'.join(','.join(str(visible[int(i)]) for i in str(r['env_overrides']['TT_VISIBLE_DEVICES']).split(','))
               for r in sorted(b, key=lambda r: r['mesh_id'])))"
}
A=$(half 1 3)
B=$(half 2 4)
rc=0
for mgd in "$@"; do
    [[ $mgd = /* ]] || mgd=$TT_METAL_HOME/$mgd
    a=$(meshes "$A" "$mgd")
    b=$(meshes "$B" "$mgd")
    echo "$(basename "$mgd"): domain 1 $a, domain 2 $b"
    "$TT_METAL_HOME/tests/tt_metal/tt_fabric/inter_domain/run_inter_domain_sanity.sh" "$a" "$b" "$mgd" || rc=1
done
exit $rc
