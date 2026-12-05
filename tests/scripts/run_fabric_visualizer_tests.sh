#!/usr/bin/env bash
# Runs the fabric visualizer tests that need no fabric hardware, in three stages:
#   1. Unit: each component's device-free unit binary.
#   2. Fixtures: fabric_visualizer_device_tests on each mock cluster config, one rank or several. Each config brings up
#      fabric once and runs every component's checks, named <Component>_<Check>.
#   3. After-run checks: each component's checks on what the fixture runs wrote, such as the manifest rank check.
# CI runs it on a CPU runner, as fabric-cpu-visualizer in tests/pipeline_reorg/fabric_cpu_only_unit_tests.yaml. No
# hardware CI job runs fabric_visualizer_device_tests.
#
# Run from the repository root with a built tree: tests/scripts/run_fabric_visualizer_tests.sh
#   BUILD_DIR   the tree (default ./build)
#   COMPONENT   run only one component's tests: its unit binary, its fixture checks and its after-run checks. One of
#               common, manifest, capture, decode; unset runs every component.
# Each fixture run writes under generated/fabric_visualizer_tests/<config>.
set -euo pipefail

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
BUILD_DIR=${BUILD_DIR:-./build}
BIN_DIR=$BUILD_DIR/test/tt_metal/tt_fabric
DEVICE_BIN=$BIN_DIR/fabric_visualizer_device_tests
OUT_DIR=$PWD/generated/fabric_visualizer_tests
COMPONENT=${COMPONENT:-}
CHECK_RANKS=tests/tt_metal/tt_fabric/fabric_visualizer/manifest/check_manifest_ranks.py
# tt-run, without needing it installed.
TT_RUN=ttnn/ttnn/distributed/ttrun.py

# Mock clusters, one rank each.
CLUSTER_DESCS=tt_metal/third_party/tt-cluster-descriptors
T3K=$CLUSTER_DESCS/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml
BH_4XP150=tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_4xP150.yaml
WH_GALAXY_Y_WRAP=$CLUSTER_DESCS/wormhole/wh_galaxy_y_wrap_only_cluster_desc/wh_galaxy_y_wrap_only_cluster_desc.yaml
BH_GALAXY_TORUS_XY=$CLUSTER_DESCS/blackhole/bh_galaxy_torus_xy_cluster_desc/bh_x32_torus_xy_cluster_desc.yaml

# Mock clusters across ranks, with what binds them.
T3K_ON_TWO_RANKS=$CLUSTER_DESCS/wormhole/t3k_cluster_desc/t3k_2x4_big_mesh_cluster_desc_mapping.yaml
SPLIT_T3K_RANK_BINDINGS=tests/tt_metal/distributed/config/2x2_multiprocess_rank_bindings.yaml
BIG_MESH_T3K_RANK_BINDINGS=tests/tt_metal/distributed/config/2x4_multiprocess_rank_bindings.yaml
SC2_SUBTORUS=$CLUSTER_DESCS/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/SC2_32x4_revC_subtorus_aisleC_c07u08_c07u02_mapping.yaml
SC2_EXPRESS_MGD=tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/half_quad_2x_8x4_express_domain.textproto
BH_6U=$CLUSTER_DESCS/blackhole/bh_6u_cluster_desc/bh_6u_cluster_desc.yaml
BH_6U_SUBCONTEXT_MGDS=tests/tt_metal/distributed/config/mock_galaxy_single_host_subcontext_mesh_graph_descriptor_mapping.yaml

# A channel trimming profile for the T3K mock.
T3K_TRIMMING_PROFILE=$PWD/tests/tt_metal/tt_fabric/fabric_visualizer/fixture/t3k_trimming_profile.yaml

# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

# The prefix of a component's fixture checks, or nothing for a component with none.
fixture_check_prefix() {
    case $1 in
        manifest) echo Manifest ;;
        capture) echo Capture ;;
        common | decode) echo "" ;;
        *) echo "Unknown COMPONENT '$1': expected common, manifest, capture or decode" >&2; exit 1 ;;
    esac
}

# Whether this run covers `component`: every component when COMPONENT is unset, else only that one.
runs_component() {
    [ -z "$COMPONENT" ] || [ "$COMPONENT" = "$1" ]
}

# The gtest filter for `suite`: every check, or only COMPONENT's.
fixture_filter() {
    local suite=$1
    if [ -z "$COMPONENT" ]; then
        echo "$suite.*"
    else
        echo "$suite.Checks/$(fixture_check_prefix "$COMPONENT")_*"
    fi
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Fails unless the config wrote `count` manifests: a fixture that skips writes none.
expect_manifests() {
    local name=$1 count=$2
    local found
    found=$(find "$OUT_DIR/$name" -name 'fabric_manifest_rank_*.json' 2>/dev/null | wc -l)
    if [ "$found" -ne "$count" ]; then
        echo "Fabric visualizer: $name wrote $found manifests, expected $count"
        exit 1
    fi
}

# Runs the fixture `suite` on the mock cluster `desc`, in one rank.
run_mock() {
    local name=$1 desc=$2 suite=$3
    echo "== $name"
    TT_METAL_LOGS_PATH="$OUT_DIR/$name" TT_METAL_MOCK_CLUSTER_DESC_PATH="$desc" \
        "$DEVICE_BIN" --gtest_filter="$(fixture_filter "$suite")"
    expect_manifests "$name" 1
}

# Runs the fixture `suite` under tt-run, which takes the rest of the arguments, and expects one manifest per rank.
run_ranks() {
    local name=$1 ranks=$2 suite=$3
    shift 3
    echo "== $name"
    TT_METAL_LOGS_PATH="$OUT_DIR/$name" python3 "$TT_RUN" "$@" \
        --mpi-args "--allow-run-as-root --oversubscribe" \
        "$DEVICE_BIN" --gtest_filter="$(fixture_filter "$suite")"
    expect_manifests "$name" "$ranks"
}

# Fails early on an unknown COMPONENT.
[ -z "$COMPONENT" ] || fixture_check_prefix "$COMPONENT" > /dev/null

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

# ---------------------------------------------------------------------------
# Stage 1: unit
# ---------------------------------------------------------------------------
echo "== Unit"
if runs_component common; then
    "$BIN_DIR/fabric_visualizer_common_unit_tests"
fi
if runs_component manifest; then
    "$BIN_DIR/fabric_manifest_unit_tests"
fi
if runs_component capture; then
    "$BIN_DIR/fabric_capture_unit_tests"
fi
if runs_component decode; then
    "$BIN_DIR/fabric_decode_unit_tests"
fi

# ---------------------------------------------------------------------------
# Stage 2: fixtures
# ---------------------------------------------------------------------------
# A component with no fixture checks has nothing to run here.
if [ -z "$COMPONENT" ] || [ -n "$(fixture_check_prefix "$COMPONENT")" ]; then

    # ---- Single rank ----

    # 1D. Since there are no architecture differences between 1d and 2d, we run it on just Wormhole.
    # Default 2D is covered by the multi-rank configs below: big_mesh_t3k on Wormhole, bh_6u_subcontexts on Blackhole.
    run_mock t3k_1d "$T3K" Visualizer1DFixture

    # Single-ERISC mode, where a router's one processor runs on physical ERISC1.
    TT_METAL_DISABLE_MULTI_AERISC=1 run_mock bh_4xp150_2d_single_erisc "$BH_4XP150" Visualizer2DFixture

    # Torus, on galaxies whose cabling wraps.
    run_mock wh_galaxy_torus_y "$WH_GALAXY_Y_WRAP" VisualizerTorusYFixture
    run_mock bh_galaxy_torus_xy "$BH_GALAXY_TORUS_XY" VisualizerTorusXYFixture

    # The tensix mux in front of the routers' worker channels.
    run_mock bh_4xp150_mux "$BH_4XP150" VisualizerMuxFixture

    # VC2's channels.
    TT_METAL_ENABLE_FABRIC_VC2=1 run_mock bh_4xp150_2d_vc2 "$BH_4XP150" Visualizer2DFixture

    # Channel trimming: the routers' capture, then a profile that trims one chip's channels.
    TT_METAL_ENABLE_CHANNEL_TRIMMING_CAPTURE=1 run_mock t3k_2d_trimming_capture "$T3K" Visualizer2DFixture
    TT_METAL_FABRIC_TRIMMING_PROFILE="$T3K_TRIMMING_PROFILE" run_mock t3k_2d_trimmed "$T3K" Visualizer2DFixture

    # ---- Multi ranks ----

    # A T3K as two 2x2 meshes, one per rank: remote chips and cross-host links between meshes.
    run_ranks split_t3k 2 Visualizer2DFixture \
        --mock-cluster-rank-binding "$T3K_ON_TWO_RANKS" \
        --rank-binding "$SPLIT_T3K_RANK_BINDINGS"

    # A T3K as one 2x4 mesh split across two ranks (host_topology 1x2): each rank owns one host rank's half of the
    # mesh, and the other half is remote.
    run_ranks big_mesh_t3k 2 Visualizer2DFixture \
        --mock-cluster-rank-binding "$T3K_ON_TWO_RANKS" \
        --rank-binding "$BIG_MESH_T3K_RANK_BINDINGS"

    # Two Blackhole galaxies on two ranks, as two meshes joined over N/S links, with express chords: express links,
    # Blackhole multi-mesh and its idle VC1 senders on inter-mesh routers, and cross-host links.
    run_ranks sc2_express 2 VisualizerTorusXFixture \
        --mesh-graph-descriptor "$SC2_EXPRESS_MGD" \
        --mock-cluster-rank-binding "$SC2_SUBTORUS"

    # One Blackhole galaxy as two tt-run sub-contexts, one mesh graph each: a 4x4 mesh on two ranks, and two 2x4 meshes
    # on one rank each. Both name a mesh M0, and each sub-context numbers its ranks from 0, so the manifests must be
    # named by the rank in the whole job (not subcontext-scoped).
    run_ranks bh_6u_subcontexts 4 Visualizer2DFixture \
        --mesh-graph-descriptor-mapping "$BH_6U_SUBCONTEXT_MGDS" \
        --mock-cluster-rank-binding "$BH_6U"

    # ---------------------------------------------------------------------------
    # Stage 3: after-run checks
    # ---------------------------------------------------------------------------
    # They read what stage 2 wrote, so they run only when it ran.

    # Manifest: a run's ranks name each other's routers; this checks those names hold across the files.
    if runs_component manifest; then
        echo "== Manifest rank check"
        python3 "$CHECK_RANKS" "$OUT_DIR"
    fi
fi
