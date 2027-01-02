#!/usr/bin/env bash
# Fabric CPU-only unit test driver (keep in sync with tests/pipeline_reorg/fabric_cpu_only_*_tests.yaml).
# Run from repository root, or from anywhere (script cds to root). Requires a built tree under ./build.
# Requires bash (not sh/dash): bash ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh ...
#
# Modes:
#   No args (sequential, default):
#     ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh
#     Runs all groups one after another. Simple, safe, readable output.
#
#   Single group:
#     ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh --group unit
#     Runs one group only (same as a single CI matrix job).
#     Groups: unit, phys-grouping, control-plane, t3k, wh-galaxy,
#       bh-6u, bh-single-galaxy, bh-dual-galaxy,
#       bh-subtorus, bh-subtorus-sc16, bh-subtorus-sc20, bh-fsd-reliability, bh-sp4-glx, bh-blitz-decode, bh-pod-pipeline, bh-ring-stress, bh-heterogeneous, pipeline-placement, bh-misc, fabric-builder,
#       fabric-builder-inter-domain,
#       teardown-sanity-mpi
#       teardown-sanity-ttmetal
#   Parallel (all groups at once):
#     ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh --parallel
#     Runs all groups in parallel via self-invocation. Each group's output is
#     buffered to a temp file; logs are printed sequentially at the end.
#
#   Keep going after failures:
#     ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh --keep-going
#     Continue running remaining tests after a failure; print all failed commands
#     at the end and exit non-zero if any failed. Combines with --group/--parallel.
#
#   Run or list one specific command (by gtest name, MGD path, etc.):
#     ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh --group phys-grouping --grep Sp4Glx_Galaxy1x32
#     ./tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh --group phys-grouping --grep Sp4Glx --dry-run
#
#   Source for ad-hoc reruns (loads paths, TT_RUN_FLAGS, run_test; does not run tests):
#     source tests/scripts/multihost/run_fabric_cpu_only_unit_tests.sh
#     CURRENT_GROUP=phys-grouping
#     run_test tt-run --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" ...
#     run_test uses return (not exit) on failure when sourced so your shell stays open.
#
# Strict mode applies only when executed (not when sourced), so sourcing does not
# enable nounset in your interactive shell.
_fabric_cpu_only_abort() {
  local status=${1:-1}
  if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
    return "$status"
  fi
  exit "$status"
}

if [ -z "${BASH_VERSION:-}" ]; then
  echo "error: this script requires bash (not sh/dash). Run: bash $0 ..." >&2
  _fabric_cpu_only_abort 1
fi
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  set -eo pipefail
fi

KEEP_GOING=0
DRY_RUN=0
GREP_FILTER=""
GREP_EXCLUDE=""
GROUP="all"
FAILURES=()
CURRENT_GROUP="all"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

if [[ -z "${TT_METAL_HOME:-}" ]]; then
  export TT_METAL_HOME="$REPO_ROOT"
fi

# These CPU-only mock runs launch many MPI ranks (up to 64) --oversubscribe'd onto
# far fewer cores. With Open MPI's default busy-wait progression every idle rank
# spin-polls, so on an oversubscribed box the controller (rank 0) is starved and
# the rank exchange livelocks for the entire step budget (0 forward progress, load
# pinned at the rank count) rather than finishing. Yielding when idle lets the CPU
# schedule the rank that actually needs to run: the SC16 superpod intermesh stage
# goes from an 11+ min livelock (killed) to a ~16 s pass. Harmless for the
# non-oversubscribed groups. Only set it if the caller hasn't already chosen a value.
if [[ -z "${OMPI_MCA_mpi_yield_when_idle:-}" ]]; then
  export OMPI_MCA_mpi_yield_when_idle=1
fi

# The fabric-tests workflow exports TT_METAL_OPERATION_TIMEOUT_SECONDS=20 for the hardware jobs' hang
# detection, and peers inherit it as the topology mapper's wait for rank 0's chip-info broadcast. On
# these oversubscribed mock runs a healthy rank 0 of a 16-64 rank group can legitimately take longer
# than that on a small runner, so peers falsely declare the controller dead. Floor it for CPU-only
# runs; commands that need even longer still set their own value. The value may be fractional
# (verify-changed-tests exports 5.0), so compare its integer part.
op_timeout=${TT_METAL_OPERATION_TIMEOUT_SECONDS:-0}
op_timeout=${op_timeout%%.*}
if (( ${op_timeout:-0} < 300 )); then
  export TT_METAL_OPERATION_TIMEOUT_SECONDS=300
fi

if [[ -z "${DONT_USE_VIRTUAL_ENVIRONMENT:-}" && -f "${REPO_ROOT}/python_env/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/python_env/bin/activate"
fi

# Refresh Phase 1 rank-binding cache on every tt-run (new mode with --mesh-graph-descriptor).
# Ignored for legacy --rank-binding-only invocations; harmless there.
TT_RUN_FLAGS=(--force-rediscovery)

# tt-run argument order (MGD/mock first for readability): --mesh-graph-descriptor, --mock-cluster-rank-binding,
# [--rank-binding | --rank-bindings-mapping], --mpi-args, "${TT_RUN_FLAGS[@]}", then the test binary.

# Mock cluster rank-binding mappings. Naming convention:
#   SC<hosts>_REV<AB|C>[_SUBTORUS]_AISLE<C|D>[_SINGLE_POD]_CLUSTER_DESC[_MAPPING]
# where SC<hosts> is the full supercluster host count (SC4 = 4-host single pod, SC16 = 16-host,
# SC20 = 20-host), _SUBTORUS marks torus wrap-around links, _SINGLE_POD marks a 4-host pod subset,
# _MAPPING marks a mock-cluster-rank-binding mapping (no suffix = a single-host cluster_desc yaml).
SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revAB_aisleD/SC16_32x4_revAB_aisleD_mapping.yaml"
SC4_REVAB_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revAB_aisleD/SC4_32x4_revAB_aisleD_mapping.yaml"
# revAB subtorus / system-120 (bh-glx-120-*). tt-cluster-descriptors renamed this set to
# SC36_32x4_revAB_subtorus_aisleC, matching tt-metal's subtorus naming.
SUBTORUS_REVAB_AISLEC_CLUSTER_DESC_BASE="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC36_32x4_revAB_subtorus_aisleC"
SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING="${SUBTORUS_REVAB_AISLEC_CLUSTER_DESC_BASE}/SC20_32x4_revAB_subtorus_aisleC_mapping.yaml"
# SC4 revAB single-pod (4-rank) mock: column-1 single-pod subset of the revAB subtorus Aisle C set.
SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING="${SUBTORUS_REVAB_AISLEC_CLUSTER_DESC_BASE}/SC4_32x4_revAB_subtorus_aisleC_mapping.yaml"
# Two-host (2-rank) mocks: neighbouring hosts in a pod's cabling ring, for the [RING,RING] prefill carve on a
# Galaxy pair and the two-host seam mesh: c01u02 -> c01u08 (revAB) and c07u08 -> c07u02 (revC).
SC2_REVAB_SUBTORUS_AISLEC_PAIR_MAPPING="${SUBTORUS_REVAB_AISLEC_CLUSTER_DESC_BASE}/SC2_32x4_revAB_subtorus_aisleC_c01u02_c01u08_mapping.yaml"
SC2_REVC_SUBTORUS_AISLEC_PAIR_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/SC2_32x4_revC_subtorus_aisleC_c07u08_c07u02_mapping.yaml"
# Full 20-host SC20 revC subtorus galaxy (system-110, hosts bh-glx-110-c01..c10). Used for the 80-stage Blitz
# decode ring, which needs the subtorus wrap-around to close (the revAB subtorus mock above cannot).
SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/SC20_32x4_revC_subtorus_aisleC_mapping.yaml"
# Full 36-host subtorus SC36 galaxy (revC, Aisle D, hosts bh-glx-120-d01..d10). 36 hosts / 144 mesh
# slots -- the largest all-hosts mock; used by bh-ring-stress to exercise the mapper at scale.
SC36_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC36_32x4_revC_subtorus_aisleD/SC36_32x4_revC_subtorus_aisleD_mapping.yaml"
# SC28 and SC24 (6-quad) ring subsets of the SC36 revC subtorus aisleD capture (the hosts whose
# quads close each ring; see the mappings' headers). Exact fits for the 112-stage 4x2 ring /
# SC28-K3 7-BigMesh and for the SC24-GLM 6-BigMesh respectively.
# Mappings landed in tt-cluster-descriptors #19 (in the pinned submodule).
# The other SC28/SC24 ring host lists (120-C, 110-A/C/D) have no complete mock capture in
# tt-cluster-descriptors yet (aisle-C sets have 20 of 36 hosts and none include c07/Quad6;
# 110-D has a 16-host set only; 110-A has none), so only the 120-D (revC) mappings exist for now.
SC28_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC36_32x4_revC_subtorus_aisleD/SC28_32x4_revC_subtorus_aisleD_mapping.yaml"
SC24_REVC_SUBTORUS_AISLED_RING_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC36_32x4_revC_subtorus_aisleD/SC24_32x4_revC_subtorus_aisleD_ring_mapping.yaml"
# 24-host SC24 revC subtorus (system-110, aisle C columns c01-c07, units u02-u20); used by the SC24
# 96-stage / six-BigMesh ring-stress entries.
# Set landed in tt-cluster-descriptors #17 (in the pinned submodule).
SC24_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC24_32x4_revC_subtorus_aisleC/SC24_32x4_revC_subtorus_aisleC_mapping.yaml"
# Full 20-host SC20 revAB Aisle C (flat, non-subtorus) galaxy. Used by the bh-heterogeneous 64-stage-ring
# + 4x32-decode disaggregated placement test: the flat torus lets the decode 4x32 mesh seat as a real
# 4x32_Mesh_flat_torus_xy PGD with no fallback (the revAB subtorus wiring cannot embed that torus).
# (Pure SC20 blitz rings still use the subtorus mock SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING.)
SC20_REVAB_AISLEC_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revAB_aisleC/SC20_32x4_revAB_aisleC_mapping.yaml"
# SC16 revC subtorus, Aisle C (16-host / 64-mesh subset of the SC20 revC subtorus Aisle C set).
SC16_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/SC16_32x4_revC_subtorus_aisleC_mapping.yaml"
SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/SC4_32x4_revC_subtorus_aisleC_mapping.yaml"
# SC16 revC subtorus, Aisle D; 4-rank single-pod mock (revAB-style tray layout, system-110 hosts).
SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revC_subtorus_aisleD/SC16_32x4_revC_subtorus_aisleD_single_pod_mapping.yaml"
POD_16X8_BH_GALAXY_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SP3_16x8_revAB_aisleC/SP3_16x8_revAB_aisleC_1pod_mapping.yaml"
SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revC_subtorus_aisleD/SC16_32x4_revC_subtorus_aisleD_mapping.yaml"
DUAL_BH_GALAXY_EXPERIMENTAL_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/blackhole/dual_bh_galaxy_experimental/dual_bh_galaxy_experimental_cluster_desc_mapping.yaml"
DUAL_4X8_Z_FALLBACK_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revAB_aisleD/SC16_32x4_revAB_aisleD_dual_4x8_z_fallback_mapping.yaml"
MOCK_GALAXY_QUAD_2X4_FOUR_RANK_CLUSTER_DESC_MAPPING="tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_6u_cluster_desc/mock_galaxy_quad_2x4_four_rank_cluster_desc_mapping.yaml"
BH_GALAXY_SP4_RANK_BINDINGS="tests/tt_metal/distributed/config/bh_galaxy_sp4_rank_bindings.yaml"
BH_GALAXY_XYZ_CLUSTER_DESC="tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml"
# Single-host 32-ASIC single-galaxy mocks: revAB (aisle D, non-subtorus), revC (aisle C, non-subtorus), revC subtorus (aisle C / aisle D).
SC16_REVAB_AISLED_SINGLE_GALAXY_CLUSTER_DESC="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revAB_aisleD/SC16_32x4_revAB_aisleD_cluster_desc/SC16_32x4_revAB_aisleD_cluster_desc_bh-glx-d07u08_rank_9.yaml"
SC16_REVC_AISLEC_SINGLE_GALAXY_CLUSTER_DESC="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revC_aisleC/SC16_32x4_revC_aisleC_cluster_desc/SC16_32x4_revC_aisleC_cluster_desc_bh-glx-110-c06u08_rank_50.yaml"
SC20_REVC_SUBTORUS_AISLEC_SINGLE_GALAXY_CLUSTER_DESC="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC20_32x4_revC_subtorus_aisleC/SC20_32x4_revC_subtorus_aisleC_cluster_desc/SC20_32x4_revC_subtorus_aisleC_cluster_desc_bh-glx-110-c07u08.yaml"
SC16_REVC_SUBTORUS_AISLED_SINGLE_GALAXY_CLUSTER_DESC="tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revC_subtorus_aisleD/SC16_32x4_revC_subtorus_aisleD_cluster_desc/SC16_32x4_revC_subtorus_aisleD_cluster_desc_bh-glx-110-d07u08_rank_13.yaml"

# Custom mesh graph descriptor directories (MGD filenames appear inline in commands).
MGD_CUSTOM="tests/tt_metal/tt_fabric/custom_mesh_descriptors"
MGD_SUBTORUS="${MGD_CUSTOM}/subtorus"
# Prefill [RING,RING] 4x4 carve descriptors (in-Galaxy tori alternating with two-host seam tori).
MGD_PREFILL_RR="models/demos/common/prefill/runners/topology_configuration/ci"

# Blitz decode pipeline ring MGDs by stage count (mesh-ring length), reusing the existing in-repo MGDs.
MGD_BLITZ_16="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_single_pod_mesh_graph_descriptor.textproto"
MGD_BLITZ_48="tt_metal/fabric/mesh_graph_descriptors/bh_glx_split_4x2.textproto"
MGD_BLITZ_64="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_mesh_graph_descriptor_superpod.textproto"
MGD_BLITZ_80="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_mesh_graph_descriptor_supercluster_20.textproto"
# Non-pod-aligned ring lengths (20/24/28/32/36 stages) for the long-running bh-ring-stress group.
# Each is N x M0(4x2) meshes wired in a closed ring; used to stress the mapper's general-SAT fallback.
MGD_BLITZ_20="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_ring_20stage_mesh_graph_descriptor.textproto"
MGD_BLITZ_24="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_ring_24stage_mesh_graph_descriptor.textproto"
MGD_BLITZ_28="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_ring_28stage_mesh_graph_descriptor.textproto"
MGD_BLITZ_32="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_ring_32stage_mesh_graph_descriptor.textproto"
MGD_BLITZ_36="models/demos/deepseek_v3_b1/scaleout_configs/blitz_decode_ring_36stage_mesh_graph_descriptor.textproto"
# Long rings for the bh-ring-stress sweep. Each is the exact fit for its SC<N/4> supercluster
# (N x 8 = 32 x hosts ASICs); on larger mocks they run as the ring-embedded-into-a-larger-graph
# case. 96 reuses the SC24 exact-fit descriptor from the SC24 entries below.
MGD_BLITZ_96="${MGD_SUBTORUS}/subtorus_sc24_4x2_pipeline_96stage_ring_mesh_graph_descriptor.textproto"
MGD_BLITZ_112="${MGD_SUBTORUS}/subtorus_sc28_4x2_pipeline_112stage_ring_mesh_graph_descriptor.textproto"
MGD_BLITZ_128="${MGD_SUBTORUS}/subtorus_sc32_4x2_pipeline_128stage_ring_mesh_graph_descriptor.textproto"
MGD_BLITZ_144="${MGD_SUBTORUS}/subtorus_sc36_4x2_pipeline_144stage_ring_mesh_graph_descriptor.textproto"

GTEST_GALAXY_LAYOUT_CHECK="ControlPlaneFixture.TestGalaxyLayoutCheck"
GTEST_GALAXY_CORNER_PINS="ControlPlaneFixture.TestGalaxyCornerPins"
GTEST_PIPELINE_BUILDER_CHECK="ControlPlaneFixture.TestPipelineBuilderCheck"
GTEST_SUBTORUS_2X4_PIPELINE="${GTEST_GALAXY_LAYOUT_CHECK}:ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
GTEST_PREFILL_RR="${GTEST_GALAXY_LAYOUT_CHECK}:MultiHost.TestSubtorus4x4RingRingPrefillMgd"
GTEST_SUBTORUS_8X4_PIPELINE="${GTEST_GALAXY_LAYOUT_CHECK}:ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
GTEST_SUBTORUS_4X4_PIPELINE="${GTEST_GALAXY_LAYOUT_CHECK}:MultiHost.TestSubtorus4x4PipelineMgdPinningsExact:ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
GTEST_SINGLE_GALAXY_SLICE="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
GTEST_SINGLE_GALAXY_BLITZ="${GTEST_GALAXY_LAYOUT_CHECK}:ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
GTEST_SINGLE_GALAXY_2X2_RING="${GTEST_GALAXY_LAYOUT_CHECK}:ControlPlaneFixture.Test2x2StageRingPipelineOnSingleGalaxy"
GTEST_SINGLE_GALAXY_2X2_Z="ControlPlaneFixture.Test2x2StageRingForcedOntoZByConfigTorus"
# Llama 8b pod MGDs (40 host ranks): layout + corner pins + pod CP init; omit TestPipelineBuilderCheck
# (40-stage resolve_graph_layout ring does not finish in reasonable time on these MGDs).
GTEST_LLama_8B_POD_LAYOUT="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}"
GTEST_LLama_8B_1X2_POD="MultiHost.TestLlama8b1x2PodControlPlaneInit:${GTEST_LLama_8B_POD_LAYOUT}"
GTEST_LLama_8B_2X1_POD="MultiHost.TestLlama8b2x1PodControlPlaneInit:${GTEST_LLama_8B_POD_LAYOUT}"

run_group() {
  if [[ "$GROUP" == "all" || "$GROUP" == "$1" ]]; then
    CURRENT_GROUP="$1"
    return 0
  fi
  return 1
}

# Run one test command; with --keep-going record failures and continue.
# Uses explicit status checks (not ERR trap) because set -e still aborts inside
# if/then blocks even when ERR returns 0.
run_test() {
  local cmd_str
  cmd_str=$(printf '%q ' "$@")
  if [[ -n "$GREP_FILTER" && "$cmd_str" != *"$GREP_FILTER"* ]]; then
    return 0
  fi
  if [[ -n "$GREP_EXCLUDE" && "$cmd_str" == *"$GREP_EXCLUDE"* ]]; then
    return 0
  fi
  echo "+ [${CURRENT_GROUP}] ${cmd_str% }" >&2
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  local out status had_errexit=0
  out=$(mktemp)
  # errexit has to be off across the invocation. `set -e` aborts on a failing command in an
  # if/else body, so without this the status check below is never reached: the first failing
  # test kills the script, nothing lands in FAILURES, and --keep-going does nothing. Remember the
  # caller's errexit state and restore exactly that: when sourced into an interactive shell this
  # must not turn errexit ON, or the nonzero return from a failing ad-hoc test closes the shell.
  [[ $- == *e* ]] && had_errexit=1
  set +e
  # Optional wall-clock cap. One MPI rank that fatals while another sits in a barrier
  # deadlocks prterun forever; this turns that into a failed command instead of a hang.
  # No --foreground: that signals only tt-run itself, and killing the launcher leaves its
  # ranks orphaned and spinning in MPI finalize. The default puts the command in its own
  # process group so the whole rank set is torn down.
  if [[ -n "${TT_FABRIC_TEST_TIMEOUT:-}" ]]; then
    timeout --kill-after=30s "${TT_FABRIC_TEST_TIMEOUT}" "$@" 2>&1 | tee "$out"
  else
    "$@" 2>&1 | tee "$out"
  fi
  status=${PIPESTATUS[0]}
  if [[ $had_errexit -eq 1 ]]; then set -e; fi
  # A --gtest_filter that matches nothing exits 0, so a suite that was renamed, dropped from
  # sources.cmake, or compiled into a different build tree reads as a pass. This gtest is too
  # old for --gtest_fail_if_no_test_selected, hence matching on the summary line.
  if [[ $status -eq 0 && "$cmd_str" == *--gtest_filter=* ]] &&
    grep -q "0 tests from 0 test suites ran" "$out"; then
    echo "error: gtest filter matched no tests" >&2
    status=1
  fi
  rm -f "$out"
  if [[ $status -ne 0 ]]; then
    FAILURES+=("[${CURRENT_GROUP}] exit ${status}: ${cmd_str% }")
    if [[ "$KEEP_GOING" -eq 0 ]]; then
      _fabric_cpu_only_abort "$status"
    fi
  fi
}

print_failure_summary() {
  local failure_count=${#FAILURES[@]}
  if [ "$failure_count" -eq 0 ]; then
    return 0
  fi
  echo "=c======================================" >&2
  echo " Failed commands (${failure_count}):" >&2
  echo "========================================" >&2
  local failure
  for failure in "${FAILURES[@]}"; do
    printf '%s\n' "$failure" >&2
  done
  _fabric_cpu_only_abort 1
}

# When sourced, stop here: paths/vars/run_test are available; tests are not run.
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  return 0
fi

# Parse arguments
GROUP="all"
PARALLEL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --group)
      if [[ $# -lt 2 ]]; then
        echo "--group requires a value" >&2; exit 1
      fi
      GROUP="$2"; shift 2 ;;
    --parallel) PARALLEL=1; shift ;;
    --keep-going) KEEP_GOING=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --grep)
      if [[ $# -lt 2 ]]; then
        echo "--grep requires a value" >&2; exit 1
      fi
      GREP_FILTER="$2"; shift 2 ;;
    --grep-exclude)
      if [[ $# -lt 2 ]]; then
        echo "--grep-exclude requires a value" >&2; exit 1
      fi
      GREP_EXCLUDE="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

CURRENT_GROUP="$GROUP"

VALID_GROUPS="all unit phys-grouping control-plane t3k wh-galaxy bh-6u bh-single-galaxy bh-dual-galaxy bh-subtorus bh-subtorus-sc16 bh-subtorus-sc20 bh-fsd-reliability bh-sp4-glx bh-blitz-decode bh-pod-pipeline bh-ring-stress bh-heterogeneous pipeline-placement bh-misc fabric-builder fabric-builder-inter-domain teardown-sanity-mpi teardown-sanity-ttmetal"
if ! echo "$VALID_GROUPS" | tr ' ' '\n' | grep -qx "$GROUP"; then
  echo "Invalid --group value '$GROUP'. Valid groups: $VALID_GROUPS" >&2; exit 1
fi

# When running all groups in parallel, self-invoke once per group in the background.
# Each group's output goes to a temp file; logs are cat'd sequentially at the end
# so parallel execution doesn't mangle the output.
if [[ "$GROUP" == "all" && "$PARALLEL" -eq 1 ]]; then
  GROUPS=(
    unit phys-grouping control-plane t3k wh-galaxy
    bh-6u bh-single-galaxy bh-dual-galaxy
    bh-subtorus bh-subtorus-sc16 bh-subtorus-sc20 bh-fsd-reliability bh-sp4-glx bh-blitz-decode bh-pod-pipeline bh-ring-stress bh-heterogeneous pipeline-placement bh-misc fabric-builder fabric-builder-inter-domain
    teardown-sanity-mpi teardown-sanity-ttmetal )
  tmpdir=$(mktemp -d)
  trap 'rm -rf "$tmpdir"' EXIT
  pids=()
  keep_going_args=()
  if [[ "$KEEP_GOING" -eq 1 ]]; then
    keep_going_args=(--keep-going)
  fi
  for g in "${GROUPS[@]}"; do
    "$0" --group "$g" "${keep_going_args[@]}" >"$tmpdir/$g.log" 2>&1 &
    pids+=($!)
  done
  exit_code=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "FAILED: group ${GROUPS[$i]}" >&2; exit_code=1; }
  done
  # Print each group's log sequentially so output is clean and readable
  for g in "${GROUPS[@]}"; do
    echo "========================================"
    echo " Group: $g"
    echo "========================================"
    cat "$tmpdir/$g.log"
  done
  exit $exit_code
fi

# Test commands below use run_test for failure handling; disable errexit here.
set +e

####################################
# Unit tests
####################################
if run_group "unit"; then

run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/wormhole_N150.yaml ./build/test/tt_metal/distributed/distributed_mpi_cleanup_tests --gtest_filter="MpiResourceCleanupTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FabricTopologyHelpers*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MockClusterTopologyFixture*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_cluster_desc/6u_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MockClusterTopologyFixture*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/2x2_n300_cluster_desc/2x2_n300_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MockClusterTopologyFixture*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_cluster_desc/6u_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="RoutingTableValidation*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="StreamAssignmentTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MasterRouterSelectionTest.*"
# The allocator picks its buffer slot table by the arch the HAL reports, so run it once per arch.
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FabricStaticSizedChannelsAllocatorTest.*:PeerReceiversBySenderVcTest.*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/p100_cluster_desc/p100_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FabricStaticSizedChannelsAllocatorTest.*:PeerReceiversBySenderVcTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FabricSlotAllocatorTest.*:FabricTridAllocatorTest.*"
# Per-router channel layouts and the fabric graph (host-only; the mock builds are in fabric-builder).
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="RouterChannelLayoutsTest.*:FabricLaunchGateTest.*:DownstreamRingSizes.*:FabricChannel*:FabricSlotPolicy*:FabricGraph*"
# Multi-host pre-router-sync barrier (host-only).
run_test mpirun --mca btl self,tcp -np 4 --allow-run-as-root --oversubscribe ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FabricHostSyncTest.*"

# LogicalToPhysicalConversionFixture used to be run here. Its file,
# fabric_router/test_control_plane_logical_to_physical.cpp, is in no sources.cmake and does not
# compile: the APIs it covers (build_mesh_adjacency_map,
# convert_{1d,2d}_mesh_adjacency_to_row_major_vector) no longer exist. The filter matched nothing and
# exited 0, so this line reported a pass for zero tests. Reviving it means rewriting it against the
# current mapper API.
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MeshGraphDescriptorTests*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologySolverTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologySatEncoderTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperUtilsTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="AdjacencyGuidedPlacement.*"
run_test python3 -m pytest tests/ttnn/distributed/test_rank_cpu_affinity.py
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="PhysicalGroupingDescriptorTests*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="PhysicalDescriptorBuilder.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ChannelTrimmingScenarios/ChannelTrimmingScenarioRulesTest.*:ChannelTrimmingFastPath.*:ChannelTrimmingGlobalOverride.*:ChannelTrimmingForwardedMask.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="PhysicalNodeIdTest.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="PhysicalSystemDescriptorDiff.*"
run_test ./build/test/tools/scaleout/test_factory_system_descriptor --gtest_filter="Cluster.TestFactorySystemDescriptorSingleNodeTypes"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FsdHostFilter.*"
run_test ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FsdChipsAbsentFromLive.*"
run_test ./build/test/tools/scaleout/test_factory_system_descriptor --gtest_filter="Cluster.TestGenerate*ClusterDescriptorFromFSD:Cluster.TestNodeTypeArchitectureAndBoardRevision"
run_test python3 -m pytest tests/ttnn/distributed/test_ttrun.py

fi # unit

######################################
# Physical Grouping tests
######################################
if run_group "phys-grouping"; then

# Physical Grouping Descriptor tests with real PSDs (using tt-run)
run_test tt-run --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --rank-binding "${BH_GALAXY_SP4_RANK_BINDINGS}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="PhysicalGroupingDescriptorSP4Tests*"
# PhysicalGroupingDescriptorDualT3kTests used to be run here against the dual-T3k mock. The fixture
# class still exists in test_physical_grouping_descriptor.cpp but has no TEST_F cases on main, so the
# filter matches zero tests; plain gtest exited 0 and this line silently reported a pass until the
# zero-tests guard in run_test surfaced it. Re-add the invocation when the suite grows tests again.

# map_multi_mesh_to_physical with SP4 GLX mock (16 ranks; tt-run)
run_test tt-run --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --rank-binding "${BH_GALAXY_SP4_RANK_BINDINGS}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperUtilsTest.MapMultiMeshToPhysical_Sp4Glx*"

# map_multi_mesh_to_physical with single BH galaxy (32 ASICs, torus XY links; no tt-run).
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperUtilsTest.MapMultiMeshToPhysical_SingleBHGalaxy_*:PhysicalGroupingDescriptorTests.GetValidGroupingsForMGD_SinglePod4x4LineLinePrefersSingleHost"

######################################
# Topology Mapper tests
######################################
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="T3kTopologyMapperCustomMapping/*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.T3kMeshGraphTest*"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="LinkHealthTest.*"

# ControlPlane's link-health surface with no factory descriptor -- the configuration every caller is in
# today. Walks the whole surface, because a forwarder missing its null check segfaults by default.
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.NoFactoryDescriptor*:ControlPlaneFixture.RefreshWithout*"

run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/n300_cluster_desc/n300_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.N300MeshGraphTest"
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/p100_cluster_desc/p100_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.P100MeshGraphTest"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_dual_host/6u_dual_host_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/dual_galaxy_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.DualGalaxyBigMeshTest"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb_4x4/bh_qb_4x4_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/bh_qb_4x4_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.BHQB4x4*MeshGraphTest"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/wormhole/wh_closetbox/wh_closetbox_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/wh_closetbox_3pod_ttswitch_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.ClosetBox3PodTTSwitchHostnameAPIs"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_dual_host/6u_dual_host_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/dual_galaxy_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.Pinning*"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/wormhole/wh_closetbox/wh_closetbox_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/wh_closetbox_3pod_ttswitch_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperTest.ClosetBoxSuperpod*PolicyTest"

fi # phys-grouping

######################################
# Control Plane / Single Host Tests
######################################
if run_group "control-plane"; then

run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_cluster_desc/6u_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.*SingleGalaxy*
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/wh_galaxy_y_wrap_only_cluster_desc/wh_galaxy_y_wrap_only_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.ProbeWormholeSingleGalaxyAutoDiscoveryFullCoverage
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.*T3k*
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=T3kCustomMeshGraphControlPlaneTests*
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/2x2_n300_cluster_desc/2x2_n300_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.*Custom2x2*
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/2xp150_disconnected_cluster_desc/2xp150_disconnected_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestControlPlaneInitNoMGD
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/4xn300_disconnected_cluster_desc/4xn300_disconnected_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestControlPlaneInitNoMGD
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml TT_MESH_GRAPH_DESC_PATH=tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml TT_MESH_GRAPH_DESC_PATH=tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_torus_xy_graph_descriptor.textproto TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins

fi # control-plane

######################################
# T3K Tests
######################################
if run_group "t3k"; then

# Dual T3K Multi-host
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/dual_t3k_ci/dual_t3k_ci_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual2x4ControlPlaneInit:MultiHost.DualT3kInterMeshFabricConfigCompatibility"
# t3k_dual_host is a physically distinct dual-T3K cluster from dual_t3k_ci (same logical
# 2x4 mapping, different asic_ids/hostnames), so it has its own test + golden.
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_dual_host/t3k_dual_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual2x4T3kDualHostControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_dual_host/t3k_dual_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual2x4Fabric2DSanity"
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_t3k_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_dual_host/t3k_dual_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual2x4RemoteTransferDispatchChannels"

# Split 2x2 T3K Multi-host
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestSplit2x2ControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestSplit2x2Fabric2DSanity"
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestSplit2x2RemoteTransferDispatchChannels"

# T3K 2x2 Assign Z Direction Multi-host
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_assign_z_direction_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.T3K2x2AssignZDirectionControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/t3k_2x2_assign_z_direction_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.T3K2x2AssignZDirectionFabric2DSanity"
# Cross-rank parity guards (config + all three channel-geometry env knobs) on the dual-galaxy (multi-mesh)
# graph. All four are negative tests (each expects a consistent TT_FATAL on every rank) and share one launch.
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/dual_glx_2.5d_torus/dual_glx_2.5d_torus_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.BHDualGalaxyFabricConfigMismatchAcrossRanksFatal:MultiHost.BHDualGalaxyNonUniformFabricEnvAcrossRanksFatal:MultiHost.BHDualGalaxyNonUniformMeshPassThroughAcrossRanksFatal:MultiHost.BHDualGalaxyNonUniformMaxPayloadAcrossRanksFatal"

# Negative test: two assign_z boundaries contend for one chip's Z lane -> control-plane init must fail
# (validated on every rank). Hard rank binding (4x 1x2 meshes, TT_VISIBLE_DEVICES 0..3) pins placement.
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml tt-run --rank-binding tests/tt_metal/distributed/config/t3k_assign_z_conflict_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.T3KAssignZConflictStrictFatal"
# Same conflict under a RELAXED policy: init succeeds, both boundaries resolve zero (#56762).
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_cluster_desc.yaml tt-run --rank-binding tests/tt_metal/distributed/config/t3k_assign_z_conflict_relaxed_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.T3KAssignZConflictLosingBoundaryResolvesZero"

# Big mesh 2x4 T3K Multi-host
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_2x4_big_mesh_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/2x4_multiprocess_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/test_system_health --gtest_filter="Cluster.ReportIntermeshLinks"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_2x4_big_mesh_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/2x4_multiprocess_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/test_physical_discovery --gtest_filter="PhysicalDiscovery.*"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_2x4_big_mesh_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/2x4_multiprocess_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBigMesh2x4ControlPlaneInit"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_2x4_big_mesh_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/2x4_multiprocess_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBigMesh2x4Fabric2DSanity"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/t3k_cluster_desc/t3k_2x4_big_mesh_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/2x4_multiprocess_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBigMesh2x4RemoteTransferDispatchChannels"

# BHQB4x4 Multi-host
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_qb_4x4_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb_4x4/bh_qb_4x4_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBHQB4x4ControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_qb_4x4_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb_4x4/bh_qb_4x4_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBHQB4x4RelaxedControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_qb_4x4_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb_4x4/bh_qb_4x4_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBHQB4x4Fabric2DSanity"
# Fabric-config parity on the BIG 4x4 single mesh spanning 4 ranks: ranks disagree on the (MGD-unset, so
# override-resolved) config for mesh 0 -> per-mesh agreement guard must TT_FATAL on every rank. Negative test.
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_qb_4x4_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb_4x4/bh_qb_4x4_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.BHQB4x4NonUniformFabricConfigAcrossRanksFatal"

# Closet Box Tests
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/wormhole/wh_closetbox/wh_closetbox_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/wh_closetbox_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/test_system_health --gtest_filter="Cluster.ReportIntermeshLinks"
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/wormhole/wh_closetbox/wh_closetbox_cluster_desc_mapping.yaml --rank-binding tests/tt_metal/distributed/config/wh_closetbox_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/test_physical_discovery --gtest_filter="PhysicalDiscovery.*"

# Closet Box 3Pod TT-Switch tests
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/wh_closetbox_3pod_ttswitch_mgd.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/wormhole/wh_closetbox/wh_closetbox_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestClosetBox3PodTTSwitchControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/wh_closetbox_3pod_ttswitch_mgd.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/wormhole/wh_closetbox/wh_closetbox_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestClosetBox3PodTTSwitchAPIs"

fi # t3k

######################################
# WH Galaxy Tests
######################################
if run_group "wh-galaxy"; then

# Dual Galaxy
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_dual_host/6u_dual_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDualGalaxyControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/dual_galaxy_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_dual_host/6u_dual_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDualGalaxyFabric2DSanity"

# 6U Split Galaxy tests (8x2 and 4x4)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_8x2_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_cluster_desc/6u_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.Test6uSplit8x2ControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/dual_4x4_mesh_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_cluster_desc/6u_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.Test6uSplit4x4ControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck"

# Quad Galaxy Multi-host
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/quad_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_quad_host/6u_quad_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestQuadGalaxyControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/quad_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/wormhole/6u_quad_host/6u_quad_host_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestQuadGalaxyFabric2DSanity"

fi # wh-galaxy

######################################
# BH Galaxy: 6U legacy (8x4 single-host shape)
######################################
if run_group "bh-6u"; then

run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/bh_galaxy_8x4_2x2_hosts_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_6u_cluster_desc/bh_6u_cluster_desc.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins

fi # bh-6u

######################################
# BH Galaxy: single galaxy (32 ASICs)
# Per-host-sliced MGDs 1x1/1x2/2x2/4x2; dual-pod intermesh; 4-stage Blitz ring
# (RING+LINE on subtorus, LINE+LINE on non-subtorus).
# Cluster mocks: revAB (aisle D, non-subtorus), revC (aisle C, non-subtorus), revC subtorus (aisle C / aisle D).
######################################
if run_group "bh-single-galaxy"; then

for mock in \
    "${SC16_REVAB_AISLED_SINGLE_GALAXY_CLUSTER_DESC}" \
    "${SC16_REVC_AISLEC_SINGLE_GALAXY_CLUSTER_DESC}" \
    "${SC16_REVC_SUBTORUS_AISLED_SINGLE_GALAXY_CLUSTER_DESC}" \
    "${SC20_REVC_SUBTORUS_AISLEC_SINGLE_GALAXY_CLUSTER_DESC}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_1x1_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_SLICE}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_SLICE}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_SLICE}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_SLICE}"

  # 4-stage ring of 4x2 stages. RING+LINE needs subtorus wrap (issue #47718).
  # LINE+LINE sits on one tray per stage and is valid on non-subtorus galaxies.
  if [[ "${mock}" == *subtorus* ]]; then
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_single_galaxy_4x2_ring_4stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_BLITZ}"
  else
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_single_galaxy_4x2_line_4stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_BLITZ}"
  fi

  # 4-stage ring of 2x2 RING+LINE stages: MGD-declared RING on a 2-device dimension stays allowed
  # (issue #54650 reserves ports only for fabric-config-driven torus axes) and routing planes are
  # not downgraded. Subtorus-only: RING on a 2-device dim still needs wrap (#47718).
  if [[ "${mock}" == *subtorus* ]]; then
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_single_galaxy_2x2_ring_4stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_2X2_RING}"
  fi

  # 4-stage ring of 2x2 LINE+LINE stages with FABRIC_2D_TORUS_XY on top: both planar axes are
  # config-driven torus axes, so every N/S/E/W edge port is reserved (issue #54650) and the
  # inter-mesh ring must come up entirely on Z-direction routers.
  if [[ "${mock}" == *subtorus* ]]; then
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_single_galaxy_2x2_line_4stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SINGLE_GALAXY_2X2_Z}"
  fi
done

# Pipeline of three one-chip meshes (one rank per chip) linked over plain N/E/S/W ports.
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml tt-run --rank-binding tests/tt_metal/distributed/config/bh_galaxy_1x1_chain_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.BHGalaxy1x1MeshChainRoutingPlanes"

fi # bh-single-galaxy

######################################
# BH Galaxy: dual galaxy (64 ASICs)
# 1_pod 16x8 torus mock + SP4 GLX dual_2x2 slice; torus XY; experimental; Z fallback.
######################################
if run_group "bh-dual-galaxy"; then

run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${POD_16X8_BH_GALAXY_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
# Layout check derives the MGD-implied fabric config (torus MGD -> FABRIC_2D_TORUS_XY + RELAXED), matching
# the MultiHost torus query test, so both share one slow-dispatch process without a fabric-config clash.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/dual_bh_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/dual_glx_2.5d_torus/dual_glx_2.5d_torus_cluster_desc_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="*TestBHGalaxyTorusXYControlPlaneQueries*:ControlPlaneFixture.TestGalaxyLayoutCheck"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_experimental_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${DUAL_BH_GALAXY_EXPERIMENTAL_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.BHDualGalaxyControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins"
run_test tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_experimental_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${DUAL_BH_GALAXY_EXPERIMENTAL_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.BHDualGalaxyFabric2DSanity"
run_test tt-run --mock-cluster-rank-binding "${DUAL_4X8_Z_FALLBACK_CLUSTER_DESC_MAPPING}" --rank-binding tests/tt_metal/distributed/config/dual_4x8_z_fallback_rank_bindings.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual4x8ZDirectionFallbackControlPlaneInit"

fi # bh-dual-galaxy

######################################
# BH Galaxy: subtorus Rev C quad mock (128 ASICs)
# Per-host layout checks, subtorus MGDs, Blitz pipelines, dual_4x16 intermesh.
######################################
if run_group "bh-subtorus"; then

# Per-host layout checks (8 ASICs: 2x4 RING+RING / 4x2 LINE+RING)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_2x4_ring_ring_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x2_line_ring_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_PIPELINE_BUILDER_CHECK}"
# Phase 1 / Phase 2 regression (tenstorrent/tt-metal#59722): two pinned 4x4 meshes split [1,2] on a TWO-host
# mock. The single solve (Phase 1, whole hosts visible) seats the edge mesh across the host pair on the
# `_hostedge` seat; the control plane (Phase 2, each rank sees only its TT_VISIBLE_DEVICES, so no 32-chip
# host embeds and no `_hostedge` seat exists) must map the same rank bindings. Today it orients the plain
# seat blind and fails with "Graph specified in MGD could not fit ... (a mesh has no grouping variants)":
# this test is RED until Phase 2 recovers the host geometry from what it discovers. The MGD header
# documents the placement; the mapping file is the d02u08 + d02u02 pair.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4x2_ring_line_1x2_two_profile_pins_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${MGD_SUBTORUS}/SC2_32x4_revC_subtorus_aisleD_d02u08_d02u02_mapping.yaml" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}"
# Subtorus single-galaxy grouping MGDs (16–32 ASICs)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x8_ring_ring_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_ring_ring_1x1_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_ring_ring_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_ring_ring_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_PIPELINE_BUILDER_CHECK}"
# Subtorus Blitz decode pipeline MGDs (16-stage 4x2 RING+LINE)
# Original single-pod Blitz decode MGDs on subtorus mock (16-stage 2x4 pipelines, CPU-only test descriptors)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_single_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_2X4_PIPELINE}"
# Quad-galaxy 4x4 split-host / 8x4 full-galaxy torus pipelines (8- and 4-stage) on subtorus mock
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_pipeline_8stage_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_4X4_PIPELINE}"
# Prefill [RING,RING] 4x4 carve: 8 stages on a 4-Galaxy pod, 3 stages (torus, seam, torus) on a neighbouring pair
for mock in \
    "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_PREFILL_RR}/sc4_4x4_rr_mgd.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_PREFILL_RR}"
done
for mock in \
    "${SC2_REVC_SUBTORUS_AISLEC_PAIR_MAPPING}" \
    "${SC2_REVAB_SUBTORUS_AISLEC_PAIR_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_PREFILL_RR}/sc2_4x4_rr_mgd.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_PREFILL_RR}"
done
# Placement exchange of the prefill ops on the two-host seam mesh: both ranks must agree on every chip's placement, and a
# local_record failure injected on one rank must raise on both.
for mock in \
    "${SC2_REVC_SUBTORUS_AISLEC_PAIR_MAPPING}" \
    "${SC2_REVAB_SUBTORUS_AISLEC_PAIR_MAPPING}"; do
  run_test tt-run --mesh-graph-descriptor "${MGD_PREFILL_RR}/sc2_4x4_rr_seam_mgd.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/ttnn/multiprocess/unit_tests_dual_rank_4x4_ring
done
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_8x4_pipeline_4stage_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_8X4_PIPELINE}"

# Quad-galaxy mixed 4x8+4x4+4x2 10-stage ring (128 ASICs) on subtorus mock. Mapping, layout check and
# pipeline builder pass; the corner-pin check is intentionally omitted (a heterogeneous multi-stage graph
# has no single galaxy-corner invariant -- e.g. mesh 9 chip 7 legitimately lands off asic_location 1).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_quad_galaxy_4x8_4x4_4x2_10stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder:ControlPlaneFixture.TestGalaxyLayoutCheck"

# Llama + audio quad 7-mesh ring (3x 4x8 RING+LINE + 2x 4x2 RING+LINE + 2x 2x2 audio, 120/128 ASICs).
# Heterogeneous multi-mesh ring with STRICT inter-mesh links: the ring closes and the whole graph maps
# (Phase-1 control-plane init). Only the two 2x2 audio meshes are pinned (tray 4). Verified on all four
# SC4 single-pod (128-ASIC quad) mocks: revAB aisle-C/D and revC aisle-C/D.
# The unpinned copy of this graph runs in the bh-heterogeneous group.
for mock in \
    "${SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVAB_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_4galaxy_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}"
done
# Quad-galaxy heterogeneous 4x8+4x2 10-stage ring (128 ASICs): 2x 4x8 RING+RING + 8x 4x2 RING+LINE on subtorus mock.
# Homogeneous 4x2 hops use NESW (no assign_z_direction); heterogeneous 4x8<->4x2 hops use assign_z_direction.
# Runs the pipeline-builder and layout checks. Corner-pin checks are not run because the corner-fold
# invariant (mesh endpoints must map to asic_location 1 / trays 1-4) does not hold for the 4x2 mesh
# endpoints.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x8_2x4_10stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder:ControlPlaneFixture.TestGalaxyLayoutCheck"
# Dual 4x16 quad-galaxy intermesh (128 ASICs): M0 1x8 hosts + M1 2x16 hosts, 4 intermesh links
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_4x16_blitz_test.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder:ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins"
# Dual 4x16 Finding-A capture: RELAXED copy of the same MGD so init warns instead of dead-locking, letting the
# collective cross-rank consistency helper observe the rank-divergent resolved count (min=3 vs max=4 pre-fix).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=300 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_4x16_blitz_test_relaxed.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestDual4x16RelaxedFindingAConsistency"
# Quad BH galaxy subtorus (128 ASICs, 32x4 RING+RING on quad subtorus mock)
# TODO(https://github.com/tenstorrent/tt-metal/issues/49275): TestPipelineBuilderCheck is omitted here: the 32x4 RING pipeline is a 4-stage ring
# over the 4 host slices (8x4 each), so it needs the torus wrap (row 31 <-> row 0, i.e. submesh 3 <-> submesh 0) to close.
# On this single-pod mock that wrap has no direct ethernet link (discover_connections sees a line
# 0-1-2-3, not a ring; get_chip_neighbors returns 0 neighbors for the 3<->0 pair even though routing
# finds a multi-hop path), so resolve_graph_layout cannot place the loopback edge. Not a routing-plane
# limit (the wrap direction has active planes) — the physical wrap link is simply absent on 1 pod.
# Layout + corner-pin checks still run and pass.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_32x4_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins

# gemma_4galaxy (128 ASICs: eight 4x4 RING/RING, 1 host [1,1] + 7 host [4,1]) and the two-4x4
# single-galaxy MGD (M0->Middle / M1->Edge pinned), mapped across the revAB + revC SC4 subtorus quad mocks.
# Both are split-host 4x4 layouts; TestGalaxyLayoutCheck auto-detects split-host vs two-tray 4x4.
for mock in \
    "${SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/gemma_4galaxy_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/two_4x4_single_galaxy_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}"
done

fi # bh-subtorus

######################################
# BH Galaxy: subtorus SC16 superpod (subtorus_sc16, 16 MPI ranks, 512 ASICs)
# Full 2x4 / 4x4 / 8x4 pipeline rings and 32x4 quad torus on the full subtorus mock.
######################################
if run_group "bh-subtorus-sc16"; then

# 2x4 = 64-stage ring (8 ASICs/stage, 4x2 RING+LINE), 4x4 = 32-stage ring (16 ASICs/stage), 8x4 = 16-stage ring (32 ASICs/stage)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=120 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_2X4_PIPELINE}"
# Inter-mesh port assignment golden check: this SC16 superpod ring closes, so every boundary resolves and the
# golden comparison runs (unlike the SC36 Aisle D subtorus slices, which fatal on one-sided boundaries).
# Guards against the port determination changing or becoming host-dependent.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=120 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.SC16BlitzSuperpodIntermeshPortAssignment"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_pipeline_32stage_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_4X4_PIPELINE}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_8x4_pipeline_16stage_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_8X4_PIPELINE}"
# Full 32x4 quad torus (16 MPI ranks, 8x2 host grid)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_32x4_8x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins:${GTEST_PIPELINE_BUILDER_CHECK}

fi # bh-subtorus-sc16

# Factory-descriptor reliability.
# A matching descriptor reports no downed links. The 4-host pod deletes three same-host cables and
# one cross-host cable. The subtorus connection the mesh graph does not use is unused. The torus
# connection (four cables down to three) and the mesh connection (two cables down to one) stay downed.
#
# Asset choice matters, and most of the superclusters in tt-cluster-descriptors cannot be used for the
# matching runs: their FSD and their cluster descriptors disagree about what the hosts are called, so the
# host filter correctly refuses the descriptor before any of this is exercised. SC36_*_aisleD said
# cluster_id bh-glx-110-* against an FSD naming bh-glx-120-* until tt-cluster-descriptors#26 (it is used for
# the parity run at the end of this group); the revAB assets drop the rack token entirely
# (bh-glx-c01u02 vs bh-glx-110-c01u02); SC20_32x4_revC_subtorus_aisleC does agree on host names but its FSD
# declares 16 intra-host cables that the host's own cluster descriptor does not have. The two SC16 revC
# systems below are the ones where the FSD and the mock agree exactly.
######################################
if run_group "bh-fsd-reliability"; then

# Healthy-pod tests only; the excluded ones need missing links or an incompatible pairing.
FSD_HEALTHY_FILTER="FactoryDescriptorControlPlaneFixture.*-FactoryDescriptorControlPlaneFixture.ACableTheMeshGraphDoesNotUseIsUnused:FactoryDescriptorControlPlaneFixture.StrictSystemHealthRejectsARelaxedMeshGraph:FactoryDescriptorControlPlaneFixture.MeshGraphCountAboveTheFactoryDropsTheRoutingPlane:FactoryDescriptorControlPlaneFixture.StrictIntermeshAllowsAnUnusedHoleWhenBothDescriptorsCoverTheCount:FactoryDescriptorControlPlaneFixture.AnIncompatibleDescriptorFailsAtIngest:FactoryDescriptorControlPlaneFixture.RelaxedConnectionWithNoFactoryCableIsLogicalOnly"

# Healthy single host against the multi-host FSD; the host filter narrows it to this rank's slice.
FSD_AISLEC_DIR=tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revC_aisleC
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=$FSD_AISLEC_DIR/SC16_32x4_revC_aisleC_cluster_desc/SC16_32x4_revC_aisleC_cluster_desc_bh-glx-110-c01u02_rank_38.yaml TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH=$FSD_AISLEC_DIR/SC16_32x4_revC_aisleC_factory_system_descriptor.textproto TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${FSD_HEALTHY_FILTER}"

# Same on the subtorus FSD, so the wrap-around cables go through the diff too.
FSD_SUBTORUS_POD_DIR=tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revC_subtorus_aisleD
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=$FSD_SUBTORUS_POD_DIR/SC16_32x4_revC_subtorus_aisleD_cluster_desc/SC16_32x4_revC_subtorus_aisleD_cluster_desc_bh-glx-110-d02u02_rank_0.yaml TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH=$FSD_SUBTORUS_POD_DIR/SC16_32x4_revC_subtorus_aisleD_factory_system_descriptor.textproto TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${FSD_HEALTHY_FILTER}"

# Healthy four-host pod, one mesh per host: same-host cables are intramesh, cross-host intermesh.
FSD_QUAD_HOST_MGD="${MGD_CUSTOM}/fsd_quad_host_mesh_graph_descriptor.textproto"
FSD_QUAD_HOST_DESCRIPTOR="$FSD_SUBTORUS_POD_DIR/SC16_32x4_revC_subtorus_aisleD_factory_system_descriptor.textproto"

run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${FSD_QUAD_HOST_MGD}" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${FSD_HEALTHY_FILTER}"

# KNOWN FAILURE to fix: a 4x8 mesh over [2,2] host ranks seats whole on one host, and the rank-split
# hostnames (__rank<N>) no longer join the FSD even though the descriptor is the right one.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x8_ring_ring_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${FSD_HEALTHY_FILTER}"

# Missing-links pod: holes the mesh graph still needs stay downed, holes past its count are unused.
FSD_MISSING_LINKS_MAPPING="${FSD_SUBTORUS_POD_DIR}/SC16_32x4_revC_subtorus_aisleD_missing_links/SC16_32x4_revC_subtorus_aisleD_missing_links_mapping.yaml"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${FSD_QUAD_HOST_MGD}" --mock-cluster-rank-binding "${FSD_MISSING_LINKS_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FactoryDescriptorControlPlaneFixture.ACableTheMeshGraphDoesNotUseIsUnused:FactoryDescriptorControlPlaneFixture.StrictSystemHealthRejectsARelaxedMeshGraph"

# Mesh graph asks for more channels than the factory has: planes drop to the factory count.
FSD_QUAD_HOST_INTRA4_MGD="${MGD_CUSTOM}/fsd_quad_host_intra_count4_mesh_graph_descriptor.textproto"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${FSD_QUAD_HOST_INTRA4_MGD}" --mock-cluster-rank-binding "${FSD_MISSING_LINKS_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FactoryDescriptorControlPlaneFixture.MeshGraphCountAboveTheFactoryDropsTheRoutingPlane"

# STRICT intermesh with every count covered by both descriptors: the hole is unused, init succeeds.
FSD_QUAD_HOST_STRICT_INTERMESH_MGD="${MGD_CUSTOM}/fsd_quad_host_strict_intermesh_mesh_graph_descriptor.textproto"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${FSD_QUAD_HOST_STRICT_INTERMESH_MGD}" --mock-cluster-rank-binding "${FSD_MISSING_LINKS_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FactoryDescriptorControlPlaneFixture.StrictIntermeshAllowsAnUnusedHoleWhenBothDescriptorsCoverTheCount"

# RELAXED connection the factory never cabled (mesh 0 <-> mesh 2 across the pod ring): zero-link, nothing filed (#56762).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fsd_quad_host_diagonal_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${FSD_MISSING_LINKS_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FactoryDescriptorControlPlaneFixture.RelaxedConnectionWithNoFactoryCableIsLogicalOnly"

# Aisle C host against the aisle D FSD: no common host, refused at ingest.
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=$FSD_AISLEC_DIR/SC16_32x4_revC_aisleC_cluster_desc/SC16_32x4_revC_aisleC_cluster_desc_bh-glx-110-c01u02_rank_38.yaml TT_METAL_FACTORY_SYSTEM_DESCRIPTOR_PATH=$FSD_SUBTORUS_POD_DIR/SC16_32x4_revC_subtorus_aisleD_factory_system_descriptor.textproto TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="FactoryDescriptorControlPlaneFixture.AnIncompatibleDescriptorFailsAtIngest"

# FSD vs live-PSD placement parity. Each mesh graph runs twice on the same mock: mapped on live
# discovery, then mapped on the factory system descriptor (--factory-system-descriptor). On the FSD run
# the hosts, ranks, chip allocation and board revision still come from the live PSD; only the topology
# the mapper places on is the FSD's. Everything the control plane generates (asic_to_fabric_node_mapping,
# intermesh port assignment, chip coordinates) has to come out byte-identical, and the same gtest
# filters as the graphs' bh-subtorus entries (layout check included) have to pass on both runs.
#  - blitz superpod (64 single-host 4x2 meshes) on the full 36-host SC36 revC aisle-D mock + its FSD.
#  - quad-galaxy 4x8/4x4/4x2 10-stage ring (128 ASICs) on the 4-host revC subtorus aisle-D pod + its FSD,
#    where the graph is designed to run; on the 36-host mock it seats mesh 7 on an invalid tray pair and
#    loses the mesh 4 -> 5 cable in live mode too, so it is not a parity question there.
FSD_SC36_AISLED_DIR=tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC36_32x4_revC_subtorus_aisleD
FSD_SC36_AISLED_DESCRIPTOR="$FSD_SC36_AISLED_DIR/SC36_32x4_revC_subtorus_aisleD_factory_system_descriptor.textproto"
# One scratch dir for every parity run, removed on any exit (a failing step without --keep-going aborts
# the script from inside run_test, so an in-line rm would be skipped).
FSD_PSD_PARITY_DIR=$(mktemp -d -t fsd_psd_parity.XXXXXX)
trap 'rm -rf "$FSD_PSD_PARITY_DIR"' EXIT
for parity_case in \
  "fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto|${GTEST_SUBTORUS_2X4_PIPELINE}|${SC36_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}|${FSD_SC36_AISLED_DESCRIPTOR}" \
  "fabric_cpu_only_blitz_quad_galaxy_4x8_4x4_4x2_10stage_ring_mesh_graph_descriptor.textproto|ControlPlaneFixture.TestBlitzDecodePipelineBuilder:ControlPlaneFixture.TestGalaxyLayoutCheck|${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}|${FSD_QUAD_HOST_DESCRIPTOR}"; do
  IFS='|' read -r parity_mgd parity_filter parity_mapping parity_fsd <<<"$parity_case"
  parity_out="$FSD_PSD_PARITY_DIR/${parity_mgd%%_mesh_graph_descriptor.textproto}"
  run_test env TT_METAL_LOGS_PATH=$parity_out/psd TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/${parity_mgd}" --mock-cluster-rank-binding "${parity_mapping}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${parity_filter}"
  run_test env TT_METAL_LOGS_PATH=$parity_out/fsd TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/${parity_mgd}" --mock-cluster-rank-binding "${parity_mapping}" --factory-system-descriptor "${parity_fsd}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${parity_filter}"
  run_test diff -r "$parity_out/psd/generated/fabric" "$parity_out/fsd/generated/fabric"
done

# Offline vs mock parity. Each mesh graph runs on the 16-host SC16 revC subtorus aisle-D mock + its FSD, then
# with tt-run --offline on the FSD alone, which generates the mock cluster descriptors from it. The same gtest
# filters have to pass on both runs, and generated/fabric has to match. The generated descriptors number the
# ASICs and UMD chips themselves, so asic_id lines and the UMD-keyed coordinate files are not compared.
for offline_case in \
  "${MGD_SUBTORUS}/subtorus_32x4_8x2_mesh_graph_descriptor.textproto|${GTEST_GALAXY_LAYOUT_CHECK}:ControlPlaneFixture.TestGalaxyCornerPins:${GTEST_PIPELINE_BUILDER_CHECK}" \
  "${MGD_SUBTORUS}/subtorus_8x4_pipeline_16stage_mesh_graph_descriptor.textproto|${GTEST_SUBTORUS_8X4_PIPELINE}"; do
  IFS='|' read -r offline_mgd offline_filter <<<"$offline_case"
  offline_out="$FSD_PSD_PARITY_DIR/offline_$(basename "${offline_mgd%%_mesh_graph_descriptor.textproto}")"
  run_test env TT_METAL_LOGS_PATH=$offline_out/mock TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${offline_mgd}" --mock-cluster-rank-binding "${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${offline_filter}"
  run_test env TT_METAL_LOGS_PATH=$offline_out/offline TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${offline_mgd}" --factory-system-descriptor "${FSD_QUAD_HOST_DESCRIPTOR}" --offline --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${offline_filter}"
  run_test diff -r -I 'asic_id:' -x 'physical_chip_mesh_coordinate_mapping_*' "$offline_out/mock/generated/fabric" "$offline_out/offline/generated/fabric"
done
rm -rf "$FSD_PSD_PARITY_DIR"
trap - EXIT

fi # bh-fsd-reliability

######################################
# BH Galaxy: SC20 (20-host) subtorus — same ring tests as bh-subtorus-sc16, scaled to 20 hosts.
# Run on both 20-host SUBTORUS mocks (revC subtorus and revAB subtorus); the non-subtorus (flat) revAB
# SC20 mock is not used for these rings (it lacks the torus wrap — see the loop comment below).
######################################
if run_group "bh-subtorus-sc20"; then

# 2x4 = 80-stage ring (8 ASICs/stage), 4x4 = 40-stage ring (16 ASICs/stage), 8x4 = 20-stage ring
# (32 ASICs/stage), plus the full 32x4 5-group torus ring.
#
# Run on both 20-host SUBTORUS mocks: revC subtorus and revAB subtorus. Both provide the torus
# wrap-around links, so the physical grouping packs the full 40 meshes and the rings map (verified: each
# yields "found 40 PSD placement(s)"). The non-subtorus (flat) revAB SC20 mock is intentionally NOT used
# for the rings — it exposes only 12 physical meshes, so e.g. the 40-stage ring (40 logical meshes) fails
# inter-mesh mapping ("target graph is larger with 40 nodes, but global graph only has 12 nodes").
for mock in "${SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" "${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_BLITZ_80}" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_2X4_PIPELINE}"
  # 4x4 40-stage ring: 4x4-split layout + MGD pinning exact (revC/revAB) + pipeline builder.
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_sc20_4x4_pipeline_40stage_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_4X4_PIPELINE}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_sc20_8x4_pipeline_20stage_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_8X4_PIPELINE}"
  # Full SC20 torus: five 32x4 groups wired as a ring (20 hosts).
  # TODO(https://github.com/tenstorrent/tt-metal/issues/49275): TestPipelineBuilderCheck omitted: the 5-group 32x4 ring fails resolve_graph_layout
  # ("no valid submesh assignment found") on the subtorus mocks — a distinct pipeline-builder bug worth
  # investigating. Layout + corner-pin checks still run and pass.
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_sc20_32x4_5group_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
done

# Inter-mesh channel-rule checks on the SC20 80-mesh ring (round-robin allocator). Relaxed: every requested
# boundary must resolve >= 1 channel; the test logs the fulfilled-vs-dropped channel tally. Strict: the same
# ring requesting exactly 2 channels/boundary with STRICT policy must fully resolve (init hard-fails otherwise).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_BLITZ_80}" --mock-cluster-rank-binding "${SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.SC20RelaxedChannelRules"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/blitz_decode_supercluster_20_count2_strict.textproto" --mock-cluster-rank-binding "${SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.SC20Strict2Connections"

fi # bh-subtorus-sc20

######################################
# BH Galaxy: SP4 GLX quad mock (128 ASICs, 32x4)
# Per-host slices, dual_4x16 intermesh, Blitz, 32x4 torus CP/fabric, triple-pod.
######################################
if run_group "bh-sp4-glx"; then

# Per-host-sliced BH galaxy MGDs (pod MGDs in bh-pod-pipeline group)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
# Dual 4x16 quad-galaxy intermesh (M0 1x8 + M1 2x16 hosts, 4 intermesh links)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_single_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
# 64-rank superpod: rank 0 needs ~35 s to map before broadcasting, past the CI-wide 20 s operation timeout.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=120 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
# Llama 8b pod MGDs on the full 16-host SP4 system.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_1x2_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_2x1_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.Test32x4QuadGalaxyControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.Test32x4QuadGalaxyFabric2DSanity"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_glx_split_4x2.textproto --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBHBlitzPipelineControlPlaneInit"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/bh_glx_split_4x2.textproto --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestBHBlitzPipelineFabric2DSanity"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/triple_pod_32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestTriplePod32x4QuadBHGalaxyControlPlaneInit:ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins"
run_test tt-run --mesh-graph-descriptor tt_metal/fabric/mesh_graph_descriptors/triple_pod_32x4_quad_bh_galaxy_torus_xy_graph_descriptor.textproto --mock-cluster-rank-binding "${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="MultiHost.TestTriplePod32x4QuadBHGalaxyFabric2DSanity"

######################################
# Blitz superpod mapping determinism tests (mock cluster / CPU sim — canonical + 5 variations)
# Variations: shuffled mock rank binding, relabeled MGD descriptors, permuted mesh_id in instances/connections.
######################################
AUTOMAPPER_DEFAULT_ARGS=(
  --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/superclusters/blackhole/SC16_32x4_revAB_aisleD/SC16_32x4_revAB_aisleD_mapping.yaml
  --mesh-graph-descriptor tests/tt_metal/tt_fabric/custom_mesh_descriptors/fabric_cpu_only_blitz_superpod_mesh_graph_descriptor.textproto
  --num-variations 5
  --seed 42
  --golden tests/tt_metal/tt_fabric/golden_mapping_files/TestBlitzSuperpodAutoMapperControlPlaneInit.yaml
)
# Optional override: AUTOMAPPER_TEST_ARGS="--num-variations 1 --force-regenerate"
if [[ -n "${AUTOMAPPER_TEST_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  AUTOMAPPER_ARGS=(${AUTOMAPPER_TEST_ARGS})
else
  AUTOMAPPER_ARGS=("${AUTOMAPPER_DEFAULT_ARGS[@]}")
fi
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 python3 tests/scripts/multihost/run_blitz_superpod_automapper_tests.py "${AUTOMAPPER_ARGS[@]}"


fi # bh-sp4-glx

######################################
# BH Galaxy: Blitz decode pipeline coverage (SC16/SC20 x ring-stage counts) + revAB subtorus corner pinnings
######################################
if run_group "bh-blitz-decode"; then

# Per-host-sliced BH galaxy MGDs (pod MGDs in bh-pod-pipeline group)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins
# Dual 4x16 quad-galaxy intermesh (M0 1x8 + M1 2x16 hosts, 4 intermesh links)
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_4x16_blitz_test.textproto" --mock-cluster-rank-binding "${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder:ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestGalaxyCornerPins"
# ---------------------------------------------------------------------------
# Blitz decode pipeline coverage matrix (ControlPlaneFixture.TestBlitzDecodePipelineBuilder).
# Each physical cluster mock x every ring-stage count that fits its mesh-slot budget:
#   16-host SC16 clusters = 64 mesh slots -> up to 16/48/64 stage rings (80 skipped: 80 > 64).
#   20-host SC20 clusters = 80 mesh slots -> up to 16/48/64/80 stage rings.
# (SC4 / 16-slot is covered via the single-pod groups, not here.) Stage MGDs reuse existing in-repo
# blitz ring descriptors (MGD_BLITZ_*). A ring shorter than the cluster's slot count is a
# ring-embedded-into-a-larger-graph mapping -- the host-minimization SAT case guarded by the conflict
# cap; on non-subtorus clusters the ring's closing hop has no direct link and is routed the long way.
# Per-cluster stage exceptions below: SC20 revAB subtorus aisleC keeps 16 + 64 only; SC16 revC subtorus
# aisleC keeps 16 only -- its 48- and 64-stage rings strand (the closing hop lands on a Z-link that the
# host-minimization SAT pass intermittently fails to assign -- "No inter-mesh connection mesh 62->63").
# TODO(#49629): SC16 revC subtorus aisleD 64-stage (superpod MGD) fails the same z-link way after the
# tt-cluster-descriptors uplift -- the ring's closing hop lands on a Z-link the mapper doesn't assign.
# Repro: tt-run --mesh-graph-descriptor .../blitz_decode_mesh_graph_descriptor_superpod.textproto
#   --mock-cluster-rank-binding .../SC16_32x4_revC_subtorus_aisleD/SC16_32x4_revC_subtorus_aisleD_mapping.yaml
#   --gtest_filter="ControlPlaneFixture.TestGalaxyLayoutCheck:ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
# Kept at 16+48 here until #49629 lands; re-add 64 once the Z-link assignment is fixed.
for entry in \
    "SC16_revAB_aisleD:${SC16_REVAB_AISLED_CLUSTER_DESC_MAPPING}:16 48 64" \
    "SC20_revAB_subtorus_aisleC:${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}:16 64" \
    "SC16_revC_subtorus_aisleC:${SC16_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}:16 48 64" \
    "SC16_revC_subtorus_aisleD:${SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}:16 48 64" \
    "SC20_revC_subtorus_aisleC:${SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}:16 48 64 80" ; do
  rest="${entry#*:}"; cluster_map="${rest%%:*}"; stages="${rest#*:}"
  for stage in ${stages}; do
    mgd_var="MGD_BLITZ_${stage}"
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${!mgd_var}" --mock-cluster-rank-binding "${cluster_map}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_2X4_PIPELINE}"
  done
done
# Llama 8b pod MGDs on the full 20-host revAB subtorus system.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_1x2_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_2x1_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"

fi # bh-blitz-decode

######################################
# BH Galaxy: ring-mapping stress test (LONG RUNNING -- own group)
# Blitz-decode ring lengths 16/64 swept over every subtorus cluster mock large
# enough to hold them (a ring of N stages needs N mesh slots = N/4 hosts). Rings shorter than the
# cluster's slot count are the ring-embedded-into-a-larger-graph host-minimization SAT case; the
# length equal to the slot count is the exact-fit packing. The subtorus wrap-around lets every
# length close and map.
# Cluster mocks swept x fitting stage counts:
#   - SC36 revC subtorus aisleD (full 36-host mapping, 144 slots): 16/64 (96-144 disabled, see
#     #51629 note below).
#   - SC36 revAB subtorus aisleC: only 20 of the 36 hosts were captured, so its largest mapping is
#     the SC20 one (80 slots) -- 16/64 only (96+ need >= 24 hosts).
#   - SC28 revC subtorus aisleD (28-host SC28-ring subset of the aisleD capture, 112 slots):
#     16/64 (96/112 disabled, see #51629 note below).
#   - SC24 revC subtorus aisleC (24 hosts, 96 slots; tt-cluster-descriptors #17): 16 only
#     (64 embedded + 96 disabled, see #51629 note below).
# Own shard; see tests/pipeline_reorg/fabric_cpu_only_unit_tests.yaml for the CI budget.
######################################
if run_group "bh-ring-stress"; then

# Per-op mapper watchdog: 300s -- above the worst per-stage solve on CI (~3 min on the slower cpu_medium
# runner) and below the shard step timeout (see tests/pipeline_reorg/fabric_cpu_only_unit_tests.yaml)
# so a stuck solve is caught/reported here rather than cancelled mid-shard by GitHub Actions.
# The 96+ stage rings get the longer SC24-style budget (their solves are much bigger).
RING_STRESS_TIMEOUT=300
LONG_RING_STRESS_TIMEOUT=600
# TODO(https://github.com/tenstorrent/tt-metal/issues/51629): the LONG (96/112/128/144-stage) 4x2
# multimesh rings are DISABLED in this sweep for mapper performance: on these lengths the pipeline
# builder / general-SAT host-minimization solve does not finish in a CI-compatible budget. Measured:
# the 112-stage exact-fit solve was still running after ~5.5 min locally on a 64-core host, and the
# 128-stage ring on the SC36 mock was still solving ~40 min into the cpu_medium CI shard (run
# 33221850239), blowing the 45-min step timeout -- the 600 s TT_METAL_OPERATION_TIMEOUT does not
# cover the phase-1 solve. Re-add "96"/"112"/"128"/"144" to the stage lists below once #51629
# lands. (The standalone SC24 96-stage exact-fit entry further down stays: its solve is ~27 s.)
# ALSO disabled per #51629: 64-stage on the SC24 110-aisleC mock -- the 64-ring-into-96-slots
# embedding hung the mapper >40 min on CI (run 33224879320; solver went silent right after phase-1
# setup) even though 64-into-144 (SC36, ~3 min) and 64-into-80 (SC20 aisleC, ~42 s) solve fine;
# the general-SAT host-minimization cost is erratic in the embedded case.
for entry in \
    "SC36_revC_subtorus_120_aisleD:${SC36_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}:16 64" \
    "SC36_revAB_subtorus_120_aisleC_sc20:${SC20_REVAB_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}:16 64" \
    "SC28_revC_subtorus_120_aisleD:${SC28_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}:16 64" \
    "SC24_revC_subtorus_110_aisleC:${SC24_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}:16" ; do
  rest="${entry#*:}"; cluster_map="${rest%%:*}"; stages="${rest#*:}"
  if [[ ! -f "${cluster_map}" ]]; then
    # Guard against a tt-cluster-descriptors pin that predates the mapping (all current entries are in the pin).
    echo "WARNING: [bh-ring-stress] skipping ${entry%%:*} -- mock mapping not in the pinned tt-cluster-descriptors submodule: ${cluster_map}" >&2
    continue
  fi
  for stage in ${stages}; do
    mgd_var="MGD_BLITZ_${stage}"
    stage_timeout=${RING_STRESS_TIMEOUT}
    if (( stage >= 96 )); then stage_timeout=${LONG_RING_STRESS_TIMEOUT}; fi
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${stage_timeout} tt-run --mesh-graph-descriptor "${!mgd_var}" --mock-cluster-rank-binding "${cluster_map}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestBlitzDecodePipelineBuilder"
  done
done

# Multi-solution host-cap sweep on the same SC36 mock: enumerate --all-solutions for the 32-stage ring, then run
# the host-count gtest (SweepConsumer_SolutionSpansExpectedHosts, asserts 8 galaxies) per solution. #49629 blocks
# the 64-stage superpod on aisleD, so the ring is used. --recover-command 'true' is a no-op (mock, only run on fail).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${RING_STRESS_TIMEOUT} python3 tools/scaleout/sweep_rank_binding_solutions.py \
    --mesh-graph-descriptor "${MGD_BLITZ_32}" \
    --mock-cluster-rank-binding "${SC36_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" \
    --mpi-args "--allow-run-as-root --oversubscribe" \
    --max-solutions 5 \
    --per-solution-timeout ${RING_STRESS_TIMEOUT} \
    --recover-command 'true' \
    -- ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperUtilsTest.SweepConsumer_SolutionSpansExpectedHosts:${GTEST_SUBTORUS_2X4_PIPELINE}"

# Regression: multi-solution enumeration of SPLIT-HOST meshes (8x 4x4 torus meshes, two 2x4 host slices
# each, on the SC4 quad mock — 128 chips / 32 per galaxy = 4 hosts). Split-host meshes partition the hosts
# into more same-rank groups than the chip-count k_min host cap allows, so the capped enumeration is
# infeasible — and with the solver's unique_shapes dedup the first cap-dropped placement's footprint blocks
# every other solution (a ring over all candidate meshes has ONE footprint). Before the enumeration-side
# host-cap fallback this yielded 0 solutions while the single-solve path mapped the same MGD fine.
# Asserts >=1 solution enumerates (the driver fails on 0), spans exactly 4 hosts, and runs the pipeline.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${RING_STRESS_TIMEOUT} SWEEP_EXPECTED_HOSTS=4 python3 tools/scaleout/sweep_rank_binding_solutions.py \
    --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_pipeline_8stage_mesh_graph_descriptor.textproto" \
    --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    --mpi-args "--allow-run-as-root --oversubscribe -x SWEEP_EXPECTED_HOSTS" \
    --max-solutions 2 \
    --per-solution-timeout ${RING_STRESS_TIMEOUT} \
    --recover-command 'true' \
    -- ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="TopologyMapperUtilsTest.SweepConsumer_SolutionSpansExpectedHosts:ControlPlaneFixture.TestBlitzDecodePipelineBuilder"

# SC24 (24-host) mocks. Two views of the same 96-rank spec-decode fabric tour:
#  - 96-stage 4x2 ring: one mesh per rank, exact-fit host packing (96 x 8 = 768 = 24 x 32 ASICs).
#  - six 4x32 BigMeshes (host_topology [1,16] -> 16 ranks each), fully connected (15 relaxed pairs)
#    so the resolver can place the closed 96-stage tour across the six physical quads.
SC24_RING_STRESS_TIMEOUT=600
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${SC24_RING_STRESS_TIMEOUT} tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_sc24_4x2_pipeline_96stage_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC24_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_SUBTORUS_2X4_PIPELINE}"
# TODO(https://github.com/tenstorrent/tt-metal/issues/49629): TestPipelineBuilderCheck omitted, like the
# SC20 5-group 32x4 entry: on group-of-BigMesh MGDs the pipeline builder's resolve_graph_layout does not
# complete (>35 min on a 104-core host with all 96 ranks pinned in it). Layout + corner pins pass (~45 s/rank).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${SC24_RING_STRESS_TIMEOUT} tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_sc24_4x32_6bigmesh_ring_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC24_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}"

# BigMesh sweep, same entry format as the ring sweep above (cluster mock x BigMesh count).
# MGD_BIGMESH_7 is the full SC28_4x2 spec-decode shape (MGD_BIGMESH_6 is its six-quad reduction):
# seven 4x32 BigMeshes, all-to-all (21 relaxed pairs), 112 ranks / 28 hosts. 6-BigMesh is exact
# fit on the SC24 mocks; 7-BigMesh is exact fit on the SC28 mocks. Each BigMesh MGD runs only on
# its size-matched mocks (no embedded runs). Same gtest set as the SC24 aisle-C entry
# above -- TestPipelineBuilderCheck omitted per #49629.
MGD_BIGMESH_6="${MGD_SUBTORUS}/subtorus_sc24_4x32_6bigmesh_ring_mesh_graph_descriptor.textproto"
MGD_BIGMESH_7="${MGD_SUBTORUS}/subtorus_sc28_4x32_7bigmesh_ring_mesh_graph_descriptor.textproto"
for entry in \
    "SC24_revC_subtorus_110_aisleC:${SC24_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}:6" \
    "SC24_revC_subtorus_120_aisleD_ring:${SC24_REVC_SUBTORUS_AISLED_RING_CLUSTER_DESC_MAPPING}:6" \
    "SC28_revC_subtorus_120_aisleD:${SC28_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}:7" ; do
  rest="${entry#*:}"; cluster_map="${rest%%:*}"; bigmeshes="${rest#*:}"
  if [[ ! -f "${cluster_map}" ]]; then
    # Guard against a tt-cluster-descriptors pin that predates the mapping (all current entries are in the pin).
    echo "WARNING: [bh-ring-stress] skipping ${entry%%:*} -- mock mapping not in the pinned tt-cluster-descriptors submodule: ${cluster_map}" >&2
    continue
  fi
  for bigmesh in ${bigmeshes}; do
    mgd_var="MGD_BIGMESH_${bigmesh}"
    run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${LONG_RING_STRESS_TIMEOUT} tt-run --mesh-graph-descriptor "${!mgd_var}" --mock-cluster-rank-binding "${cluster_map}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}"
  done
done

fi # bh-ring-stress

######################################
# BH Galaxy: heterogeneous mesh graphs (LONG RUNNING -- own group)
# Mesh graphs whose meshes do NOT all share one shape, so the mapper has to place each mesh
# individually instead of dealing identical host_topology slices out of a single BigMesh.
#
# 1. gemma_specdecode on the full SC36 mock: 70 single-rank meshes (4x1 / 4x2 / 4x4, row axis RING)
#    forming a two-branch FABRIC-return fork off a degree-4 router mesh -- 368 chips = 11.5 of the
#    36 SC36 galaxies. Multi-mesh placement at the largest mock scale.
# 2. llama_8b_4galaxy_unpinned on the four SC4 single-pod (128-ASIC quad) mocks: the llama + audio
#    7-mesh ring (3x 4x8 + 2x 4x2 + 2x 2x2 audio, STRICT inter-mesh links) with the tray-4 audio
#    pinnings removed, so the mapper places every mesh free of the audio-tray constraint. The pinned
#    variant of the same graph stays in bh-subtorus.
# 3. subtorus_4x4_pipeline_8stage_unpinned on the SC4 revC aisleC single-pod mock: the 8-stage 4x4
#    ring without corner pinnings, so the mapper may reorient each stage. Because each 4x4 stage is
#    half a galaxy, an unpinned single-galaxy placement can rotate and land its 2x4 rank groups on a
#    tray pair other than {1,2}/{3,4} -- a valid solution the layout check would wrongly reject. So
#    this stage runs the pipeline-builder check (rotation-invariant: the ring must resolve) instead
#    of the layout check. The pinned copy stays in bh-subtorus.
#
# Layout checks validate the resulting control plane: host topology vs runtime plus per-host
# rank-group tray/asic checks.
######################################
if run_group "bh-heterogeneous"; then

ROUTER_PIPELINE_TIMEOUT=600
# Corner-pin checks are not run for gemma: its 4x1 meshes seat on a halftray and its 4x2 meshes on a
# HALFTRAY_2 + HALFTRAY_1 pair, so a mesh has only one asic_location-1 chip and the corner-fold
# invariant (both endpoints on location 1) cannot hold. The layout check validates the placement.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=${ROUTER_PIPELINE_TIMEOUT} tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/gemma_specdecode_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC36_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}"

# Corner-pin checks are not run for the llama ring: the corner-fold invariant does not hold for its
# 4x2 / 2x2 mesh endpoints (same reason as the pinned variant in bh-subtorus).
for mock in \
    "${SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVAB_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" \
    "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_4galaxy_unpinned_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}"
done

run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_SUBTORUS}/subtorus_4x4_pipeline_8stage_unpinned_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_PIPELINE_BUILDER_CHECK}"

# Llama-8b + audio 4-mesh RELAXED line (no loopback): 1x2 -> 1x2 -> 4x2 -> 4x2 (80 chips / 34 ranks, maps on 3 galaxies of the SC4 quad).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama8b_audio_4mesh_line_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:ControlPlaneFixture.TestLlamaLinePerMeshFabricConfig:ControlPlaneFixture.TestPerMeshHeterogeneousConfigDiffersPerRank:ControlPlaneFixture.TestPerMeshHeterogeneousConfigFromMgd:ControlPlaneFixture.TestPerMeshHeterogeneousConfigRejectsDivergentConfigWithinMesh:ControlPlaneFixture.TestPerMeshHeterogeneousConfigRejectsDivergentReliabilityMode"

# Two co-placed copies of the Llama-8b + audio 4-mesh RELAXED line (2-MGD mapping form): one merged solve, split per subcontext. 160 chips / 68 ranks on 5 galaxies of the SC20 mock (the four 8-chip meshes -- two per copy -- co-pack onto one shared galaxy; the host-count cap forces this compaction from 6 down to 5).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mock-cluster-rank-binding "${SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING}" --mesh-graph-descriptor-mapping tests/tt_metal/distributed/config/llama8b_audio_4mesh_line_2copy_mesh_graph_descriptor_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestControlPlaneInitNoMGD

# Heterogeneous disaggregated placement (2-MGD form): 64x M0(4x2) closed ring (subcontext 0) + 1
# Decode4x32(32x4) torus (subcontext 1), supplied as two MGDs via --mesh-graph-descriptor-mapping. Phase 1
# merges both MGDs and co-places all 65 meshes in ONE master solve on the 20-host SC20 revAB Aisle C flat
# galaxy (the flat torus lets the decode 4x32 mesh seat as a real 4x32_Mesh_flat_torus_xy PGD with zero
# fallback), then splits the result into per-subcontext rank bindings -- same joint placement as the single
# combined disaggregated_prefill_64x_4x2_ring_loop.textproto, exercised through the multi-subcontext path.
run_test env TT_METAL_OPERATION_TIMEOUT_SECONDS=600 TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mock-cluster-rank-binding "${SC20_REVAB_AISLEC_CLUSTER_DESC_MAPPING}" --mesh-graph-descriptor-mapping tests/tt_metal/distributed/config/disaggregated_prefill_64x_ring_plus_decode_mesh_graph_descriptor_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter=ControlPlaneFixture.TestControlPlaneInitNoMGD

fi # bh-heterogeneous

######################################
# BH Galaxy: pod pipeline MGDs (TestGalaxyLayoutCheck + TestGalaxyCornerPins)
# Per-host-sliced pod MGDs on SP4 single-pod, revAB subtorus single-pod, and quad subtorus mocks (4 ranks).
# 8x16 quad pod MGDs (16x8 device, 128 ASIC) on 1-pod 16x8 SP4 mock (4 ranks).
######################################
if run_group "bh-pod-pipeline"; then

# Per-host-sliced pod MGDs (32–128 ASICs with host slices > 1 rank per slice)
for mock in "${SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" "${SC4_REVAB_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}" "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}"; do
  # Single-galaxy pod MGDs
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_1x1_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/single_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
  # Dual-galaxy pod MGDs (64 ASICs; dual_bh_galaxy_1x2 runs on 16x8 mock below)
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
  # Quad-galaxy pod MGD — 32x4 device (4x32_Mesh PGD), per-host sliced on 4-rank mocks
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/quad_bh_galaxy_4x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
done

# 8x16 quad pod MGDs (16x8 RING+RING device, 128 ASIC, 8x16_Mesh PGD)
# dual_bh_galaxy_1x2 (8x8 device, 64 ASIC, 8x8_Mesh PGD) — needs 16x8 pod mock, not single-galaxy single-pod mocks
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${POD_16X8_BH_GALAXY_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"
# TestPipelineBuilderCheck is dropped from quad_bh_galaxy_1x2 (see https://github.com/tenstorrent/tt-metal/issues/49275):
# this is a 16x8 RING+RING torus sliced into 64 host-rank submeshes, so resolve_graph_layout must place a
# 64-stage pipeline ring. assign_submeshes (pipeline_builder.cpp) is a naive DFS backtracker whose loopback
# (ring-closure s63->s0) constraint is only checked at the leaf, so it degenerates into a Hamiltonian-cycle
# search that does not terminate on the dense torus (confirmed via gdb: 30+ nested solve() frames, hangs
# >4 min locally / never on CI). TestGalaxyLayoutCheck + TestGalaxyCornerPins still run (they pass fast).
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/quad_bh_galaxy_1x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${POD_16X8_BH_GALAXY_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}"
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/quad_bh_galaxy_2x2_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${POD_16X8_BH_GALAXY_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_GALAXY_LAYOUT_CHECK}:${GTEST_GALAXY_CORNER_PINS}:${GTEST_PIPELINE_BUILDER_CHECK}"

# Llama 8b pod MGDs: 40-host, 2-mesh (M0 8 hosts + M1 32 hosts) decode pods on single-pod mocks.
# The full 20-host revAB subtorus variants run in the bh-blitz-decode group.
for mock in "${SC4_REVAB_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" "${SC4_REVAB_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}" "${SC4_REVC_SUBTORUS_AISLEC_SINGLE_POD_CLUSTER_DESC_MAPPING}" "${SC4_REVC_SUBTORUS_AISLED_SINGLE_POD_CLUSTER_DESC_MAPPING}"; do
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_1x2_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_LLama_8B_1X2_POD}"
  run_test env TT_METAL_SLOW_DISPATCH_MODE=1 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/llama_8b_2x1_pod_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${mock}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="${GTEST_LLama_8B_2X1_POD}"
done

fi # bh-pod-pipeline

# Solver regressions at scale. All inputs are existing MCDs/MGDs; no devices are opened.
# Default capacity is one for these stages (at least eight chips), so test explicit 1/2 only.
# Each invocation must finish with the expected outcome; timeout is a test failure.
if run_group "pipeline-placement"; then
  for size in 20 3bm; do
    if [[ "$size" == 20 ]]; then
      mock="$SC20_REVC_SUBTORUS_AISLEC_CLUSTER_DESC_MAPPING"
      mgd="${MGD_SUBTORUS}/subtorus_sc20_32x4_5group_ring_mesh_graph_descriptor.textproto"
      cases=("native_ring:20")
    else
      # 3-BigMesh ring (48 submeshes): the CPU-runner sibling of the SC24
      # 6-BigMesh ring. The full SC24 case (96 meshes) hung on cpu_medium because
      # rank 0's MASTER placement solve is long and the oversubscribed workers
      # spin-starved it mid-handshake, desyncing the collective until the wrapper
      # reaped mpirun (exit 124). Halving the BigMeshes keeps the solve ~2s and
      # the world at 48 ranks, so it finishes well inside budget with no hang.
      # Mapped onto an existing SC16 revC subtorus (Aisle D) mock cluster, so no
      # tt-cluster-descriptors change is needed.
      mock="$SC16_REVC_SUBTORUS_AISLED_CLUSTER_DESC_MAPPING"
      mgd="${MGD_SUBTORUS}/subtorus_sc16_4x32_3bigmesh_ring_mesh_graph_descriptor.textproto"
      cases=("ring:16")
    fi
    for entry in "${cases[@]}"; do
      IFS=: read -r graph stages <<< "$entry"
      for capacity in 1 2; do
        run_test env TT_METAL_SLOW_DISPATCH_MODE=1 \
          TT_PIPELINE_TEST_GRAPH="$graph" TT_PIPELINE_TEST_STAGES="$stages" \
          TT_PIPELINE_TEST_TARGET_STAGES=63 TT_PIPELINE_TEST_FABRIC=TORUS_XY \
          TT_PIPELINE_TEST_CORE_CAPACITY="$capacity" \
          timeout -k 10s "${PIPELINE_PLACEMENT_TIMEOUT_SECONDS:-900}s" \
          tt-run --bare --mesh-graph-descriptor "$mgd" --mock-cluster-rank-binding "$mock" \
          --mpi-args "--allow-run-as-root --oversubscribe --bind-to none --mca coll ^han" \
          "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests \
          --gtest_filter=PipelineBuilderMockTest.GraphCapacity
      done
    done
  done
fi # pipeline-placement

######################################
# BH Galaxy: misc (MPI sub-context split communicators)
######################################
if run_group "bh-misc"; then

# Mock BH galaxy MPI sub-context: sub-context 0 = single 4x4 mesh, sub-context 1 = dual 2x4 + intermesh.
# Runs split MPI communicators (4 ranks → two sub-contexts × 2 ranks): fabric KV exchange, subcommunicator vs job-world checks, launcher metadata / rank translation.
run_test tt-run --mock-cluster-rank-binding "${MOCK_GALAXY_QUAD_2X4_FOUR_RANK_CLUSTER_DESC_MAPPING}" --rank-bindings-mapping tests/tt_metal/distributed/config/mock_galaxy_single_host_subcontext_rank_bindings_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/distributed/distributed_unit_tests --gtest_filter="MpiSubContext.*"

# Multi-MGD subcontext (-M / --mesh-graph-descriptor-mapping): bh_6u (non-torus) mock cluster, one MGD per sub-context.
run_test tt-run --mock-cluster-rank-binding tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_6u_cluster_desc/bh_6u_cluster_desc.yaml --mesh-graph-descriptor-mapping tests/tt_metal/distributed/config/mock_galaxy_single_host_subcontext_mesh_graph_descriptor_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/distributed/distributed_unit_tests --gtest_filter="MpiSubContext.*"

# RELAXED zero-link tolerance (#56762): two revC subtorus quads from different systems, no links between them;
# the RELAXED connection must resolve to zero links. LayoutCheck/CornerPins do not apply to this heterogeneous mock.
run_test env TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=600 tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/disconnected_sc36_quads_2bigmesh_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding tests/tt_metal/tt_fabric/mock_cluster_mappings/disconnected_sc36_quads_mapping.yaml --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="ControlPlaneFixture.TestDisconnectedQuadsZeroIntermeshResolved"

fi # bh-misc

######################################
# Teardown sanity (#56902): one fault, one assertion, on the mock dual galaxy
######################################
if run_group "teardown-sanity-mpi"; then

# Does a distributed job end, end cleanly, and report it after one failure? Two tt-metal ranks on the 6U
# dual-host mock through tt-run (the distributed context, the control plane's init, the collectives, close,
# the user's signals) and, with the C probe, OpenMPI and PRRTE alone (TT_SANITY_MPI_PREFIX picks another MPI
# install); rows that fail today are xfail(strict) with the error id of the plan, so a fix flips them. Each row
# kills what it left; the outer cap only guards the whole directory. See the README next to it.
TT_FABRIC_TEST_TIMEOUT=1080s run_test python3 -m pytest tests/tt_metal/distributed/multiprocess/teardown_sanity/test_teardown_sanity_mpi.py -v -p no:cacheprovider -p no:benchmark

# tt-run in isolation, the whole file: its CLI and launch lines, and (group C of the README) the clock, signal
# forwarding, leftover sweep, exit-code pass-through and the pre-launch /dev/shm sweep. Pure Python, no device.
TT_FABRIC_TEST_TIMEOUT=300s run_test python3 -m pytest tests/ttnn/distributed/test_ttrun.py -v -p no:cacheprovider -p no:benchmark

fi # teardown-sanity-mpi

######################################
# Teardown sanity, tt-metal (#56902): how a job of tt-metal ranks stops when one rank raises
######################################
if run_group "teardown-sanity-ttmetal"; then

TT_FABRIC_TEST_TIMEOUT=540s run_test python3 -m pytest tests/ttnn/distributed/teardown_sanity/test_teardown_sanity.py -v -p no:cacheprovider -p no:benchmark

fi # teardown-sanity-ttmetal

# Fabric builder: routers built (kernels compiled) on a QuietBox 2 mock, graph builder and stock
######################################
if run_group "fabric-builder"; then

run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb2_p300_cluster_desc/bh_qb2_p300_cluster_desc.yaml ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="RouterLayoutMockTest.*:*GraphFabricMock*:*GraphFabricHostRdma*:*GraphFabricTrimming*"
# each router's own channel sizes with VC2 workers: their connections name the channels the routers run
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_qb2_p300_cluster_desc/bh_qb2_p300_cluster_desc.yaml TT_METAL_ENABLE_FABRIC_VC2=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="GraphFabricMockTest.Vc2WorkerConnectionIsTheLayouts"
# two Galaxies joined on Z, with VC2: a Z router has one receiver fewer than its neighbours. Stock, then per-router.
for stock in 1 0; do
    env_=(TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_ENABLE_FABRIC_VC2=1)
    if [ "$stock" = 1 ]; then env_+=(TT_FABRIC_GRAPH_STOCK=1); fi
    run_test env "${env_[@]}" tt-run --mesh-graph-descriptor "${MGD_CUSTOM}/dual_bh_galaxy_experimental_mesh_graph_descriptor.textproto" --mock-cluster-rank-binding "${DUAL_BH_GALAXY_EXPERIMENTAL_CLUSTER_DESC_MAPPING}" --mpi-args "--allow-run-as-root --oversubscribe" "${TT_RUN_FLAGS[@]}" ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="BaseFabricConfigs/GraphFabricMockCompile.BuildsRoutersOnEveryChip/FABRIC_2D"
done
# the graph's deadlock checks on an express torus (chords 2 <-> 5 on an 8x4 Galaxy): no kernels compiled, a second or so
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/tt-cluster-descriptors/blackhole/bh_galaxy_xyz_cluster_desc/bh_galaxy_xyz_cluster_desc.yaml TT_MESH_GRAPH_DESC_PATH=tests/tt_metal/tt_fabric/custom_mesh_descriptors/express_links_8x4_mesh_graph_descriptor.textproto ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="GraphFabricMockTest.TorusRingsAreChecked"

fi # fabric-builder

######################################
# Fabric builder, inter-domain: an inter-domain domain of half a Blackhole Galaxy (one 4x4 mesh, no VC1). Every
# perimeter port gets a router, Z ports included. The torus run (no MGD given: the mapper realizes half a's TORUS_XY as
# TORUS_Y) puts inter-domain routers on a ring axis, where they must not take the ring's deadlock avoidance.
######################################
if run_group "fabric-builder-inter-domain"; then

for half in a:46 b:48; do
    run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tests/tt_metal/tt_fabric/inter_domain/cluster_descriptors/bh_galaxy_half_${half%%:*}_cluster_desc.yaml TT_MESH_GRAPH_DESC_PATH=tests/tt_metal/tt_fabric/inter_domain/mesh_graph_descriptors/one_4x4_domain.textproto TT_FABRIC_EXPECT_PERIMETER=${half##*:} ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="GraphFabricInterDomain.*"
done
run_test env TT_METAL_MOCK_CLUSTER_DESC_PATH=tests/tt_metal/tt_fabric/inter_domain/cluster_descriptors/bh_galaxy_half_a_cluster_desc.yaml TT_FABRIC_EXPECT_PERIMETER=46 TT_INTER_DOMAIN_FABRIC=FABRIC_2D_TORUS_XY ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="GraphFabricInterDomain.PerimeterLeavesTheDomain"

fi # fabric-builder-inter-domain

print_failure_summary
