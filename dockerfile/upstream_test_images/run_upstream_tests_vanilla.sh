#!/usr/bin/env bash
set -euo pipefail

# Suites whose tests (TT-NN, models, the test_tt_fabric harness, deployment tests) were removed
# from this tree. They stay callable by name so callers passing --test-suite keep working.
skip_removed_suite_() {
    echo "[upstream-tests] Skipping $1: $2"
}

# Function to run BH single PCIe Python unit tests
test_suite_bh_single_pcie_python_unit_tests() {
    skip_removed_suite_ "test_suite_bh_single_pcie_python_unit_tests" "TT-NN python tests were removed"
}

# Function to run BH single PCIe metal unit tests
test_suite_bh_single_pcie_metal_unit_tests() {
    echo "[upstream-tests] Running BH upstream metal runtime tests"
    ARCH_NAME=blackhole TT_METAL_SLOW_DISPATCH_MODE=1 ./tests/scripts/run_cpp_fd2_tests.sh
    # I wonder why we can't put these in the validation suite?
    ./build/test/tt_metal/unit_tests_dispatch --gtest_filter=UnitMeshCQSingleCardProgramFixture.*
    ./build/test/tt_metal/unit_tests_dispatch --gtest_filter=UnitMeshCQProgramFixture.*
    ./build/test/tt_metal/unit_tests_dispatch --gtest_filter=*RandomProgramFixture.*
    ./build/test/tt_metal/unit_tests_dispatch --gtest_filter=UnitMeshCQSingleCardBufferFixture.* # Tests EnqueueRead/EnqueueWrite Buffer from DRAM/L1

    TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/unit_tests_api --gtest_filter=*SimpleDram*:*SimpleL1* # Executable is dependent on arch (provided through GitHub CI workflow scripts)
}

# Function test run BH UMD tests, should be any topology
test_suite_bh_umd_unit_tests() {
    ./build/test/umd/blackhole/unit_tests
    ./build/test/umd/api/api_tests
}

# Function to run BH single PCIe small ML model tests
test_suite_bh_single_pcie_small_ml_model_tests() {
    skip_removed_suite_ "test_suite_bh_single_pcie_small_ml_model_tests" "model demos were removed"
}

test_suite_bh_pcie_didt_tests() {
    echo "[upstream-tests] Running BH upstream didt tests"
    pytest tests/didt/test_ff1_matmul.py::test_ff1_matmul -k "without_gelu and all" --didt-workload-iterations 100 --determinism-check-interval 1
    pytest tests/didt/test_ff1_matmul.py::test_ff1_matmul -k "with_gelu and all" --didt-workload-iterations 100 --determinism-check-interval 1
    pytest tests/didt/test_lm_head_matmul.py::test_lm_head_matmul -k "all" --didt-workload-iterations 100 --determinism-check-interval 1
    pytest tests/didt/test_resnet_conv.py::test_resnet_conv -k "all" --didt-workload-iterations 100 --determinism-check-interval 1
}

test_suite_bh_single_pcie_llama_demo_tests() {
    skip_removed_suite_ "test_suite_bh_single_pcie_llama_demo_tests" "model demos were removed"
}

test_suite_bh_multi_pcie_metal_unit_tests() {
    echo "[upstream-tests] Running BH multi-PCIe metal unit tests"

    # Health check loop. Needed due to the following issues:
    # https://tenstorrent.atlassian.net/browse/SYS-1634
    # https://tenstorrent.atlassian.net/browse/BH-84
    for i in {1..10}; do
        echo "Health check attempt $i"
        if tt-smi -r >/dev/null 2>&1 && ./build/test/tt_metal/tt_fabric/test_system_health; then
            echo "Health checks passed"
            break
        fi
        if [ $i -eq 10 ]; then
            echo "Health checks failed after 10 attempts"
            exit 1
        fi
        echo "Health checks failed, retrying..."
        sleep 5
    done
    ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="Fabric1D*Fixture.*:-*ChannelTrimming*"
    ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="Fabric2D*Fixture.*:-*ChannelTrimming*"

}

test_suite_bh_multi_pcie_llama_demo_tests() {
    skip_removed_suite_ "test_suite_bh_multi_pcie_llama_demo_tests" "model demos were removed"
}

test_suite_bh_multi_pcie_llama_stress_tests() {
    skip_removed_suite_ "test_suite_bh_multi_pcie_llama_stress_tests" "model demos were removed"
}

test_suite_wh_6u_metal_unit_tests() {
    echo "[upstream-tests] running WH 6U upstream metalium unit tests. Note that skips should be treated as failures"
    TT_METAL_SKIP_ETH_CORES_WITH_RETRAIN=1 ./build/test/tt_metal/unit_tests_dispatch --gtest_filter="UnitMeshCQSingleCardFixture.*"
    TT_METAL_SKIP_ETH_CORES_WITH_RETRAIN=1 ./build/test/tt_metal/unit_tests_dispatch --gtest_filter="UnitMeshCQSingleCardProgramFixture.*"
    TT_METAL_SKIP_ETH_CORES_WITH_RETRAIN=1 ./build/test/tt_metal/unit_tests_dispatch --gtest_filter="UnitMeshCQSingleCardBufferFixture.ShardedBufferLarge*ReadWrites"
    TT_METAL_SLOW_DISPATCH_MODE=1 ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="Fabric2D*Fixture.*:-*ChannelTrimming*"
}

test_suite_wh_6u_metal_torus_xy_health_check_tests() {
    echo "[upstream-tests] Checking for XY Torus topology on WH 6U"
    ./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path tt_metal/fabric/cabling_descriptors/wh_galaxy_xy_torus.textproto --hard-fail --send-traffic
}

test_suite_wh_6u_model_unit_tests() {
    skip_removed_suite_ "test_suite_wh_6u_model_unit_tests" "TT-NN python tests were removed"
}

test_suite_wh_6u_llama_demo_tests() {
    skip_removed_suite_ "test_suite_wh_6u_llama_demo_tests" "model demos were removed"
}

test_suite_wh_6u_llama_long_stress_tests() {
    skip_removed_suite_ "test_suite_wh_6u_llama_long_stress_tests" "model demos were removed"
}

test_suite_bh_ttnn_stress_tests() {
    skip_removed_suite_ "test_suite_bh_ttnn_stress_tests" "TT-NN stress tests were removed"
}

# Torus cabling differs between BH Galaxy revisions, so pick the descriptor matching this system's revision.
bh_galaxy_cabling_descriptor_() {
    local rev
    rev=$(./build/tools/scaleout/detect_bh_galaxy_revision | tail -n 1) || return 1
    echo "tools/tests/scaleout/cabling_descriptors/${rev,,}_$1.textproto"
}

test_suite_bh_6u_metal_unit_tests() {
    echo "[upstream-tests] running BH GLX upstream metal unit tests"

    # BH Galaxy XY (2D) Torus System Validation (no fabric, simply validate that expected links are discovered and healthy)
    local cabling_descriptor
    cabling_descriptor=$(bh_galaxy_cabling_descriptor_ xy_torus)
    ./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path "$cabling_descriptor" --hard-fail --send-traffic
    RELIABILITY_MODE=relaxed ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="*Fabric2D*.*:-*ChannelTrimming*"
    RELIABILITY_MODE=relaxed ./build/test/tt_metal/tt_fabric/fabric_unit_tests --gtest_filter="*Fabric1D*.*:-*ChannelTrimming*":-NightlyFabric1DFixture.TestEDMConnectionStressTestQuick

    # Dispatch
    build/test/tt_metal/unit_tests_dispatch --gtest_filter="\
UnitMeshCQProgramFixture.TensixTestRandomizedProgram:\
UnitMeshRandomProgramFixture.TensixActiveEthTestPrograms:\
UnitMeshRandomProgramFixture.TensixTestLargeProgramInBetweenFiveSmallPrograms:\
UnitMeshRandomProgramTraceFixture.TensixActiveEthTestProgramsTraceAndNoTrace:\
UnitMeshRandomProgramTraceFixture.TensixActiveEthTestProgramsTrace:\
UnitMeshRandomProgramTraceFixture.TensixTestLargeProgramInBetweenFiveSmallProgramsTrace:\
UnitMeshRandomProgramTraceFixture.TensixTestSimpleProgramsTrace:\
UnitMeshCQTraceFixture.TensixEnqueueMultiProgramTraceBenchmark:\
UnitMeshCQTraceFixture.TensixEnqueueTwoProgramTrace:\
UnitMeshCQSingleCardBufferFixture.ShardedBufferLargeL1ReadWrites:\
UnitMeshCQSingleCardBufferFixture.ShardedBufferLargeDRAMReadWrites:\
UnitMeshCQSingleCardFixture.TensixTestSubDeviceAllocations:\
UnitMeshMultiCQMultiDeviceEventFixture.*:\
UnitMeshCQSingleCardFixture.TensixTestReadWriteMultipleCoresL1"
}

test_suite_bh_6u_metal_torus_xy_health_check_tests() {
    echo "[upstream-tests] Checking for XY Torus topology on BH 6U Galaxy"
    local cabling_descriptor
    cabling_descriptor=$(bh_galaxy_cabling_descriptor_ xy_torus)
    ./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path "$cabling_descriptor" --hard-fail --send-traffic --num-iterations 1
}

test_suite_bh_6u_python_unit_tests() {
    skip_removed_suite_ "test_suite_bh_6u_python_unit_tests" "TT-NN python tests were removed"
}

test_suite_bh_6u_llama_demo_tests() {
    skip_removed_suite_ "test_suite_bh_6u_llama_demo_tests" "model demos were removed"
}

test_suite_bh_6u_torus_xyz_health_check_tests() {
    echo "[upstream-tests] Checking for XY Torus + Z links topology on BH 6U Galaxy"
    # Fabric
    # This test is to be run on systems that have the XY Torus links setup, along with Z connections between adjacent trays.
    # The purpose of this test is to verify that the Z Ports are healthy, and is to be run by operators/technicians installing BH Galaxies.
    # This test is not to be run on officical topologies (Mesh, X Torus, Y Torus or XY Torus).
    local cabling_descriptor
    cabling_descriptor=$(bh_galaxy_cabling_descriptor_ xy_torus_z_ports)
    ./build/tools/scaleout/run_cluster_validation --cabling-descriptor-path "$cabling_descriptor" --hard-fail --send-traffic
}

test_suite_bh_6u_deployment_tests() {
    skip_removed_suite_ "test_suite_bh_6u_deployment_tests" "unit_tests_deployment was removed"
}

# Define test suite mappings for different hardware topologies
declare -A hw_topology_test_suites

# Store test suites as newline-separated lists
hw_topology_test_suites["blackhole"]="
test_suite_bh_umd_unit_tests
test_suite_bh_pcie_didt_tests
test_suite_bh_single_pcie_python_unit_tests
test_suite_bh_single_pcie_metal_unit_tests
test_suite_bh_single_pcie_small_ml_model_tests
test_suite_bh_single_pcie_llama_demo_tests" # NOTE: This test MUST be last because of the requirements install currently in the llama tests

hw_topology_test_suites["blackhole_no_models"]="
test_suite_bh_umd_unit_tests
test_suite_bh_pcie_didt_tests
test_suite_bh_single_pcie_python_unit_tests
test_suite_bh_single_pcie_metal_unit_tests"

hw_topology_test_suites["blackhole_loudbox"]="
test_suite_bh_multi_pcie_metal_unit_tests
test_suite_bh_pcie_didt_tests
test_suite_bh_multi_pcie_llama_demo_tests"

hw_topology_test_suites["blackhole_p300"]="
test_suite_bh_umd_unit_tests
test_suite_bh_single_pcie_metal_unit_tests
test_suite_bh_multi_pcie_metal_unit_tests
test_suite_bh_pcie_didt_tests
test_suite_bh_multi_pcie_llama_demo_tests"

hw_topology_test_suites["blackhole_qb_ge"]="
test_suite_bh_multi_pcie_metal_unit_tests
test_suite_bh_pcie_didt_tests
test_suite_bh_multi_pcie_llama_demo_tests"

hw_topology_test_suites["wh_6u"]="
test_suite_wh_6u_llama_demo_tests
test_suite_wh_6u_metal_torus_xy_health_check_tests
test_suite_wh_6u_model_unit_tests
test_suite_wh_6u_metal_unit_tests"

hw_topology_test_suites["blackhole_ttnn_stress_tests"]="
test_suite_bh_ttnn_stress_tests"

hw_topology_test_suites["blackhole_glx_deployment_tests"]="
test_suite_bh_6u_deployment_tests"

hw_topology_test_suites["blackhole_glx"]="
test_suite_bh_6u_metal_unit_tests
test_suite_bh_6u_metal_torus_xy_health_check_tests
test_suite_bh_6u_python_unit_tests
test_suite_bh_6u_llama_demo_tests"

# Function to display help
show_help() {
    echo "Usage: $0 [options] <hw_topology>"
    echo "  hw_topology    Required. The hardware/topology to run tests against."
    echo "  -h, --help     Show this help message."
    echo "  --test-suite   Optional. Specify which test suite to run. Available options:"
    # Dynamically list available test functions
    declare -F | grep "test_suite_" | awk '{print "                 - " $3}'
    echo "                 If not specified, all test suites will run."
}

# Initialize variables
test_suite=""
hw_topology=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        --test-suite)
            if [[ -z "$2" ]]; then
                echo "Error: --test-suite requires a value"
                show_help
                exit 1
            fi
            test_suite="$2"
            shift 2
            ;;
        *)
            if [[ -z "$hw_topology" ]]; then
                hw_topology="$1"
            else
                echo "Error: Unexpected argument: $1"
                show_help
                exit 1
            fi
            shift
            ;;
    esac
done

# Validate hw_topology is provided
if [[ -z "$hw_topology" ]]; then
    echo "Error: hw_topology argument is required. You need to specify what kind of hardware topology you want to run the tests on."
    show_help
    exit 1
fi

# Check if the test suite is part of the specified hardware topology
if [[ -z "${hw_topology_test_suites[$hw_topology]:-}" ]]; then
    echo "Error: Unsupported hw/topology: $hw_topology"
    echo "We support the following: ${!hw_topology_test_suites[@]}"
    exit 1
fi

# Validate test_suite if provided
if [[ -n "$test_suite" ]]; then
    # Check if the function exists
    if ! declare -F "$test_suite" > /dev/null; then
        echo "Error: The requested test suite $test_suite is not available. Please check the help for available test suites."
        show_help
        exit 1
    fi

    # Check if the test suite is in the list of test suites for this topology
    if ! echo "${hw_topology_test_suites[$hw_topology]}" | grep -q "^$test_suite$"; then
        echo "[upstream-tests] Warning: Test suite '$test_suite' is not part of the '$hw_topology' hw/topology"
        echo "Available test suites for $hw_topology:"
        echo "${hw_topology_test_suites[$hw_topology]}" | sed 's/^/  - /'
    fi

    $test_suite
else
    # Run all test suites for the specified hardware topology
    while IFS= read -r test_func; do
        [[ -n "$test_func" ]] && $test_func
    done <<< "${hw_topology_test_suites[$hw_topology]}"
fi
