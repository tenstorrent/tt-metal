# Source files for tt_metal data_movement tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_DATA_MOVEMENT_SRC
    dm_common.cpp
    dram_unary/test_unary_dram.cpp
    one_to_all/test_one_to_all.cpp
    one_to_all/test_multicast_schemes.cpp
    loopback/test_loopback.cpp
    one_to_one/test_one_to_one.cpp
    one_from_one/test_one_from_one.cpp
    core_bidirectional/test_core_bidirectional.cpp
    one_from_all/test_one_from_all.cpp
    all_to_all/test_all_to_all.cpp
    all_from_all/test_all_from_all.cpp
    one_packet/test_one_packet.cpp
    dram_sharded/test_dram_sharded.cpp
    transaction_id/test_transaction_id.cpp
    direct_write/test_direct_write.cpp
    device_pcie_loopback/test_device_pcie_loopback.cpp
    atomics/test_atomic_semaphore_bandwidth.cpp
    multicast_atomics/test_multicast_atomic_semaphore.cpp
    noc_api_latency/test_noc_api_latency.cpp
    dram_neighbour/test_dram_neighbour.cpp
    matmul/test_matmul_1d.cpp
    matmul/test_matmul_1d_v2.cpp
    matmul/test_matmul_2d.cpp
    quasar_cache/test_quasar_cache.cpp
    quasar_cache_perf/test_quasar_cache_perf.cpp
    quasar_examples/quasar_addrgen/test_addrgen_example.cpp
    quasar_examples/quasar_addrgen/test_tensor_accessor_addrgen.cpp
    quasar_examples/quasar_im2col/test_im2col_example.cpp
    quasar_examples/quasar_idma/test_idma_example.cpp
    quasar_narrow_row/test_pack_untilize_narrow_row.cpp
)
