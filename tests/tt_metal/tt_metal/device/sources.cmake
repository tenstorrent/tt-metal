# Source files for tt_metal device tests
# Module owners should update this file when adding/removing/renaming source files

set(UNIT_TESTS_DEVICE_SMOKE_SOURCES
    test_device_init_and_teardown.cpp
    test_rtoptions_emule_mode.cpp
    test_rtoptions_fw_src_brisc.cpp
    test_rtoptions_qsr_s1_simulator.cpp
    test_rtoptions_riscv_debug_info.cpp
    test_rtoptions_shm_tracking.cpp
    test_rtoptions_simulator_dram_uncapped.cpp
    test_configure_without_launch.cpp
    test_device_cluster_api.cpp
    test_device_pool.cpp
    test_device.cpp
    test_simulator_device.cpp
    test_galaxy_cluster_api.cpp
    test_mock_device_api.cpp
    test_mock_allocator.cpp
)
