# Source files for tt_metal perf_microbenchmark tests
# Module owners should update this file when adding/removing/renaming source files

set(PERF_MICROBENCH_TESTS_SRCS
    dispatch/test_pgm_dispatch.cpp
    dispatch/benchmark_rw_buffer.cpp
    old/pcie/test_enqueue_rw_buffer.cpp
    old/pcie/test_rw_buffer.cpp
    old/pcie/test_rw_device_dram.cpp
    old/pcie/test_rw_device_l1.cpp
    3_pcie_transfer/test_rw_buffer.cpp
)

set(X86_64_ONLY_TESTS
)
